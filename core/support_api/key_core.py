from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ACTION_VALUES = np.asarray((-1, 0, 1), dtype=np.int64)

_REL_EPS = 1.0e-6

_UTILITY_EPS = 1.0e-12

_ADAM_LR = 1.0e-2

_ADAM_BETA1 = 0.9

_ADAM_BETA2 = 0.999

_ADAM_EPS = 1.0e-8

_ADAM_STEPS = 100

_REG = 1.0e-3

def _finite_array(value: Any, name: str, ndim: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got {arr.ndim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr

def _masked_float_array(value: Any, mask: np.ndarray, name: str) -> np.ndarray:
    """Validate observed entries and neutralise only unobserved non-finites."""

    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != mask.shape:
        raise ValueError(f"{name} shape {arr.shape} != {mask.shape}")
    if np.any(mask & ~np.isfinite(arr)):
        raise ValueError(f"{name} contains a non-finite observed value")
    return np.where(mask, arr, 0.0)

def _mask_array(value: Any, shape: Tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=bool)
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} != {shape}")
    return arr

def _check_bounds(lo: Any, hi: Any, channels: int) -> Tuple[np.ndarray, np.ndarray]:
    low = _finite_array(lo, "lo", 1)
    high = _finite_array(hi, "hi", 1)
    if low.shape != (channels,) or high.shape != (channels,):
        raise ValueError("lo and hi must have one value per channel")
    if np.any(high <= low):
        raise ValueError("each hi must be greater than lo")
    return low, high

def _hat_basis(height: int, knots: int = 8) -> np.ndarray:
    if height < 2 or knots != 8:
        raise ValueError("the fixed protocol requires H>=2 and exactly 8 knots")
    t = np.linspace(0.0, 1.0, height, dtype=np.float64)
    nodes = np.linspace(0.0, 1.0, knots, dtype=np.float64)
    out = np.zeros((height, knots), dtype=np.float64)
    for j, tj in enumerate(t):
        if tj <= nodes[0]:
            out[j, 0] = 1.0
        elif tj >= nodes[-1]:
            out[j, -1] = 1.0
        else:
            right = int(np.searchsorted(nodes, tj, side="right"))
            left = right - 1
            frac = (tj - nodes[left]) / (nodes[right] - nodes[left])
            out[j, left] = 1.0 - frac
            out[j, right] = frac
    return out

def temporal_basis(H: int = 128, K: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the fixed trend basis ``Q``, projector ``P`` and knot values ``U``."""

    if H != 128 or K != 8:
        raise ValueError("the registered relation operator fixes H=128 and K=8")
    t = np.linspace(0.0, 1.0, H, dtype=np.float64)
    Q = np.stack((np.ones(H, dtype=np.float64), np.sqrt(3.0) * (2.0 * t - 1.0)), axis=1)
    P = np.linalg.solve(Q.T @ Q, Q.T)
    nodes = np.arange(K, dtype=np.float64) / float(K - 1)
    U = np.stack((np.ones(K, dtype=np.float64), np.sqrt(3.0) * (2.0 * nodes - 1.0)), axis=1)
    return Q, P, U

def _validate_prefix_inputs(x: Any, mask: Any, hla: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    values_raw = np.asarray(x, dtype=np.float64)
    if values_raw.ndim != 3 or values_raw.shape[1] != 128:
        raise ValueError("x must have shape (N,128,C)")
    observed = _mask_array(mask, values_raw.shape, "mask")
    values = _masked_float_array(values_raw, observed, "x")
    pred_raw = np.asarray(hla, dtype=np.float64)
    if pred_raw.shape != values.shape:
        raise ValueError("hla must have the same shape as x")
    if not np.all(np.isfinite(pred_raw)):
        raise ValueError("hla contains non-finite values")
    pred = pred_raw
    return values, observed, pred

def relation_features(
    x: Any,
    mask: Any,
    hla: Any,
    mode: str = "relation",
) -> Dict[str, np.ndarray]:
    """Build per-target relation summaries from the observed prefix.

    ``r`` has shape ``(N,C,2)``.  For relation mode, each edge is directed
    ``target <- source`` and uses the fixed zero-lag, overlap-weighted,
    squared-correlation rule.  ``edge_details[..., :]`` stores
    ``(n,beta,rho,overlap,r0,r1,valid)`` in ``(N,C,C,7)``.  In self mode the
    edge summaries are empty and ``r`` is the fixed own-channel discrepancy
    used by the mechanism control.
    """

    values, observed, pred = _validate_prefix_inputs(x, mask, hla)
    if mode not in ("relation", "self"):
        raise ValueError("mode must be 'relation' or 'self'")
    n, H, channels = values.shape
    _, P, _ = temporal_basis(H=128, K=8)
    safe_values = np.where(observed, values, 0.0)
    r = np.zeros((n, channels, 2), dtype=np.float64)
    coverage = np.zeros((n, channels, 2), dtype=np.float64)
    edge_counts = np.zeros((n, channels), dtype=np.int64)
    edge_details = np.zeros((n, channels, channels, 7), dtype=np.float64)

    if mode == "self":
        for i in range(n):
            for c in range(channels):
                valid = observed[i, :, c]
                count = int(np.sum(valid))
                if count:
                    mu = float(np.mean(safe_values[i, valid, c]))
                    own = mu - pred[i, :, c]
                    r[i, c] = P @ own
                    coverage[i, c, 0] = count / float(H)
        return {
            "r": r,
            "coverage": coverage,
            "edge_counts": edge_counts,
            "edge_details": edge_details,
        }

    if channels <= 1:
        return {
            "r": r,
            "coverage": coverage,
            "edge_counts": edge_counts,
            "edge_details": edge_details,
        }

    for i in range(n):
        for target in range(channels):
            valid_edge_count = 0
            coverage_sum = 0.0
            strength_sum = 0.0
            for source in range(channels):
                if source == target:
                    continue
                valid = observed[i, :, target] & observed[i, :, source]
                count = int(np.sum(valid))
                detail = edge_details[i, target, source]
                detail[0] = count
                if count < 4:
                    continue
                target_values = safe_values[i, valid, target]
                source_values = safe_values[i, valid, source]
                mu_target = float(np.mean(target_values))
                mu_source = float(np.mean(source_values))
                centered_target = target_values - mu_target
                centered_source = source_values - mu_source
                var_target = float(np.mean(centered_target * centered_target))
                var_source = float(np.mean(centered_source * centered_source))
                if var_target <= _REL_EPS or var_source <= _REL_EPS:
                    continue
                cov = float(np.mean(centered_target * centered_source))
                beta = cov / (var_source + _REL_EPS)
                rho = cov / np.sqrt((var_target + _REL_EPS) * (var_source + _REL_EPS))
                overlap = count / float(H)
                relation = overlap * rho * rho * (
                    mu_target + beta * (pred[i, :, source] - mu_source) - pred[i, :, target]
                )
                projected = P @ relation
                r[i, target] += projected
                valid_edge_count += 1
                coverage_sum += overlap
                strength_sum += overlap * rho * rho
                detail[1:4] = (beta, rho, overlap)
                detail[4:6] = projected
                detail[6] = 1.0
            edge_counts[i, target] = valid_edge_count
            # The registered relation mean is over the complete C-1 ordered
            # source slots.  Invalid/degenerate edges contribute exact zeros;
            # dividing by only valid edges would silently change the operator
            # strength when a channel is missing.
            denominator = float(channels - 1)
            r[i, target] /= denominator
            coverage[i, target, 0] = coverage_sum / denominator
            coverage[i, target, 1] = strength_sum / denominator
    return {
        "r": r,
        "coverage": coverage,
        "edge_counts": edge_counts,
        "edge_details": edge_details,
    }

def _direction_components(r: np.ndarray, W: np.ndarray, decoder: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    relation = _finite_array(r, "r", 3)
    if relation.shape[-1] != 2:
        raise ValueError("r must end in two trend coordinates")
    weights = _finite_array(W, "W", 2)
    if weights.shape != (2, 2):
        raise ValueError("W must have shape (2,2)")
    _, _, U = temporal_basis()
    knots = np.einsum("km,mp,ncp->nck", U, weights, relation)
    if decoder is None:
        decoder_arr = _hat_basis(128, 8)
    else:
        decoder_arr = _finite_array(decoder, "decoder", 2)
        if decoder_arr.shape[1] != 8:
            raise ValueError("decoder must have shape (H,8)")
    delta_h_c = np.einsum("hk,nck->nhc", decoder_arr, knots)
    return {"knots": knots, "delta": delta_h_c, "decoder": decoder_arr}

def direction(r: Any, W: Any, decoder: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Map relation summaries through the fixed 2-D action subspace."""

    return _direction_components(r, W, decoder=decoder)

def make_candidates(
    base_unclipped: Any,
    delta: Any,
    lo: Any,
    hi: Any,
) -> np.ndarray:
    """Decode the three channel-wise actions in order ``(-1,0,+1)``."""

    base = _finite_array(base_unclipped, "base_unclipped", 3)
    change = _finite_array(delta, "delta", 3)
    if base.shape != change.shape or base.shape[1] != 128:
        raise ValueError("base_unclipped and delta must both have shape (N,128,C)")
    low, high = _check_bounds(lo, hi, base.shape[2])
    raw = base[:, None, :, :] + ACTION_VALUES[None, :, None, None] * change[:, None, :, :]
    clipped = np.clip(raw, low[None, None, None, :], high[None, None, None, :])
    return np.transpose(clipped, (0, 3, 1, 2))

def _w_objective_grad(
    W: np.ndarray,
    r: np.ndarray,
    base_unclipped: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    den: np.ndarray,
    decoder: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, Dict[str, float]]:
    comp = _direction_components(r, W)
    delta = comp["delta"]
    if decoder is not None:
        decoder_arr = _finite_array(decoder, "decoder", 2)
        if decoder_arr.shape != (base_unclipped.shape[1], 8):
            raise ValueError("decoder must have shape (H,8)")
        _, _, U = temporal_basis()
        knots = comp["knots"]
        delta = np.einsum("hk,nck->nhc", decoder_arr, knots)
    else:
        decoder_arr = comp["decoder"]
    raw = base_unclipped + delta
    # Physical output clipping is part of the scientific objective.  Gradient
    # norm clipping belongs only to the Adam update in fit_w.
    pred = np.clip(raw, lo[None, None, :], hi[None, None, :])
    counts = np.sum(mask, axis=1)
    pair = counts > 0
    pair_count = int(np.sum(pair))
    if pair_count == 0:
        raise ValueError("fit_w has no valid record/channel target")
    residual = pred - truth
    safe_counts = np.maximum(counts, 1)
    mae_pair = np.sum(np.where(mask, np.abs(residual), 0.0), axis=1) / safe_counts
    mse_pair = np.sum(np.where(mask, residual * residual, 0.0), axis=1) / safe_counts
    norm_mae = mae_pair / den[None, :, 0]
    norm_mse = mse_pair / den[None, :, 1]
    objective = 0.5 * (float(np.sum(norm_mae[pair])) / pair_count + float(np.sum(norm_mse[pair])) / pair_count)
    objective += _REG * float(np.mean(W * W))

    active = ((raw > lo[None, None, :]) & (raw < hi[None, None, :])).astype(np.float64)
    grad_pred = np.zeros_like(pred)
    scale_mae = np.zeros_like(counts, dtype=np.float64)
    scale_mse = np.zeros_like(counts, dtype=np.float64)
    den_mae = np.broadcast_to(den[None, :, 0], counts.shape)
    den_mse = np.broadcast_to(den[None, :, 1], counts.shape)
    scale_mae[pair] = 0.5 / (pair_count * den_mae[pair]) / safe_counts[pair]
    scale_mse[pair] = 1.0 / (pair_count * den_mse[pair]) / safe_counts[pair]
    grad_pred += scale_mae[:, None, :] * np.sign(residual)
    grad_pred += scale_mse[:, None, :] * residual
    grad_pred *= mask.astype(np.float64) * active

    # decoder @ U is the fixed H x 2 map from W coordinates to trajectories.
    A = decoder_arr @ temporal_basis()[2]
    grad = np.einsum("nhc,hm,ncp->mp", grad_pred, A, r)
    grad += (2.0 * _REG / W.size) * W
    raw_norm = float(np.linalg.norm(grad))
    stats = {
        "raw_norm": raw_norm,
        "pair_count": float(pair_count),
        "mae": float(np.mean(norm_mae[pair])),
        "mse": float(np.mean(norm_mse[pair])),
    }
    return float(objective), grad, stats

def objective_and_grad_w(
    W: Any,
    r: Any,
    base_unclipped: Any,
    y: Any,
    mask: Any,
    lo: Any,
    hi: Any,
    den: Any,
    decoder: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, Dict[str, float]]:
    """Public analytic W objective/gradient helper for independent checks."""

    relation = _finite_array(r, "r", 3)
    base = _finite_array(base_unclipped, "base_unclipped", 3)
    truth_raw = np.asarray(y, dtype=np.float64)
    if truth_raw.shape != base.shape or relation.shape[0] != base.shape[0] or relation.shape[1] != base.shape[2]:
        raise ValueError("r, base_unclipped and y have incompatible shapes")
    observed = _mask_array(mask, truth_raw.shape, "mask")
    truth = _masked_float_array(truth_raw, observed, "y")
    low, high = _check_bounds(lo, hi, base.shape[2])
    norms = _finite_array(den, "den", 2)
    if norms.shape != (base.shape[2], 2) or np.any(norms <= 0):
        raise ValueError("den must have shape (C,2) and positive values")
    # This helper and fit_w share exactly the same physically clipped
    # objective.  Only fit_w additionally clips the optimizer gradient norm.
    return _w_objective_grad(
        _finite_array(W, "W", 2), relation, base, truth, observed, low, high, norms,
        decoder=decoder,
    )

def fit_w(
    r: Any,
    base_unclipped: Any,
    y: Any,
    mask: Any,
    lo: Any,
    hi: Any,
    den: Any,
    decoder: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit the four shared W parameters with the fixed 100-step Adam budget."""

    relation = _finite_array(r, "r", 3)
    base = _finite_array(base_unclipped, "base_unclipped", 3)
    truth_raw = np.asarray(y, dtype=np.float64)
    if truth_raw.shape != base.shape or relation.shape[0] != base.shape[0] or relation.shape[1] != base.shape[2]:
        raise ValueError("r, base_unclipped and y have incompatible shapes")
    observed = _mask_array(mask, truth_raw.shape, "mask")
    truth = _masked_float_array(truth_raw, observed, "y")
    low, high = _check_bounds(lo, hi, base.shape[2])
    norms = _finite_array(den, "den", 2)
    if norms.shape != (base.shape[2], 2) or np.any(norms <= 0):
        raise ValueError("den must have shape (C,2) and positive values")
    W = np.zeros((2, 2), dtype=np.float64)
    states = np.empty((101, 2, 2), dtype=np.float64)
    losses = np.empty(101, dtype=np.float64)
    grad_norms = np.empty(101, dtype=np.float64)
    preclip_norms = np.empty(101, dtype=np.float64)
    states[0] = W
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    step_stats: List[Dict[str, float]] = []
    for step in range(101):
        loss, grad, stats = _w_objective_grad(
            W, relation, base, truth, observed, low, high, norms,
            decoder=decoder,
        )
        losses[step] = loss
        raw_norm = float(np.linalg.norm(grad))
        preclip_norms[step] = raw_norm
        if raw_norm > 1.0:
            grad = grad / raw_norm
        grad_norms[step] = float(np.linalg.norm(grad))
        step_stats.append({**stats, "preclip_norm": raw_norm, "postclip_norm": grad_norms[step]})
        if step == _ADAM_STEPS:
            break
        m = _ADAM_BETA1 * m + (1.0 - _ADAM_BETA1) * grad
        v = _ADAM_BETA2 * v + (1.0 - _ADAM_BETA2) * (grad * grad)
        mhat = m / (1.0 - _ADAM_BETA1 ** (step + 1))
        vhat = v / (1.0 - _ADAM_BETA2 ** (step + 1))
        W = W - _ADAM_LR * mhat / (np.sqrt(vhat) + _ADAM_EPS)
        states[step + 1] = W
    best = int(np.argmin(losses))
    return {
        "weights": states[best].copy(),
        "states": states,
        "losses": losses,
        "best": best,
        "grad_stats": {
            "preclip_norm": preclip_norms,
            "postclip_norm": grad_norms,
            "steps": step_stats,
        },
    }

def fit_scales(hidden_A: Any, r_A: Any, x_A: Any, mask_A: Any) -> Dict[str, np.ndarray]:
    """Fit A-only scales used by the four prototype-key groups."""

    hidden = _finite_array(hidden_A, "hidden_A", 2)
    relation = _finite_array(r_A, "r_A", 3)
    values_raw = np.asarray(x_A, dtype=np.float64)
    if values_raw.ndim != 3:
        raise ValueError("x_A must have ndim=3")
    observed = _mask_array(mask_A, values_raw.shape, "mask_A")
    values = _masked_float_array(values_raw, observed, "x_A")
    if relation.shape[0] != hidden.shape[0] or values.shape[0] != hidden.shape[0] or relation.shape[1] != values.shape[2]:
        raise ValueError("A scale arrays have incompatible shapes")
    if values.shape[1] != 128:
        raise ValueError("the registered prefix length is 128")
    hidden_sd = np.std(hidden, axis=0)
    # Relation summaries are target-channel quantities; keep the channel
    # axis so a high-variance channel cannot rescale another channel's key.
    relation_sd = np.std(relation, axis=0)
    prefix_count = np.sum(observed, axis=1)
    prefix_sd_per = np.zeros((values.shape[0], values.shape[2]), dtype=np.float64)
    for i in range(values.shape[0]):
        for c in range(values.shape[2]):
            count = int(prefix_count[i, c])
            if count:
                vals = values[i, observed[i, :, c], c]
                prefix_sd_per[i, c] = float(np.std(vals))
    effect_sd = np.mean(prefix_sd_per, axis=0) if prefix_sd_per.shape[0] else np.ones(values.shape[2], dtype=np.float64)
    hidden_sd = np.where(hidden_sd <= 1.0e-6, 1.0, hidden_sd)
    relation_sd = np.where(relation_sd <= 1.0e-6, 1.0, relation_sd)
    effect_sd = np.where(effect_sd <= 1.0e-6, 1.0, effect_sd)
    return {
        "hidden_sd": hidden_sd,
        "relation_sd": relation_sd,
        "effect_sd": effect_sd,
        "prefix_sd": prefix_sd_per,
    }

def key_features(
    hidden: Any,
    r: Any,
    coverage: Any,
    candidates: Any,
    prefix_x: Any,
    prefix_mask: Any,
    lo: Optional[Any] = None,
    hi: Optional[Any] = None,
) -> np.ndarray:
    """Construct the raw 76-dimensional per-channel prototype key."""

    h = _finite_array(hidden, "hidden", 2)
    relation = _finite_array(r, "r", 3)
    cov = _finite_array(coverage, "coverage", 3)
    cand = _finite_array(candidates, "candidates", 4)
    prefix_raw = np.asarray(prefix_x, dtype=np.float64)
    if prefix_raw.ndim != 3:
        raise ValueError("prefix_x must have ndim=3")
    observed = _mask_array(prefix_mask, prefix_raw.shape, "prefix_mask")
    prefix = _masked_float_array(prefix_raw, observed, "prefix_x")
    n, channels, actions, H = cand.shape
    if actions != 3 or H != 128 or h.shape[0] != n or relation.shape != (n, channels, 2) or cov.shape != (n, channels, 2):
        raise ValueError("key input shapes do not match (N,C,3,128)/(N,64)/(N,C,2)")
    if prefix.shape != (n, H, channels):
        raise ValueError("prefix_x must have shape (N,128,C)")
    if lo is None or hi is None:
        low = high = None
    else:
        low, high = _check_bounds(lo, hi, channels)
    _, P, _ = temporal_basis()
    effects = cand - cand[:, :, 1:2, :]
    out = np.empty((n, channels, 76), dtype=np.float64)
    out[:, :, :64] = h[:, None, :]
    out[:, :, 64:66] = relation
    out[:, :, 66:68] = cov
    for k, action_index in enumerate((0, 2)):
        effect = effects[:, :, action_index, :]
        mean_effect = np.mean(effect, axis=2)
        slope_effect = np.einsum("h,nch->nc", P[1], effect)
        rms_effect = np.sqrt(np.mean(effect * effect, axis=2))
        if low is None or high is None:
            boundary = np.zeros_like(mean_effect)
        else:
            boundary = np.mean(
                (np.isclose(cand[:, :, action_index, :], low[None, :, None], rtol=0.0, atol=1.0e-12)
                 | np.isclose(cand[:, :, action_index, :], high[None, :, None], rtol=0.0, atol=1.0e-12)),
                axis=2,
            )
        start = 68 + 4 * k
        out[:, :, start : start + 4] = np.stack((mean_effect, slope_effect, rms_effect, boundary), axis=-1)
    # Prefix is a required information-flow argument.  Its values are not
    # appended to the key; checking the mask here ensures no hidden NaN path.
    return out

def scale_keys(raw: Any, scales: Mapping[str, Any]) -> np.ndarray:
    """Apply A-only group scales to raw 76-dimensional keys."""

    arr = _finite_array(raw, "raw keys", 3)
    if arr.shape[-1] != 76:
        raise ValueError("raw keys must end in 76 dimensions")
    hidden_sd = _finite_array(scales["hidden_sd"], "hidden_sd", 1)
    relation_sd = _finite_array(scales["relation_sd"], "relation_sd", 2)
    effect_sd = _finite_array(scales["effect_sd"], "effect_sd", 1)
    channels = arr.shape[1]
    if hidden_sd.shape != (64,) or relation_sd.shape != (channels, 2) or effect_sd.shape != (channels,):
        raise ValueError("key scale shapes are incompatible")
    out = arr.copy()
    out[:, :, :64] /= hidden_sd[None, None, :]
    out[:, :, 64:66] /= relation_sd[None, :, :]
    out[:, :, 68:71] /= effect_sd[None, :, None]
    out[:, :, 72:75] /= effect_sd[None, :, None]
    return out
