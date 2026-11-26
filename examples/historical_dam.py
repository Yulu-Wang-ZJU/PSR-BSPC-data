"""Exercise both historical DAM routes with explicitly synthetic arrays."""
import json
import numpy as np
from . import common  # CPU runtime settings before importing TensorFlow
from core.psr_features import basis
from core.support_api import single_channel as single
from core.support_api.single_fit import fit as fit_template
from core.support_api.fit import fit_single_readout, fit_rule
from core.support_api import key_core, conditioning, rule
from core.support_api.common import design, metrics


def single_channel():
    import tensorflow as tf
    from core.tfkan.layers import DenseKAN
    tf.keras.utils.set_random_seed(21)
    rng = np.random.default_rng(21)
    n = 7
    hidden = rng.normal(0, .1, (n, 64)).astype(np.float32)
    ids = list(range(n - 1))
    u, sd = single.condition(hidden, ids, ids, False)
    qu, qsd = single.condition(hidden, [n - 1], ids, False)
    kan = DenseKAN(64); kan(tf.zeros((1, 64)))
    head = tf.keras.layers.Dense(8); head(tf.zeros((1, 64)))
    saved = [w.copy() for layer in [kan, head] for w in layer.get_weights()]
    tail = dict(grid=kan.grid.numpy(), spline=kan.spline_kernel.numpy(),
                factor=kan.scale_factor.numpy(), bias=kan.bias.numpy(),
                kernel=head.kernel.numpy(), head_bias=head.bias.numpy(), order=3)
    B = np.broadcast_to(basis(128), (n, 8, 128)).copy()
    recent = np.zeros((n, 1), np.float32)
    bounds = dict(lo=np.array([-10.]), hi=np.array([10.]))
    mask = np.ones((n - 1, 128, 1), bool)
    h = tf.constant(hidden[:-1]); s = tf.constant(sd)
    def predict(v):
        adjusted = h + v[:64] * h + v[64:] * s
        coeff = tf.reshape(head(kan(adjusted)), [-1, 1, 8])
        return tf.einsum('nck,nkh->nhc', coeff, B[:-1])
    original = predict(tf.zeros(128)).numpy()
    targets = original + .025 * np.sin(np.linspace(0, np.pi, 128))[None, :, None]
    den = np.maximum(single.metrics(original, targets, mask)[0].mean(0), 1e-8)
    weight = tf.constant(single.weights(mask), tf.float32)
    truth = tf.constant(targets, tf.float32)
    def objective(v):
        err = tf.clip_by_value(predict(v), -10., 10.) - truth
        return (.5 * (tf.reduce_sum(weight * tf.abs(err)) / den[0]
                      + tf.reduce_sum(weight * err**2) / den[1])
                + .001 * tf.reduce_mean(v**2))
    fitted = fit_template(tf, objective, 128)
    labels = [single.label(0, fitted['weights'], hidden[i:i+1], sd[i:i+1],
                           B[i:i+1], recent[i:i+1], tail, bounds,
                           targets[i:i+1], mask[i:i+1], den)['label'] for i in ids]
    beta = fit_single_readout(u, np.asarray(labels))
    z = np.clip(np.c_[qu, np.ones(1)] @ beta, -1., 1.)
    pred = single.predict_np(fitted['weights'], z, hidden[-1:], qsd,
                             B[-1:], recent[-1:], tail, bounds)
    zero = single.predict_np(fitted['weights'], [0.], hidden[-1:], qsd,
                             B[-1:], recent[-1:], tail, bounds)
    direct = (head(kan(hidden[-1:])).numpy().reshape(1, 1, 8) @ B[-1:]).transpose(0, 2, 1)
    np.testing.assert_allclose(zero, direct, rtol=1e-4, atol=1e-6)
    for a, b in zip(saved, [w for layer in [kan, head] for w in layer.get_weights()]):
        np.testing.assert_array_equal(a, b)
    assert pred.shape == (1, 128, 1) and np.isfinite(pred).all()
    return dict(shape=list(pred.shape), template_steps=80,
                selected_template_step=int(fitted['best']),
                ridge_parameters=len(beta), query_scalar=float(z[0]),
                predictor_unchanged=True, zero_correction_matches=True)


def multichannel():
    rng = np.random.default_rng(31)
    n, channels = 13, 4
    t = np.linspace(0, 2 * np.pi, 128)
    prefix = np.stack([np.stack([np.sin(t + i * .05) * (1 + c * .1)
                                 + .02 * rng.normal(size=128) for c in range(channels)], -1)
                       for i in range(n)])
    mask = np.ones_like(prefix, bool)
    raw = .8 * prefix + .05
    lo, hi = np.full(channels, -10.), np.full(channels, 10.)
    rel = key_core.relation_features(prefix, mask, raw)
    B = basis(128).T.astype(float)
    _, _, U = key_core.temporal_basis()
    A, S, Q = np.arange(6), np.arange(6, 12), np.array([12])
    target_delta = np.einsum('tk,nck->ntc', B @ U, rel['r'])
    reference_truth = raw[A] + .15 * target_delta[A]
    reference_den = np.maximum(metrics(raw[A], reference_truth, mask[A]).mean(0), 1e-12)
    trial_fit = key_core.fit_w(rel['r'][A], raw[A], reference_truth, mask[A],
                              lo, hi, reference_den, decoder=B)
    delta = key_core.direction(rel['r'], trial_fit['weights'], decoder=B)['delta']
    candidates = key_core.make_candidates(raw, delta, lo, hi)
    hidden = rng.normal(0, .1, (n, 64))
    keys = key_core.key_features(hidden, rel['r'], rel['coverage'], candidates,
                                 prefix, mask, lo, hi)
    # Standardization and PCA use reference records A, never the query Q.
    scales = key_core.fit_scales(hidden[A], rel['r'][A], prefix[A], mask[A])
    lib = dict(keys=key_core.scale_keys(keys, scales), A=A)
    g = conditioning.geometry(lib)
    f = conditioning.features(lib['keys'], g)
    targets = raw[S] + .15 * target_delta[S]
    base_metrics = metrics(raw[S], targets, mask[S])
    reference_metrics = metrics(raw[A], reference_truth, mask[A])
    record_ref = np.concatenate([reference_metrics.mean(1), base_metrics.mean(1)])
    record_den = np.maximum(record_ref.mean(0), 1e-12)
    threshold = np.median((record_ref / record_den).mean(1))
    good = (base_metrics.mean(1) / record_den).mean(1) <= threshold
    z = dict(raw=raw[S], y=targets, mask=mask[S], lo=lo, hi=hi,
             den=np.maximum(reference_metrics.mean(0), 1e-12),
             baseline_metrics=base_metrics, good=good,
             design=design(B, rel['r'][S], f[S]), regularizer_denominator=4)
    groups = np.asarray([f'synthetic_{i}' for i in S])
    pack = rule.build_episode(z, groups)
    fitted = fit_rule(pack)
    pred = rule.predict(fitted['weights'], fitted['full_direction'], raw[Q],
                        rel['r'][Q], B, f[Q], lo, hi)
    zero = rule.predict(np.zeros_like(fitted['weights']), fitted['full_direction'],
                        raw[Q], rel['r'][Q], B, f[Q], lo, hi)
    np.testing.assert_array_equal(zero, np.clip(raw[Q], lo, hi))
    assert pred.shape == (1, 128, 4) and np.isfinite(pred).all()
    assert fitted['losses'].min() <= fitted['losses'][0]
    assert rule.objective(fitted['weights'], pack)['feasible']
    for episode in pack['members']:
        assert not set(groups[episode['support']]) & set(groups[episode['query']])
    # Check the analytic objective gradient away from the clipping boundaries.
    a = np.full(len(fitted['weights']), 1e-3)
    analytic = rule.objective(a, pack)['gradient']
    j = int(np.argmax(np.abs(analytic))); eps = 1e-6
    plus = a.copy(); minus = a.copy(); plus[j] += eps; minus[j] -= eps
    numeric = (rule.objective(plus, pack)['loss'] - rule.objective(minus, pack)['loss']) / (2*eps)
    np.testing.assert_allclose(analytic[j], numeric, rtol=2e-3, atol=1e-5)
    # Exercise accepted updates separately from the constrained zero fallback.
    free_z = dict(z, raw=np.zeros_like(raw[S]), y=np.ones_like(raw[S]),
                  design=np.ones_like(z['design']),
                  good=np.zeros(len(S), bool), den=np.ones((channels, 2)))
    free_pack = rule.build_episode(free_z, groups)
    free_fit = fit_rule(free_pack)
    assert free_fit['accepted'].any()
    assert free_fit['losses'].min() < free_fit['losses'][0]
    return dict(shape=list(pred.shape), rate_parameters=len(fitted['weights']),
                fitting_steps=100, accepted_steps=int(fitted['accepted'].sum()),
                zero_correction_matches=True, constraints_satisfied=True,
                objective_gradient_checked=True, reference_fit_query_disjoint=True,
                unconstrained_example_accepted_steps=int(free_fit['accepted'].sum()))


if __name__ == '__main__':
    print(json.dumps(dict(example='synthetic_api_check', single=single_channel(),
                          multichannel=multichannel()), indent=2))
