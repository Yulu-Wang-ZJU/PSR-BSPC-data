"""Synthetic inputs for API examples, not the paper's experimental data."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import numpy as np
from core import psr_core


def records(channels, count=8, seed=17):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 3, 256)
    result = []
    for i in range(count):
        values = np.stack([
            .4 * np.sin(t + .1 * c + .15 * i) + .1 * t + .02 * rng.normal(size=256)
            for c in range(channels)
        ], axis=-1).astype(np.float32)
        mask = rng.random(values.shape) > .04
        result.append(dict(values=values, mask=mask, cut=128,
                           id=f"synthetic_{i}", group=f"synthetic_{i}"))
    return result


def training_arrays(training_records):
    """Fit all normalization from these training records; y is absolute normalized."""
    values = np.stack([r['values'] for r in training_records])
    mask = np.stack([r['mask'] for r in training_records])
    count = mask.sum((0, 1))
    mean = np.where(mask, values, 0).sum((0, 1)) / count
    scale = np.sqrt(np.where(mask, (values - mean)**2, 0).sum((0, 1)) / count)
    scale = np.maximum(scale, 1e-6)
    arr = psr_core.batch(training_records, mean, scale, training=True)
    feature_mean = arr['x'].mean((0, 1))
    feature_scale = np.maximum(arr['x'].std((0, 1)), 1e-6)
    arr['x'] = ((arr['x'] - feature_mean) / feature_scale).astype(np.float32)
    residual = arr['y'].copy()
    m = arr['mask']
    counts = m.sum(1)
    available = counts > 0
    def average(point):
        channel = (point * m).sum(1) / np.maximum(counts, 1)
        return np.mean((channel * available).sum(1) / np.maximum(available.sum(1), 1))
    loss_scale = np.maximum([average(np.sqrt(residual**2 + 1e-6)),
                             average(residual**2)], 1e-6).astype(np.float32)
    # The feature batching API returns targets relative to the recent mean.
    # The benchmark trainer restores that mean on predictions, so restore it on y too.
    arr['y'] += arr['anchor'][:, None, :]
    channels = len(mean)
    state = dict(mean=mean.astype(np.float32), scale=scale.astype(np.float32),
                 feature_mean=feature_mean, feature_scale=feature_scale,
                 loss_scale=loss_scale, lo=np.full(channels, -10., np.float32),
                 hi=np.full(channels, 10., np.float32))
    return arr, state
