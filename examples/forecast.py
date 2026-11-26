"""Run whole-segment prediction and prefix-only head adaptation on synthetic inputs."""
import argparse
import json
import numpy as np
from .common import records, training_arrays
from core.architecture import psr_model
from core.benchmark_trainer import trainer
from core import psr_core


def run(channels):
    rr = records(channels)
    arr, sc = training_arrays(rr[:-1])
    model = psr_model(channels, seed=42)
    step = trainer(model, 'PSR', 3e-4, sc['loss_scale'])
    losses = [step(arr, np.arange(min(8, len(arr['x'])))) for _ in range(3)]
    before = [w.copy() for w in model['model'].arrays()]
    grids = [layer.grid.numpy().copy() for layer in model['model'].layers
             if hasattr(layer, 'grid')]
    query = rr[-1]
    prefix, mask = query['values'][:128].copy(), query['mask'][:128].copy()
    pred, original, info = psr_core.adapt_predict(
        prefix, mask, 256, sc, model['lib'], model['head'],
        model['forward'], model['encode'])
    assert pred.shape == (128, channels) and np.isfinite(pred).all()
    assert info['steps_attempted'] == 5
    assert info['guard_loss_after'] <= info['guard_loss_before']
    assert info['uses_unobserved_targets'] is False
    for a, b in zip(before, model['model'].arrays()):
        np.testing.assert_array_equal(a, b)
    for a, layer in zip(grids, [l for l in model['model'].layers if hasattr(l, 'grid')]):
        np.testing.assert_array_equal(a, layer.grid.numpy())
    # Prediction has no future-target argument. Mutating the record's future must
    # therefore leave the result unchanged when the same prefix is supplied.
    query['values'][128:] = 9999
    second, _, _ = psr_core.adapt_predict(
        query['values'][:128], mask, 256, sc, model['lib'], model['head'],
        model['forward'], model['encode'])
    np.testing.assert_allclose(pred, second, rtol=0, atol=1e-6)
    # Verify the documented fallback when the selection interval has no data.
    missing = mask.copy(); missing[int(.8 * len(mask)):] = False
    fallback, unchanged, fallback_info = psr_core.adapt_predict(
        prefix, missing, 256, sc, model['lib'], model['head'],
        model['forward'], model['encode'])
    np.testing.assert_array_equal(fallback, unchanged)
    assert fallback_info['selected_step'] == 0
    # A controlled linear signal checks the branch that retains a nonzero update.
    # This small head isolates adaptation logic; it is not a replacement PSR model.
    tf = model['lib']
    toy_head = tf.keras.layers.Dense(8 * channels, kernel_initializer='zeros',
                                     bias_initializer='zeros')
    toy_head(tf.ones((1, 1)))
    toy_initial = [w.copy() for w in toy_head.get_weights()]
    def toy_encode(x):
        return tf.ones((tf.shape(x)[0], 1))
    def toy_forward(x, training=False):
        return tf.reshape(toy_head(toy_encode(x)), [-1, channels, 8])
    trend = np.broadcast_to(np.linspace(0, 1, 128)[:, None], (128, channels)).copy()
    _, _, accepted = psr_core.adapt_predict(
        trend, np.ones_like(trend, bool), 256, sc, tf, toy_head, toy_forward, toy_encode)
    assert accepted['selected_step'] > 0
    assert accepted['guard_loss_after'] < accepted['guard_loss_before']
    for a, b in zip(toy_initial, toy_head.get_weights()):
        np.testing.assert_array_equal(a, b)
    return dict(example='synthetic_api_check', channels=channels,
                prediction_shape=list(pred.shape), training_losses=losses,
                selected_step=info['selected_step'],
                selection_loss_before=info['guard_loss_before'],
                selection_loss_after=info['guard_loss_after'],
                head_restored=True, encoder_unchanged=True,
                future_targets_not_used=True, missing_selection_fallback=True,
                controlled_head_update_selected=int(accepted['selected_step']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--channels', type=int, choices=[1, 4], default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.channels), indent=2))
