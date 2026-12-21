"""Tests for arcasleep_xylem.ihr_encoder."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from arcasleep_xylem.ihr_encoder import (
    SAMPLES_PER_EPOCH,
    HybridTCN,
    bin_heart_rate,
    heart_rate_grid,
)
from arcasleep_xylem.tcn import TCNConfig


def _beats(n_epochs: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ibi = rng.uniform(0.8, 1.1, size=n_epochs * 40)
    t = np.cumsum(ibi)
    keep = t < n_epochs * 30.0
    return t[keep], 60.0 / ibi[keep]


def test_bin_heart_rate_means_beats_per_bin():
    t = np.array([0.2, 0.7, 1.5, 4.2])
    bpm = np.array([60.0, 70.0, 80.0, 90.0])
    ts, v = bin_heart_rate(t, bpm, 1.0)
    np.testing.assert_allclose(ts, [1.0, 2.0, 5.0])
    np.testing.assert_allclose(v, [65.0, 80.0, 90.0])


def test_heart_rate_grid_marks_gaps_missing():
    t, bpm = _beats(20)
    gap = (t > 300) & (t < 330)
    grid = heart_rate_grid(t[~gap], bpm[~gap], 20)
    assert grid.shape == (20 * SAMPLES_PER_EPOCH, 3)
    in_gap = grid[int(310 * SAMPLES_PER_EPOCH / 30) : int(320 * SAMPLES_PER_EPOCH / 30)]
    assert not in_gap[:, 2].any() and not in_gap[:, 0].any()
    assert grid[:, 2].mean() > 0.9


def test_hybrid_tcn_runs_with_and_without_encoder():
    n_ep, n_feat = 16, 5
    t, bpm = _beats(n_ep)
    high = jnp.asarray(heart_rate_grid(*bin_heart_rate(t, bpm, 5.0), n_ep, 5.0))[None]
    feats = jnp.zeros((1, n_ep, n_feat))
    present = jnp.ones((1, n_ep), bool)
    for use_encoder in (True, False):
        model = HybridTCN(TCNConfig(d_model=16, dilations=(1, 2), n_out=4), use_encoder)
        variables = model.init(jax.random.PRNGKey(0), high, feats, present)
        logits = model.apply(variables, high, feats, present)
        assert logits.shape == (1, n_ep, 4)
        assert bool(jnp.all(jnp.isfinite(logits)))
