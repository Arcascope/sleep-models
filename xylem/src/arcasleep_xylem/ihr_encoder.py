"""Learned per-epoch heart-rate encoder in front of Xylem's TCN.

The encoder follows Sridhar et al. 2020 (*npj Digital Medicine* 3:106): residual 1-D conv blocks
over a window of instantaneous heart rate around each epoch. Here it has 5 blocks
(3 -> 6 -> 12 -> 24 -> 48 -> 96 channels), each with BatchNorm and a squeeze-excitation gate, and
reads a 256-sample window (2 min) centred on each 30-s epoch of a 64-samples-per-epoch grid.
Its 768 outputs per epoch are concatenated with the epoch's engineered features and passed to
:class:`arcasleep_xylem.tcn.XylemTCN`.

Heart rate reaches the grid from its recorded timestamps (:func:`heart_rate_grid`): samples are
z-scored over the recording and linearly interpolated; grid points with no sample within
``max(3 s, 0.75 x bin width)`` are marked missing and set to 0. :func:`bin_heart_rate` turns beats
into watch-like samples: each bin holds the mean of the beats inside it, and a bin with no beat
has no sample.
"""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from arcasleep_xylem.tcn import TCNConfig, XylemTCN

SAMPLES_PER_EPOCH = 64
GRID_HZ = SAMPLES_PER_EPOCH / 30.0
WIN = 256
HOP = SAMPLES_PER_EPOCH
ENC_CH = (6, 12, 24, 48, 96)
SLOPE = 0.15
SE_RATIO = 4
HIGH_RES_CHANNELS = 3  # z-scored heart rate, unused (zero), sample present


def bin_heart_rate(t: np.ndarray, bpm: np.ndarray, width_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean bpm of the beats in each ``width_s`` bin that has any, stamped at the bin's end."""
    k = np.floor(np.asarray(t, dtype=np.float64) / width_s).astype(np.int64)
    uk, inv = np.unique(k, return_inverse=True)
    mean = np.bincount(inv, weights=np.asarray(bpm, dtype=np.float64)) / np.bincount(inv)
    return (uk + 1) * width_s, mean


def heart_rate_grid(
    t: np.ndarray, bpm: np.ndarray, n_epochs: int, width_s: float | None = None
) -> np.ndarray:
    """``(n_epochs * 64, 3)`` encoder input from heart-rate samples at times ``t`` (s from epoch 0).

    ``width_s`` is the bin width the samples came from (``None`` for beats).
    """
    n = n_epochs * SAMPLES_PER_EPOCH
    out = np.zeros((n, HIGH_RES_CHANNELS), np.float32)
    t = np.asarray(t, dtype=np.float64)
    bpm = np.asarray(bpm, dtype=np.float64)
    if len(t) < 10:
        return out
    z = (bpm - bpm.mean()) / (bpm.std() + 1e-8)
    grid = np.arange(n) / GRID_HZ
    idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    near = np.minimum(np.abs(grid - t[idx - 1]), np.abs(grid - t[idx]))
    q = near < max(3.0, 0.75 * (width_s or 0.0))
    out[:, 0] = np.where(q, np.interp(grid, t, z), 0.0)
    out[:, 2] = q
    return out


def _bn(train: bool):
    return nn.BatchNorm(use_running_average=not train, momentum=0.9, epsilon=1e-5)


class ChannelSE(nn.Module):
    ch: int

    @nn.compact
    def __call__(self, x):  # (N, L, C)
        s = x.mean(axis=1)
        s = nn.relu(nn.Dense(self.ch // SE_RATIO, name="fc1")(s))
        s = nn.sigmoid(nn.Dense(self.ch, name="fc2")(s))
        return x * s[:, None, :]


class ResConvBlock(nn.Module):
    """2 x [conv k=3 (no bias), BatchNorm, LeakyReLU 0.15], 2x max-pool, squeeze-excitation,
    plus the input resized (nearest neighbour) to the output's length and channel count."""

    out_ch: int

    @nn.compact
    def __call__(self, x, train: bool):
        h = x
        for i in range(2):
            h = nn.Conv(self.out_ch, (3,), padding="SAME", use_bias=False, name=f"conv{i}")(h)
            h = nn.leaky_relu(_bn(train)(h), SLOPE)
        h = nn.max_pool(h, (2,), strides=(2,))
        h = ChannelSE(self.out_ch, name="se")(h)
        in_ch, in_len = x.shape[-1], x.shape[1]
        t_idx = (jnp.arange(h.shape[1]) * in_len) // h.shape[1]
        c_idx = (jnp.arange(self.out_ch) * in_ch) // self.out_ch
        return h + x[:, t_idx][..., c_idx]


class HybridTCN(nn.Module):
    """Heart-rate encoder (optional) + engineered features -> XylemTCN.

    ``high_res`` is ``(B, T * 64, 3)``, ``feats`` ``(B, T, F)``, ``present`` ``(B, T)``.
    With ``use_encoder=False`` this is XylemTCN on the features alone.
    """

    tcn: TCNConfig
    use_encoder: bool

    @nn.compact
    def __call__(self, high_res, feats, present, train: bool = False):
        x = feats
        if self.use_encoder:
            b, n_ep = feats.shape[0], feats.shape[1]
            xp = jnp.pad(high_res, ((0, 0), (WIN // 2, WIN // 2 - 1), (0, 0)))
            idx = jnp.arange(n_ep)[:, None] * HOP + jnp.arange(WIN)[None, :]
            h = xp[:, idx].reshape(b * n_ep, WIN, high_res.shape[-1])
            for i, c in enumerate(ENC_CH):
                h = ResConvBlock(c, name=f"enc{i}")(h, train)
            x = jnp.concatenate([h.reshape(b, n_ep, -1), feats], -1)
        return XylemTCN(self.tcn, name="tcn")(x, present, train)
