"""Learned per-epoch heart-rate encoder (Sridhar et al. 2020) in front of Xylem's TCN.

Follows Sridhar et al. (2020, *npj Digital Medicine* 3:106): 5 residual 1-D conv blocks
(3 -> 6 -> 12 -> 24 -> 48 -> 96 channels) with BatchNorm and squeeze-excitation over a
256-sample (2-min) window centred on each 30-s epoch of a 64-samples-per-epoch grid.
Its 768 outputs per epoch are concatenated with the epoch's engineered features and
passed to :class:`arcasleep_xylem.tcn.XylemTCN` (supporting arbitrary sequence length ``T``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict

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
    """Mean bpm of the samples in each ``width_s`` bin that has any, stamped at bin end."""
    t_arr = np.asarray(t, dtype=np.float64)
    b_arr = np.asarray(bpm, dtype=np.float64)
    ok = np.isfinite(t_arr) & np.isfinite(b_arr) & (b_arr >= 25.0) & (b_arr <= 220.0)
    t_arr, b_arr = t_arr[ok], b_arr[ok]
    if len(t_arr) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    k = np.floor(t_arr / width_s).astype(np.int64)
    uk, inv = np.unique(k, return_inverse=True)
    mean = np.bincount(inv, weights=b_arr) / np.bincount(inv)
    return (uk + 1) * width_s, mean


def heart_rate_grid(
    t: np.ndarray,
    bpm: np.ndarray,
    n_epochs: int,
    width_s: float | None = 5.0,
) -> np.ndarray:
    """Build ``(n_epochs * 64, 3)`` encoder input from heart-rate samples at times ``t`` (s from epoch 0).

    ``width_s`` is the bin width the samples came from (``None`` for raw beat-level IBI).
    """
    n = n_epochs * SAMPLES_PER_EPOCH
    out = np.zeros((n, HIGH_RES_CHANNELS), dtype=np.float32)
    t_arr = np.asarray(t, dtype=np.float64)
    b_arr = np.asarray(bpm, dtype=np.float64)
    if len(t_arr) < 10 or n == 0:
        return out
    order = np.argsort(t_arr)
    t_arr, b_arr = t_arr[order], b_arr[order]
    z = (b_arr - b_arr.mean()) / (b_arr.std() + 1e-8)
    grid = np.arange(n, dtype=np.float64) / GRID_HZ
    idx = np.clip(np.searchsorted(t_arr, grid), 1, len(t_arr) - 1)
    near = np.minimum(np.abs(grid - t_arr[idx - 1]), np.abs(grid - t_arr[idx]))
    q = near < max(3.0, 0.75 * (width_s or 0.0))
    out[:, 0] = np.where(q, np.interp(grid, t_arr, z), 0.0)
    out[:, 2] = q.astype(np.float32)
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
    plus nearest-neighbour resized residual skip."""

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
    """Optional Sridhar-style 1D-CNN heart-rate encoder + engineered features -> XylemTCN.

    ``high_res`` is ``(B, T * 64, 3)``, ``feats`` is ``(B, T, F)``, ``present`` is ``(B, T)``.
    Works for arbitrary sequence length ``T``.
    """

    tcn: TCNConfig
    use_encoder: bool = True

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


def init_hybrid_tcn(
    cfg: TCNConfig,
    n_features: int,
    *,
    use_encoder: bool = True,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(params, batch_stats)`` for one HybridTCN seed."""
    model = HybridTCN(cfg, use_encoder=use_encoder)
    hr0 = jnp.zeros((1, 4 * SAMPLES_PER_EPOCH, HIGH_RES_CHANNELS), dtype=jnp.float32)
    f0 = jnp.zeros((1, 4, n_features), dtype=jnp.float32)
    p0 = jnp.ones((1, 4), dtype=bool)
    variables = model.init(jax.random.PRNGKey(seed), hr0, f0, p0, train=False)
    return variables["params"], variables.get("batch_stats", {})


def predict_hybrid_probs(
    cfg: TCNConfig,
    params_list: list[dict[str, Any]],
    batch_stats_list: list[dict[str, Any]] | None,
    x: np.ndarray,
    high_res: np.ndarray | None,
    *,
    present: np.ndarray | None = None,
    use_encoder: bool = True,
    chunk_epochs: int = 2880,
    overlap_epochs: int = 768,
) -> np.ndarray:
    """Average softmax probabilities ``(T, cfg.n_out)`` across all HybridTCN ensemble seeds."""
    x_arr = np.asarray(x, dtype=np.float32)
    n_ep = x_arr.shape[0]
    if n_ep == 0:
        return np.empty((0, cfg.n_out), dtype=np.float64)
    pres = np.ones(n_ep, dtype=bool) if present is None else np.asarray(present, dtype=bool)
    if high_res is None:
        hr_arr = np.zeros((n_ep * SAMPLES_PER_EPOCH, HIGH_RES_CHANNELS), dtype=np.float32)
    else:
        hr_arr = np.asarray(high_res, dtype=np.float32)
        expected = n_ep * SAMPLES_PER_EPOCH
        if hr_arr.shape[0] < expected:
            pad = np.zeros((expected - hr_arr.shape[0], HIGH_RES_CHANNELS), dtype=np.float32)
            hr_arr = np.concatenate([hr_arr, pad], axis=0)
        elif hr_arr.shape[0] > expected:
            hr_arr = hr_arr[:expected]

    model = HybridTCN(cfg, use_encoder=use_encoder)
    bs_list = batch_stats_list if batch_stats_list is not None else [{} for _ in params_list]

    def _run_block(x_sub: np.ndarray, hr_sub: np.ndarray, pr_sub: np.ndarray) -> np.ndarray:
        xj = jnp.asarray(x_sub[None, ...], dtype=jnp.float32)
        hrj = jnp.asarray(hr_sub[None, ...], dtype=jnp.float32)
        prj = jnp.asarray(pr_sub[None, ...], dtype=bool)
        acc = np.zeros((x_sub.shape[0], cfg.n_out), dtype=np.float64)
        for params, bstats in zip(params_list, bs_list, strict=True):
            vars_ = {"params": params, "batch_stats": bstats} if bstats else {"params": params}
            logits = model.apply(vars_, hrj, xj, prj, train=False)
            acc += np.asarray(jax.nn.softmax(logits[0], axis=-1), dtype=np.float64)
        return acc / max(len(params_list), 1)

    if n_ep <= chunk_epochs:
        return _run_block(x_arr, hr_arr, pres)

    out = np.zeros((n_ep, cfg.n_out), dtype=np.float64)
    weights = np.zeros((n_ep, 1), dtype=np.float64)
    start = 0
    while start < n_ep:
        end = min(n_ep, start + chunk_epochs)
        p_sub = _run_block(
            x_arr[start:end],
            hr_arr[start * SAMPLES_PER_EPOCH : end * SAMPLES_PER_EPOCH],
            pres[start:end],
        )
        lo = 0 if start == 0 else overlap_epochs // 2
        hi = (end - start) if end == n_ep else (end - start) - overlap_epochs // 2
        out[start + lo : start + hi] += p_sub[lo:hi]
        weights[start + lo : start + hi] += 1.0
        if end == n_ep:
            break
        start = end - overlap_epochs
    return out / np.clip(weights, 1.0, None)


def save_hybrid_safetensors(
    params_list: list[dict[str, Any]],
    batch_stats_list: list[dict[str, Any]] | None,
    path: Path,
) -> None:
    """Save HybridTCN seed ensembles (params + batch_stats) to a single safetensors file."""
    from safetensors.numpy import save_file

    tensors: dict[str, np.ndarray] = {}
    bs_list = batch_stats_list if batch_stats_list is not None else [{} for _ in params_list]
    for k, (params, bstats) in enumerate(zip(params_list, bs_list, strict=True)):
        for key, val in flatten_dict(params, sep="/").items():
            tensors[f"member{k}/params/{key}"] = np.asarray(val, dtype=np.float32)
        if bstats:
            for key, val in flatten_dict(bstats, sep="/").items():
                tensors[f"member{k}/batch_stats/{key}"] = np.asarray(val, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def load_hybrid_safetensors(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load HybridTCN ``(params_list, batch_stats_list)`` saved by :func:`save_hybrid_safetensors`."""
    from safetensors.numpy import load_file

    raw = load_file(str(path))
    p_grouped: dict[int, dict[str, Any]] = {}
    b_grouped: dict[int, dict[str, Any]] = {}
    for full_key, arr in raw.items():
        prefix, kind, rest = full_key.split("/", 2)
        idx = int(prefix.removeprefix("member"))
        if kind == "params":
            p_grouped.setdefault(idx, {})[rest] = jnp.asarray(arr)
        elif kind == "batch_stats":
            b_grouped.setdefault(idx, {})[rest] = jnp.asarray(arr)
        else:
            raise ValueError(f"Unexpected hybrid safetensors key: {full_key!r}")
    indices = sorted(p_grouped)
    params_list = [unflatten_dict(p_grouped[k], sep="/") for k in indices]
    bs_list = [unflatten_dict(b_grouped[k], sep="/") if k in b_grouped else {} for k in indices]
    return params_list, bs_list


def train_hybrid_5stage_seed(
    cfg: TCNConfig,
    tr_feats: np.ndarray,
    tr_high_res: np.ndarray,
    tr_present: np.ndarray,
    tr_y5: np.ndarray,
    va_feats: np.ndarray,
    va_high_res: np.ndarray,
    va_present: np.ndarray,
    va_y5: np.ndarray,
    *,
    use_encoder: bool = True,
    seed: int = 0,
    n_epochs: int = 40,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    feature_noise: float = 0.1,
    eval_every: int = 2,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Train one 5-stage HybridTCN seed with cosine-warmup AdamW and val-kappa5 early stopping.

    ``tr_feats`` / ``va_feats`` are already scaled ``(N, T, F)`` float32 arrays.
    Returns ``(best_params, best_batch_stats, best_val_k5)``.
    """
    import optax
    from sklearn.metrics import cohen_kappa_score

    n_tr, seq_len, n_feat = tr_feats.shape
    model = HybridTCN(cfg, use_encoder=use_encoder)
    hr0 = (
        jnp.zeros((1, seq_len * SAMPLES_PER_EPOCH, HIGH_RES_CHANNELS), dtype=jnp.float32)
        if use_encoder
        else jnp.zeros((1, 1, HIGH_RES_CHANNELS), dtype=jnp.float32)
    )
    variables = model.init(
        jax.random.PRNGKey(seed),
        hr0,
        jnp.zeros((1, seq_len, n_feat), dtype=jnp.float32),
        jnp.ones((1, seq_len), dtype=bool),
        train=False,
    )
    params = variables["params"]
    bstats = variables.get("batch_stats", {})

    spe = max(1, n_tr // batch_size)
    total_steps = spe * n_epochs
    sched = optax.warmup_cosine_decay_schedule(
        0.0, lr, min(300, max(1, total_steps // 10)), total_steps, lr * 0.01
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=weight_decay))
    opt_state = tx.init(params)

    def fwd(p, bs, h, f, pr, train, rng=None):
        vars_ = {"params": p, "batch_stats": bs} if use_encoder else {"params": p}
        kw = {"rngs": {"dropout": rng}} if train else {}
        if use_encoder and train:
            out, upd = model.apply(
                vars_, h.astype(jnp.float32), f, pr, train=True, mutable=["batch_stats"], **kw
            )
            return out, upd["batch_stats"]
        return model.apply(vars_, h.astype(jnp.float32), f, pr, train=train, **kw), bs

    @jax.jit
    def train_step(p, bs, opt_s, h, f, pr, yb, rng):
        rng, nk = jax.random.split(rng)
        if feature_noise > 0.0:
            f = f + feature_noise * jax.random.normal(nk, f.shape) * pr[..., None]

        def loss_fn(cur_p):
            logits, nbs = fwd(cur_p, bs, h, f, pr, True, rng)
            m = (yb >= 0) & pr
            y_safe = jnp.where(m, yb, 0)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, y_safe)
            loss = jnp.where(m, ce, 0.0).sum() / jnp.maximum(m.sum(), 1.0)
            return loss, nbs

        (loss, nbs), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
        updates, new_opt_s = tx.update(grads, opt_s, p)
        return optax.apply_updates(p, updates), nbs, new_opt_s, loss

    @jax.jit
    def infer_batch(p, bs, h, f, pr):
        logits, _ = fwd(p, bs, h, f, pr, False)
        return jax.nn.softmax(logits, axis=-1)

    rng_np = np.random.default_rng(seed + 100)
    rng_jax = jax.random.PRNGKey(seed + 1000)
    best_k5 = -1.0
    best_p, best_bs = jax.device_get(params), jax.device_get(bstats)
    va_ok = (va_y5 >= 0) & va_present

    for ep in range(1, n_epochs + 1):
        perm = rng_np.permutation(n_tr)
        for i in range(0, n_tr - batch_size + 1, batch_size):
            b = perm[i : i + batch_size]
            rng_jax, sk = jax.random.split(rng_jax)
            params, bstats, opt_state, _ = train_step(
                params, bstats, opt_state, tr_high_res[b], tr_feats[b], tr_present[b], tr_y5[b], sk
            )
        if ep % eval_every == 0 or ep == n_epochs:
            vp = np.zeros((len(va_feats), seq_len, cfg.n_out), dtype=np.float32)
            for i in range(0, len(va_feats), batch_size):
                j = min(i + batch_size, len(va_feats))
                vp[i:j] = np.asarray(
                    infer_batch(params, bstats, va_high_res[i:j], va_feats[i:j], va_present[i:j])
                )
            vk5 = float(
                cohen_kappa_score(
                    va_y5[va_ok], vp[va_ok].argmax(-1), labels=list(range(cfg.n_out))
                )
            )
            if vk5 > best_k5:
                best_k5 = vk5
                best_p = jax.device_get(params)
                best_bs = jax.device_get(bstats)

    return best_p, best_bs, best_k5
