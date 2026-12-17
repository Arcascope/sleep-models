"""Stage 2: O(T) 3-class Dilated Residual TCN (Light / Deep / REM).

  - Input projection: Dense(d_model) + LayerNorm
  - 8 dilated depthwise-separable residual 1D conv blocks (kernel=7, dilations 1..128;
    receptive field = 1 + 6 * 255 = 1,531 epochs ≈ 12.8 h)
  - Absent epochs are zeroed before every block
  - Readout: LayerNorm -> Dense(d_model // 2) -> GELU -> Dropout -> Dense(3)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict, unflatten_dict


@dataclass(frozen=True)
class TCNConfig:
    d_model: int = 64
    tcn_kernel: int = 7
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    expand: float = 1.5
    dropout: float = 0.2
    n_out: int = 3  # Light, Deep, REM

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dilations"] = list(self.dilations)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TCNConfig:
        d = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "dilations" in d:
            d["dilations"] = tuple(int(x) for x in d["dilations"])
        return cls(**d)


@dataclass
class FeatureScaler:
    """Robust per-column median / IQR standardization (clipped to ±clip)."""

    median: np.ndarray
    scale: np.ndarray
    clip: float = 5.0

    @classmethod
    def fit(cls, x: np.ndarray, clip: float = 5.0) -> FeatureScaler:
        arr = np.asarray(x, dtype=np.float64)
        med = np.nanmedian(arr, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        iqr = q75 - q25
        std = np.nanstd(arr, axis=0)
        scale = np.where(np.isfinite(iqr) & (iqr > 1e-6), iqr, np.where(np.isfinite(std) & (std > 1e-6), std, 1.0))
        med = np.where(np.isfinite(med), med, 0.0)
        return cls(median=med.astype(np.float32), scale=scale.astype(np.float32), clip=clip)

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        z = (arr - self.median) / self.scale
        z = np.where(np.isfinite(z), z, 0.0)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "median": [float(v) for v in self.median],
            "scale": [float(v) for v in self.scale],
            "clip": float(self.clip),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureScaler:
        return cls(
            median=np.asarray(data["median"], dtype=np.float32),
            scale=np.asarray(data["scale"], dtype=np.float32),
            clip=float(data.get("clip", 5.0)),
        )


class TCNBlock(nn.Module):
    cfg: TCNConfig
    dilation: int

    @nn.compact
    def __call__(self, x, train: bool = False):
        d = self.cfg.d_model
        h = nn.Conv(
            d,
            (self.cfg.tcn_kernel,),
            padding="SAME",
            kernel_dilation=(self.dilation,),
            feature_group_count=d,
            name="dw",
        )(x)
        h = nn.LayerNorm(name="norm")(h)
        h = nn.gelu(nn.Dense(int(round(self.cfg.expand * d)), name="pw1")(h))
        h = nn.Dense(d, name="pw2")(h)
        return x + nn.Dropout(self.cfg.dropout)(h, deterministic=not train)


class XylemTCN(nn.Module):
    cfg: TCNConfig

    @nn.compact
    def __call__(self, x, present, train: bool = False):
        c = self.cfg
        x = jnp.where(present[..., None], x, 0.0)
        h = nn.LayerNorm(name="in_norm")(nn.Dense(c.d_model, name="in_proj")(x))
        pm = present[..., None].astype(h.dtype)
        for i, dl in enumerate(c.dilations):
            h = TCNBlock(c, dl, name=f"block{i}")(h * pm, train)
        h = h * pm
        h = nn.LayerNorm(name="out_norm")(h)
        z = nn.gelu(nn.Dense(c.d_model // 2, name="head_hidden")(h))
        z = nn.Dropout(c.dropout)(z, deterministic=not train)
        return nn.Dense(c.n_out, name="head_logits")(z)


def parameter_count(params: Any) -> int:
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(params)))


def init_tcn(cfg: TCNConfig, n_features: int, seed: int = 0) -> dict[str, Any]:
    model = XylemTCN(cfg)
    key = jax.random.PRNGKey(seed)
    dummy_x = jnp.zeros((1, 16, n_features), dtype=jnp.float32)
    dummy_p = jnp.ones((1, 16), dtype=bool)
    return model.init(key, dummy_x, dummy_p, train=False)["params"]


_JIT_PREDICT_CACHE: dict[TCNConfig, Any] = {}


def _get_jit_predict(cfg: TCNConfig):
    fn = _JIT_PREDICT_CACHE.get(cfg)
    if fn is None:
        model = XylemTCN(cfg)

        @jax.jit
        def _apply(params, x_arr, p_arr):
            logits = model.apply({"params": params}, x_arr, p_arr, train=False)
            return jax.nn.softmax(logits[0], axis=-1)

        _JIT_PREDICT_CACHE[cfg] = _apply
        fn = _apply
    return fn


def predict_tcn_probs(
    cfg: TCNConfig,
    params_list: list[dict[str, Any]],
    x: np.ndarray,
    present: np.ndarray | None = None,
) -> np.ndarray:
    """Average 3-class probabilities across seed ensembles for one recording ``(T, F)``."""
    t_len, n_feat = x.shape
    if t_len == 0:
        return np.empty((0, cfg.n_out), dtype=np.float64)
    # Pad to power-of-2 bucket (min 256) so JIT compiles at most a handful of shapes.
    bucket = 256
    while bucket < t_len:
        bucket *= 2
    x_pad = np.zeros((1, bucket, n_feat), dtype=np.float32)
    x_pad[0, :t_len] = x
    p_pad = np.zeros((1, bucket), dtype=bool)
    if present is None:
        p_pad[0, :t_len] = True
    else:
        p_pad[0, :t_len] = np.asarray(present, dtype=bool)

    fn = _get_jit_predict(cfg)
    x_arr = jnp.asarray(x_pad)
    p_arr = jnp.asarray(p_pad)

    probs = [np.asarray(fn(params, x_arr, p_arr), dtype=np.float64)[:t_len] for params in params_list]
    return np.mean(probs, axis=0)


def fit_share_offsets_3class(
    logp: np.ndarray,
    y3: np.ndarray,
    iters: int = 2000,
    step: float = 0.1,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Fit additive 3-class log-prob offsets matching predicted stage shares to ``y3``."""
    y = np.asarray(y3, dtype=np.int64)
    if len(y) == 0:
        return np.zeros(3, dtype=np.float64)
    w = np.ones(len(y), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return np.zeros(3, dtype=np.float64)
    target = np.bincount(y, weights=w, minlength=3) / w_sum
    off = np.zeros(3, dtype=np.float64)
    for _ in range(iters):
        share = np.bincount((logp + off).argmax(axis=1), weights=w, minlength=3) / w_sum
        off += step * (np.log(target + 1e-6) - np.log(share + 1e-6))
        off -= off[0]
    return off


def train_tcn_seed(
    cfg: TCNConfig,
    x_windows: np.ndarray,
    y3_windows: np.ndarray,
    sleep_mask_windows: np.ndarray,
    present_windows: np.ndarray,
    *,
    window_weights: np.ndarray | None = None,
    seed: int = 0,
    steps: int = 200,
    batch_size: int = 16,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    """Train one 3-class TCN seed on PSG sleep epochs (masked cross-entropy)."""
    n_win, _, n_feat = x_windows.shape
    params = init_tcn(cfg, n_feat, seed=seed)
    model = XylemTCN(cfg)
    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(1, steps))
    tx = optax.adamw(learning_rate=schedule, weight_decay=weight_decay)
    opt_state = tx.init(params)

    @jax.jit
    def step_fn(p, opt_s, bx, by, bmask, bpres, rng_key):
        def loss_fn(cur_p):
            logits = model.apply({"params": cur_p}, bx, bpres, train=True, rngs={"dropout": rng_key})
            loss_all = optax.softmax_cross_entropy_with_integer_labels(logits, jnp.clip(by, 0, cfg.n_out - 1))
            denom = jnp.maximum(jnp.sum(bmask), 1.0)
            return jnp.sum(loss_all * bmask) / denom

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, new_opt_s = tx.update(grads, opt_s, p)
        return optax.apply_updates(p, updates), new_opt_s, loss

    probs = None
    if window_weights is not None:
        w = np.maximum(np.asarray(window_weights, dtype=np.float64), 0.0)
        if float(w.sum()) > 0.0:
            probs = w / float(w.sum())

    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed + 1000)
    bs = min(batch_size, n_win)
    all_idx = (
        rng.choice(n_win, size=(steps, bs), replace=True, p=probs)
        if probs is not None
        else rng.integers(0, n_win, size=(steps, bs))
    )
    if x_windows.nbytes <= 2_400_000_000:
        gx = jnp.asarray(x_windows, dtype=jnp.float32)
        gy = jnp.asarray(y3_windows, dtype=jnp.int32)
        gm = jnp.asarray(sleep_mask_windows, dtype=jnp.float32)
        gp = jnp.asarray(present_windows, dtype=bool)
        for s_i in range(steps):
            b_idx = jnp.asarray(all_idx[s_i], dtype=jnp.int32)
            key, sub = jax.random.split(key)
            params, opt_state, _ = step_fn(params, opt_state, gx[b_idx], gy[b_idx], gm[b_idx], gp[b_idx], sub)
    else:
        for s_i in range(steps):
            idx = all_idx[s_i]
            key, sub = jax.random.split(key)
            params, opt_state, _ = step_fn(
                params,
                opt_state,
                jnp.asarray(x_windows[idx], dtype=jnp.float32),
                jnp.asarray(y3_windows[idx], dtype=jnp.int32),
                jnp.asarray(sleep_mask_windows[idx], dtype=jnp.float32),
                jnp.asarray(present_windows[idx], dtype=bool),
                sub,
            )
    return params


def save_tcn_safetensors(params_list: list[dict[str, Any]], path: Path) -> None:
    """Save 1..K TCN seed ensembles to a single safetensors file using ``member{k}/...`` keys."""
    from safetensors.numpy import save_file

    tensors: dict[str, np.ndarray] = {}
    for k, params in enumerate(params_list):
        flat = flatten_dict(params, sep="/")
        for key, val in flat.items():
            tensors[f"member{k}/{key}"] = np.asarray(val, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def load_tcn_safetensors(path: Path) -> list[dict[str, Any]]:
    """Load TCN seed ensembles saved by :func:`save_tcn_safetensors`."""
    from safetensors.numpy import load_file

    raw = load_file(str(path))
    grouped: dict[int, dict[str, np.ndarray]] = {}
    for full_key, arr in raw.items():
        prefix, rest = full_key.split("/", 1)
        idx = int(prefix.removeprefix("member"))
        grouped.setdefault(idx, {})[rest] = jnp.asarray(arr)
    return [unflatten_dict(grouped[k], sep="/") for k in sorted(grouped)]
