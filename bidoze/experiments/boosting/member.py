"""The boosted chain's member network: a small BiDoze with three options for boosting.

With every option at its default the network is the plain BiDoze (``BiDozeNetModule`` with ``gap_from_row``):
conv bank, bicausal transformer, gated fusion, MLP head, the gap output fixed from the input's gap row.

- ``input_proj`` > 0: a learned per-epoch projection of the 122 input features to that many before the conv bank.
- ``conv_width``: total width of the conv bank's branches (default ``d_model``); a bank narrower than ``d_model``
  is mapped up to ``d_model`` by a per-epoch dense layer.
- ``chain_input``: the chain's current log-probabilities of the 4 stages are appended to each epoch's input
  features. They are an input only: no gradient flows into the chain.
- ``conv_only``: no transformer and no fusion; the conv bank feeds the head (a local learner).
- ``feature_rows``: the member reads only these rows of the input's feature axis (a random subspace); the gap row
  is still read for the absent-epoch mask.
- ``kind="unet"``: a temporal U-Net (``arcasleep_unet``'s layout: conv blocks over time x frequency, halving both
  per encoder block, transposed-conv decoder with skips) on the pooled per-epoch spectrogram rather than frames.
  ``2**unet_blocks`` must divide the window. LayerNorm replaces BatchNorm (batches are 2 windows).
- ``context`` > 0: the member sees at most this many epochs at once: a window is cut into consecutive blocks of
  ``context`` epochs (when it divides the window) and each block is processed alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from arcasleep_bidoze.model.definition import (
    GLOROT_UNIFORM,
    ZEROS,
    BidirectionalCausalTransformerModule,
    ConvBankModule,
    GatedFusionModule,
    _flatten_timestep_features,
    _gelu,
    present_from_gap_row,
    with_fixed_gap,
)


@dataclass(frozen=True)
class MemberConfig:
    d_model: int
    layers: int
    heads: int
    d_ff: int
    conv_kernels: tuple[int, ...] = (3, 7, 31, 63)
    conv_width: int = 0
    input_proj: int = 0
    chain_input: bool = False
    dropout: float = 0.2
    conv_only: bool = False
    feature_rows: tuple[int, ...] = ()
    kind: str = "bidoze"
    unet_c: int = 8
    unet_blocks: int = 6
    unet_kernel_t: int = 16
    unet_kernel_f: int = 3
    unet_head: int = 32
    context: int = 0


class BoostMember(nn.Module):
    cfg: MemberConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray, chain: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        """``(B, T, 5)`` logits of ``x`` ``(B, T, F + 1, C)``; ``chain`` ``(B, T, 4)`` is the chain's stage logits."""
        c, (b, t) = self.cfg.context, x.shape[:2]
        if c and t > c and t % c == 0:
            out = self._body(x.reshape(b * (t // c), c, *x.shape[2:]), chain.reshape(b * (t // c), c, -1), train)
            return out.reshape(b, t, -1)
        return self._body(x, chain, train)

    def _body(self, x: jnp.ndarray, chain: jnp.ndarray, train: bool) -> jnp.ndarray:
        cfg = self.cfg
        present = present_from_gap_row(x)
        mask = present.astype(x.dtype)[..., None]
        if cfg.kind == "unet":
            return with_fixed_gap(self._unet(x[:, :, :-1, :] * mask[..., None], train), present)
        xs = x[:, :, list(cfg.feature_rows), :] if cfg.feature_rows else x
        h = _flatten_timestep_features(xs) * mask
        if cfg.input_proj:
            h = nn.Dense(cfg.input_proj, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="input_proj")(h) * mask
        if cfg.chain_input:
            c = jax.lax.stop_gradient(jax.nn.log_softmax(chain, axis=-1))
            h = jnp.concatenate([h, c * mask], axis=-1)
        conv_width = cfg.conv_width or cfg.d_model
        h_local = ConvBankModule(conv_width, cfg.conv_kernels, cfg.dropout, name="conv_bank")(h, train=train)
        if conv_width != cfg.d_model:
            h_local = nn.Dense(cfg.d_model, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="conv_up")(h_local)
        if cfg.conv_only:
            h = h_local
        else:
            h_global = BidirectionalCausalTransformerModule(
                cfg.d_model, cfg.heads, cfg.layers, cfg.d_ff, cfg.dropout, 0.0, use_bicausal=True,
                name="bi_causal_transformer",
            )(h_local, train=train, present=present)
            h = GatedFusionModule(cfg.d_model, name="gated_fusion")(h_local, h_global)
        h = _gelu(nn.Dense(cfg.d_model // 2, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="head_hidden")(h))
        h = nn.Dropout(rate=cfg.dropout, name="head_drop")(h, deterministic=not train)
        logits = nn.Dense(4, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="head_logits")(h)
        return with_fixed_gap(logits, present)


    def _unet(self, x: jnp.ndarray, train: bool) -> jnp.ndarray:
        """``(B, T, 4)`` stage logits of ``x`` ``(B, T, F, C)`` (no gap row)."""
        cfg = self.cfg
        _, t_len, f_len, _ = x.shape
        f_pad = 1 << max(f_len - 1, 0).bit_length()
        h = jnp.pad(x, ((0, 0), (0, 0), (0, f_pad - f_len), (0, 0)))
        strides, f_dim = [], f_pad
        for _ in range(cfg.unet_blocks):
            strides.append(2 if f_dim > 1 else 1)
            f_dim = -(-f_dim // strides[-1])
        filters = lambda m: int(round(2.0 ** (m / 3.0) * cfg.unet_c))  # noqa: E731
        kernel = (cfg.unet_kernel_t, cfg.unet_kernel_f)

        def block(h, features, name):
            h = _gelu(nn.Conv(features, kernel, padding="SAME", name=f"{name}_conv")(h))
            return nn.LayerNorm(name=f"{name}_ln")(h)

        skips = []
        for m in range(1, cfg.unet_blocks + 1):
            h = block(h, filters(m - 1), f"enc{m}")
            skips.append(h)
            fs = strides[m - 1]
            h = nn.Conv(filters(m), (2, fs), strides=(2, fs), padding="SAME", name=f"enc{m}_down")(h)
        h = block(h, filters(cfg.unet_blocks), "bottleneck")
        for m in range(cfg.unet_blocks, 0, -1):
            fs = strides[m - 1]
            h = nn.ConvTranspose(filters(m - 1), (2, fs), strides=(2, fs), padding="SAME", name=f"dec{m}_up")(h)
            h = block(jnp.concatenate([h, skips[m - 1]], axis=-1), filters(m - 1), f"dec{m}")
        h = h[:, :, :f_len, :].reshape(h.shape[0], t_len, -1)
        h = _gelu(nn.Dense(cfg.unet_head, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="head_hidden")(h))
        h = nn.Dropout(rate=cfg.dropout, name="head_drop")(h, deterministic=not train)
        return nn.Dense(4, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="head_logits")(h)


def parameter_breakdown(params) -> dict[str, int]:
    """Parameters per top-level block, and the total."""
    out = {name: sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(sub)) for name, sub in params.items()}
    out["total"] = sum(out.values())
    return out


if __name__ == "__main__":
    shapes = [
        ("tiny (current)", MemberConfig(16, 1, 2, 32)),
        ("small (current)", MemberConfig(32, 2, 4, 64)),
        ("tiny, chain input", MemberConfig(16, 1, 2, 32, chain_input=True)),
        ("small, chain input", MemberConfig(32, 2, 4, 64, chain_input=True)),
        ("re-proportioned ~54k", MemberConfig(40, 2, 4, 80, conv_width=16, input_proj=16)),
        ("re-proportioned ~117k", MemberConfig(64, 2, 4, 128, conv_width=24, input_proj=24)),
    ]
    x = jnp.zeros((1, 32, 61, 2))
    for label, cfg in shapes:
        p = BoostMember(cfg).init({"params": jax.random.PRNGKey(0)}, x, jnp.zeros((1, 32, 4)))["params"]
        print(label, parameter_breakdown(p))
