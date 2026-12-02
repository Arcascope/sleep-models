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


class BoostMember(nn.Module):
    cfg: MemberConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray, chain: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        """``(B, T, 5)`` logits of ``x`` ``(B, T, F + 1, C)``; ``chain`` ``(B, T, 4)`` is the chain's stage logits."""
        cfg = self.cfg
        present = present_from_gap_row(x)
        mask = present.astype(x.dtype)[..., None]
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
