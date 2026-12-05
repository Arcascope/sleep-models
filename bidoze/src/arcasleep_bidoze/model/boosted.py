"""Boosted BiDoze: chains of small BiDoze networks fitted by gradient boosting.

A chain's stage logits are ``nu`` times the sum of its members' stage logits. A recording is scored in overlapping
windows; each chain's window logits are blended over the windows covering an epoch, then turned into probabilities
by a softmax, and the probabilities are the mean over the chains.

A release bundle's ``config.json`` has ``model_type: "bidoze"`` and a ``boosted`` entry (``chains``, ``members``,
``nu``, ``input_shape`` and the member architecture in ``member``); ``model.safetensors`` holds member ``m`` of chain
``c`` under ``chain<c>/member<m>/``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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

#: Key of the boosted entry in a release bundle's ``config.json``.
BOOSTED_KEY = "boosted"


@dataclass(frozen=True)
class BoostedMemberConfig:
    d_model: int = 32
    layers: int = 2
    heads: int = 4
    d_ff: int = 64
    conv_kernels: tuple[int, ...] = (3, 7, 31, 63)
    conv_width: int = 0
    input_proj: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoostedMemberConfig:
        data = dict(data)
        if "conv_kernels" in data:
            data["conv_kernels"] = tuple(int(k) for k in data["conv_kernels"])
        return cls(**data)


class BoostedMember(nn.Module):
    """``(B, T, 5)`` logits of ``(B, T, F + 1, C)`` input: 4 stage logits, the gap logit fixed by the gap row."""

    cfg: BoostedMemberConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        cfg = self.cfg
        present = present_from_gap_row(x)
        mask = present.astype(x.dtype)[..., None]
        h = _flatten_timestep_features(x) * mask
        if cfg.input_proj:
            h = nn.Dense(cfg.input_proj, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="input_proj")(h) * mask
        conv_width = cfg.conv_width or cfg.d_model
        h_local = ConvBankModule(conv_width, cfg.conv_kernels, 0.0, name="conv_bank")(h, train=False)
        if conv_width != cfg.d_model:
            h_local = nn.Dense(cfg.d_model, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="conv_up")(h_local)
        h_global = BidirectionalCausalTransformerModule(
            cfg.d_model, cfg.heads, cfg.layers, cfg.d_ff, 0.0, 0.0, use_bicausal=True, name="bi_causal_transformer",
        )(h_local, train=False, present=present)
        h = GatedFusionModule(cfg.d_model, name="gated_fusion")(h_local, h_global)
        h = _gelu(nn.Dense(cfg.d_model // 2, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="head_hidden")(h))
        logits = nn.Dense(4, kernel_init=GLOROT_UNIFORM, bias_init=ZEROS, name="head_logits")(h)
        return with_fixed_gap(logits, present)


@dataclass(frozen=True)
class BoostedConfig:
    chains: int
    members: int
    nu: float
    input_shape: tuple[int, ...]
    member: BoostedMemberConfig = field(default_factory=BoostedMemberConfig)
    num_classes: int = 4
    frames_per_epoch: int = 1
    score_gap: bool = True

    @property
    def output_classes(self) -> int:
        return self.num_classes + 1

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoostedConfig:
        return cls(
            chains=int(data["chains"]),
            members=int(data["members"]),
            nu=float(data["nu"]),
            input_shape=tuple(int(n) for n in data["input_shape"]),
            member=BoostedMemberConfig.from_dict(data.get("member", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(chains=self.chains, members=self.members, nu=self.nu, input_shape=list(self.input_shape),
                    member={**asdict(self.member), "conv_kernels": list(self.member.conv_kernels)})


def _prefix(chain: int, member: int) -> str:
    return f"chain{chain}/member{member}/"


class BoostedModel:
    """All chains and members of a boosted BiDoze, run as one batched call.

    Parameters are stacked with leading axes ``(chain, member)``. :meth:`infer` returns the log of the chains' mean
    5-way softmax, as ``StackedModel`` does; :meth:`window_logits` and :meth:`blended_probabilities` score
    overlapping windows the boosted way, blending each chain's logits before its softmax.
    """

    def __init__(self, config: BoostedConfig, params: Any):
        self.config = config
        self.input_shape = tuple(config.input_shape)
        self.params = params
        self.module = BoostedMember(config.member)
        module, nu = self.module, config.nu

        def chain_logits(stacked, x):
            member = lambda p: module.apply({"params": p}, x)  # noqa: E731
            out = jax.vmap(jax.vmap(member))(stacked)  # (chains, members, B, T, 5)
            stages = nu * out[..., :4].sum(axis=1)
            gap = out[:, 0, ..., 4:]
            return jnp.moveaxis(jnp.concatenate([stages, gap], axis=-1), 0, 2)  # (B, T, chains, 5)

        self._chain_logits = jax.jit(chain_logits)

    @classmethod
    def from_members(cls, config: BoostedConfig, members: Sequence[Sequence[Any]]) -> BoostedModel:
        """From ``members[chain][member]`` parameter trees."""
        chains = [jax.tree_util.tree_map(lambda *m: np.stack([np.asarray(a, np.float32) for a in m]), *chain)
                  for chain in members]
        return cls(config, jax.tree_util.tree_map(lambda *c: jnp.asarray(np.stack(c)), *chains))

    @classmethod
    def from_release(cls, config: Mapping[str, Any], weights: Path) -> BoostedModel:
        from safetensors.numpy import load_file

        cfg = BoostedConfig.from_dict(config[BOOSTED_KEY])
        flat = load_file(str(weights))
        trees = [[{} for _ in range(cfg.members)] for _ in range(cfg.chains)]
        for c in range(cfg.chains):
            for m in range(cfg.members):
                prefix = _prefix(c, m)
                for name, value in flat.items():
                    if name.startswith(prefix):
                        node = trees[c][m]
                        *path, leaf = name[len(prefix):].split("/")
                        for part in path:
                            node = node.setdefault(part, {})
                        node[leaf] = value
        model = cls.from_members(cfg, trees)
        expected = jax.eval_shape(lambda: model.module.init(
            jax.random.PRNGKey(0), jnp.zeros((1, 8, *cfg.input_shape[1:]))))["params"]
        shapes = jax.tree_util.tree_map(lambda a: a.shape[2:], model.params)
        if jax.tree_util.tree_map(lambda a: a.shape, expected) != shapes:
            raise ValueError(f"{weights} does not match the boosted member architecture in config.json")
        return model

    def save_weights_safetensors(self, path: Path) -> None:
        from safetensors.numpy import save_file

        tensors = {}
        leaves = jax.tree_util.tree_flatten_with_path(self.params)[0]
        for key_path, array in leaves:
            name = "/".join(str(k.key) for k in key_path)
            array = np.asarray(array)
            for c in range(self.config.chains):
                for m in range(self.config.members):
                    tensors[_prefix(c, m) + name] = np.ascontiguousarray(array[c, m])
        save_file(tensors, str(path), metadata={"input_shape": json_list(self.input_shape)})

    def parameter_count(self) -> int:
        return sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(self.params))

    def returns_logits(self) -> bool:
        return True

    def window_logits(self, input_x: np.ndarray) -> np.ndarray:
        """``(B, T, chains * 5)``: each chain's logits on each window, chains side by side."""
        out = np.asarray(self._chain_logits(self.params, jnp.asarray(input_x, jnp.float32)), dtype=np.float32)
        return out.reshape(*out.shape[:2], -1)

    def blended_probabilities(self, blended: np.ndarray) -> np.ndarray:
        """``(n, 5)`` probabilities from :meth:`window_logits` blended over windows: mean of the chains' softmax."""
        lg = np.asarray(blended, dtype=np.float64).reshape(blended.shape[0], self.config.chains, -1)
        e = np.exp(lg - lg.max(-1, keepdims=True))
        return (e / e.sum(-1, keepdims=True)).mean(axis=1)

    def infer(self, input_x: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
        """``(B, T, 5)``: log of the chains' mean softmax on each window."""
        b, t = np.shape(input_x)[:2]
        p = self.blended_probabilities(self.window_logits(input_x).reshape(b * t, -1))
        return np.log(np.maximum(p, np.finfo(np.float32).tiny)).reshape(b, t, -1).astype(np.float32)


def json_list(values: Sequence[int]) -> str:
    import json

    return json.dumps([int(v) for v in values])
