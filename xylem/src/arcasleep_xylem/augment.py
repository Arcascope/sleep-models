"""Multi-device & anti-late-deep augmentations for Stage-2 TCN training.

1. ``apply_sparse_hr_augmentation``: simulates Apple Watch sparse background PPG (5-10 min
   sampling) and occasional full HR dropout so one ``cirqa_hr`` TCN generalizes cleanly across
   Apple Watch, Garmin, Galaxy, WHOOP, and missing-HR nights.
2. ``splice_wake_block``: splices a real wake block into a training recording AND recomputes
   the 4 causal sleep-history inputs from the spliced sleep/wake calls so post-wake epochs
   never see stale donor history.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arcasleep_xylem.history import HISTORY_COLUMNS, compute_causal_history


@dataclass(frozen=True)
class AugmentConfig:
    sparse_hr_prob: float = 0.25  # probability a window gets Apple-Watch-like sparse HR
    sparse_hr_stride_min: int = 10  # 5 min (10 x 30s epochs)
    sparse_hr_stride_max: int = 20  # 10 min (20 x 30s epochs)
    full_hr_drop_prob: float = 0.10  # probability a window loses HR completely
    spliced_wake_prob: float = 0.20  # probability a window gets a wake block spliced in
    splice_min_epochs: int = 60  # 30 min minimum wake block
    splice_max_epochs: int = 200  # 100 min maximum wake block
    gaussian_noise_std: float = 0.15
    col_dropout_prob: float = 0.08


_HR_MISSING_NAMES = {"hr_missing"}
_HR_ZERO_PREFIXES = ("hr_n", "hr_valid")


def _is_hr_col(name: str) -> bool:
    return name == "hr" or name.startswith("hr_") or "_hr_" in name or name.endswith("_hr")


def _is_hr_missing_col(name: str) -> bool:
    return name in _HR_MISSING_NAMES or name.endswith("_hr_missing")


def _is_hr_zero_col(name: str) -> bool:
    return name == "hr_n" or name == "hr_valid" or name.startswith(_HR_ZERO_PREFIXES)


def identify_hr_indices(feature_names: list[str]) -> list[int]:
    """Return column indices whose names represent heart-rate value features (excluding missing/count indicators)."""
    return [
        i
        for i, name in enumerate(feature_names)
        if _is_hr_col(name) and not _is_hr_missing_col(name) and not _is_hr_zero_col(name)
    ]


def identify_hr_indicator_indices(feature_names: list[str]) -> tuple[list[int], list[int]]:
    """Return ``(missing_indices, zero_indices)`` for HR availability/count indicators."""
    missing = [i for i, name in enumerate(feature_names) if _is_hr_missing_col(name)]
    zeros = [i for i, name in enumerate(feature_names) if _is_hr_zero_col(name)]
    return missing, zeros


def apply_sparse_hr_augmentation(
    x: np.ndarray,
    hr_indices: list[int],
    rng: np.random.Generator,
    cfg: AugmentConfig,
    *,
    missing_indices: list[int] | None = None,
    zero_indices: list[int] | None = None,
    scaled_missing_vals: np.ndarray | None = None,
    scaled_zero_vals: np.ndarray | None = None,
) -> np.ndarray:
    """Apply sparse-HR cadence or full HR dropout to a standardized window ``(T, F)``.

    When ``missing_indices`` / ``zero_indices`` and their scaled dropout values are provided,
    full HR dropout sets ``hr_missing`` to its scaled ``1.0`` value and ``hr_n`` / ``hr_valid*``
    to their scaled ``0.0`` values, matching real missing-HR nights.
    """
    if not hr_indices:
        return x
    out = x.copy()
    u = float(rng.random())
    if u < cfg.full_hr_drop_prob:
        out[:, hr_indices] = 0.0
        if missing_indices and scaled_missing_vals is not None:
            out[:, missing_indices] = scaled_missing_vals
        if zero_indices and scaled_zero_vals is not None:
            out[:, zero_indices] = scaled_zero_vals
        return out
    if u < cfg.full_hr_drop_prob + cfg.sparse_hr_prob:
        stride = int(rng.integers(cfg.sparse_hr_stride_min, cfg.sparse_hr_stride_max + 1))
        offset = int(rng.integers(0, stride))
        keep = np.zeros(len(out), dtype=bool)
        keep[offset::stride] = True
        # Vectorized sample-and-hold between sparse PPG readings (Apple Watch background HR).
        idx = np.arange(len(out))
        last_idx = np.maximum.accumulate(np.where(keep, idx, -1))
        valid = last_idx >= 0
        cols = np.asarray(hr_indices, dtype=np.intp)
        sampled = np.zeros((len(out), len(cols)), dtype=out.dtype)
        sampled[valid] = out[last_idx[valid]][:, cols]
        out[:, cols] = sampled
        if missing_indices and scaled_missing_vals is not None:
            out[np.ix_(~keep, missing_indices)] = scaled_missing_vals
        if zero_indices and scaled_zero_vals is not None:
            out[np.ix_(~keep, zero_indices)] = scaled_zero_vals
    return out


def splice_wake_block(
    base_features: np.ndarray,
    sleep_calls: np.ndarray,
    p_sleep: np.ndarray,
    y4: np.ndarray,
    wake_donor_features: np.ndarray,
    rng: np.random.Generator,
    cfg: AugmentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Splice a contiguous wake block into a recording and recompute causal sleep history.

    Returns ``(new_base_features, new_sleep_calls, new_p_sleep, new_y4, new_history)`` of
    the same length ``T`` as the input recording (tail truncated after splice).
    """
    t_len = len(base_features)
    donor_len = len(wake_donor_features)
    if t_len < 120 or donor_len < cfg.splice_min_epochs:
        return base_features, sleep_calls, p_sleep, y4, compute_causal_history(sleep_calls)

    sleep_idx = np.flatnonzero(sleep_calls > 0)
    if len(sleep_idx) < 60:
        return base_features, sleep_calls, p_sleep, y4, compute_causal_history(sleep_calls)

    # Splice after at least 30 min of sleep so post-wake epochs test late-night deep suppression.
    min_pos = int(sleep_idx[min(60, len(sleep_idx) - 1)])
    max_pos = max(min_pos + 1, t_len - cfg.splice_min_epochs - 20)
    if min_pos >= max_pos:
        return base_features, sleep_calls, p_sleep, y4, compute_causal_history(sleep_calls)

    pos = int(rng.integers(min_pos, max_pos))
    max_block = min(cfg.splice_max_epochs, donor_len, t_len - pos - 20)
    if max_block < cfg.splice_min_epochs:
        return base_features, sleep_calls, p_sleep, y4, compute_causal_history(sleep_calls)

    block_len = int(rng.integers(cfg.splice_min_epochs, max_block + 1))
    d_start = int(rng.integers(0, donor_len - block_len + 1))
    donor_slice = wake_donor_features[d_start : d_start + block_len]

    rem = t_len - pos - block_len
    new_base = np.concatenate([base_features[:pos], donor_slice, base_features[pos : pos + rem]], axis=0)
    new_calls = np.concatenate(
        [sleep_calls[:pos], np.zeros(block_len, dtype=sleep_calls.dtype), sleep_calls[pos : pos + rem]],
        axis=0,
    )
    new_ps = np.concatenate(
        [p_sleep[:pos], np.full(block_len, 0.05, dtype=p_sleep.dtype), p_sleep[pos : pos + rem]],
        axis=0,
    )
    new_y4 = np.concatenate(
        [y4[:pos], np.zeros(block_len, dtype=y4.dtype), y4[pos : pos + rem]],
        axis=0,
    )
    new_hist = compute_causal_history(new_calls)
    return new_base, new_calls, new_ps, new_y4, new_hist


def apply_feature_noise_and_dropout(
    x: np.ndarray,
    rng: np.random.Generator,
    cfg: AugmentConfig,
) -> np.ndarray:
    """Gaussian jitter + feature-column dropout on standardized window ``(T, F)``."""
    out = x.copy()
    if cfg.gaussian_noise_std > 0:
        out = out + rng.normal(0.0, cfg.gaussian_noise_std, size=out.shape).astype(out.dtype)
    if cfg.col_dropout_prob > 0:
        drop = rng.random(out.shape[1]) < cfg.col_dropout_prob
        out[:, drop] = 0.0
    return out


__all__ = [
    "AugmentConfig",
    "HISTORY_COLUMNS",
    "apply_feature_noise_and_dropout",
    "apply_sparse_hr_augmentation",
    "identify_hr_indicator_indices",
    "identify_hr_indices",
    "splice_wake_block",
]
