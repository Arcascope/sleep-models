"""Stage 1: Sleep/Wake gate (M_sw LightGBM ensemble + 24h hysteresis & bout filter).

Two operating modes:
  1. ``hysteresis`` (default for 24h / multi-device scoring): requires ``p_sleep >= tau_enter``
     for at least ``min_bout_epochs`` consecutive epochs (with optional short gap bridging)
     to open a sleep bout, and keeps the bout open while ``p_sleep >= tau_stay``. This
     suppresses isolated daytime false naps without biasing nocturnal wake/sleep prevalence.
  2. ``offset`` (nocturnal PSG reference): ``logit(p_sleep) + o_sw > 0``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

CONSTRAINED_LGB = {
    "max_bin": 15,
    "max_depth": 6,
    "num_leaves": 64,
    "learning_rate": 0.1,
    "feature_fraction": 0.8,
    "max_rounds": 130,
    "early_stopping_rounds": 20,
}


@dataclass(frozen=True)
class GateConfig:
    """Parameters governing Stage-1 sleep/wake isolation."""

    mode: str = "hysteresis"  # "hysteresis", "two_regime", or "offset"
    tau_enter: float = 0.75
    tau_stay: float = 0.50
    min_bout_epochs: int = 30  # 15 min minimum sustained bout to reject desk/TV blips
    max_gap_bridge_epochs: int = 4  # 2 min brief arousal inside an active bout
    # Two-regime nocturnal re-entry parameters (active when prior sleep exists in lookback):
    tau_reenter: float = 0.60
    min_bout_reenter_epochs: int = 10  # 5 min minimum for fragmented nocturnal re-entry
    reenter_lookback_epochs: int = 240  # 2 h causal lookback
    o_sw: float = 0.0  # used when mode == "offset"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass(frozen=True)
class HullConfig:
    """Parameters for building padded convex-hull sleep windows from Stage-1 bouts.

    Stage-1 LightGBM identifies sleep bouts across a 24h+ recording; bouts separated
    by at most ``max_merge_gap_epochs`` (e.g. nocturnal WASO up to 2 h) are merged into
    one contiguous convex-hull window, padded by ``pad_epochs`` on each edge so the
    downstream Hybrid-5s TCN sees sleep onset and final wake-up cleanly.
    """

    max_merge_gap_epochs: int = 240  # 2 h: bridge nocturnal WASO into one hull
    pad_epochs: int = 60  # 30 min context on each edge of the hull
    min_window_epochs: int = 30  # 15 min minimum merged sleep hull

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HullConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def extract_sleep_hull_windows(
    sleep_mask: np.ndarray,
    cfg: HullConfig | None = None,
) -> list[tuple[int, int]]:
    """Return sorted, disjoint padded convex-hull ``(start, end)`` epoch slices around Stage-1 bouts."""
    mask = np.asarray(sleep_mask, dtype=np.int8) > 0
    n = len(mask)
    if n == 0 or not mask.any():
        return []
    hc = cfg or HullConfig()

    # 1. Extract raw contiguous bouts [a, b).
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    # 2. Merge adjacent bouts separated by <= max_merge_gap_epochs into convex hulls.
    merged: list[tuple[int, int]] = []
    for a, b in zip(starts, ends, strict=True):
        a_i, b_i = int(a), int(b)
        if merged and (a_i - merged[-1][1]) <= hc.max_merge_gap_epochs:
            merged[-1] = (merged[-1][0], b_i)
        else:
            merged.append((a_i, b_i))

    # 3. Filter short isolated hulls, then pad and merge any overlapping padded windows.
    padded: list[tuple[int, int]] = []
    for a, b in merged:
        if (b - a) < hc.min_window_epochs:
            continue
        lo = max(0, a - hc.pad_epochs)
        hi = min(n, b + hc.pad_epochs)
        if padded and lo <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], hi))
        else:
            padded.append((lo, hi))
    return padded


def logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return np.log(p_clip) - np.log1p(-p_clip)


def fit_share_offset(p_sleep: np.ndarray, y_sleep: np.ndarray) -> float:
    """Return ``o_sw`` matching called sleep share to ``y_sleep.mean()``."""
    y = np.asarray(y_sleep, dtype=np.float64)
    return float(-np.quantile(logit(p_sleep), 1.0 - float(y.mean())))


def apply_hysteresis_gate(p_sleep: np.ndarray, cfg: GateConfig) -> np.ndarray:
    """Convert per-epoch ``p_sleep`` into a binary sleep mask (0 = wake, 1 = sleep)."""
    p = np.asarray(p_sleep, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.empty(0, dtype=np.int8)

    if cfg.mode == "offset":
        return (logit(p) + cfg.o_sw > 0.0).astype(np.int8)

    if cfg.mode == "two_regime":
        return _apply_two_regime_gate(p, cfg)

    if cfg.mode != "hysteresis":
        raise ValueError(f"Unknown gate mode: {cfg.mode!r}")

    # Step 1: Hysteresis state machine (strict entry, permissive stay).
    in_sleep = False
    raw = np.zeros(n, dtype=np.int8)
    for i in range(n):
        val = p[i]
        if not np.isfinite(val):
            in_sleep = False
            continue
        if not in_sleep:
            if val >= cfg.tau_enter:
                in_sleep = True
                raw[i] = 1
        else:
            if val >= cfg.tau_stay:
                raw[i] = 1
            else:
                in_sleep = False

    # Step 2: Expand backward into adjacent epochs already above tau_stay so sleep onset
    # is not delayed when p_sleep ramps up cleanly from tau_stay to tau_enter.
    for i in range(n - 2, -1, -1):
        if raw[i] == 0 and raw[i + 1] == 1 and np.isfinite(p[i]) and p[i] >= cfg.tau_stay:
            raw[i] = 1

    # Step 3: Bridge very short dips inside a sleep bout before applying min-bout filter,
    # then drop any isolated candidate bout shorter than min_bout_epochs.
    bridged = raw.copy()
    if cfg.max_gap_bridge_epochs > 0:
        i = 0
        while i < n:
            if bridged[i] == 0:
                j = i
                while j < n and bridged[j] == 0:
                    j += 1
                gap_len = j - i
                if i > 0 and j < n and gap_len <= cfg.max_gap_bridge_epochs:
                    bridged[i:j] = 1
                i = j
            else:
                i += 1

    keep = np.zeros(n, dtype=np.int8)
    i = 0
    while i < n:
        if bridged[i] == 1:
            j = i
            while j < n and bridged[j] == 1:
                j += 1
            if (j - i) >= cfg.min_bout_epochs:
                # Preserve exact raw wake epochs inside kept bouts so WASO stays sharp.
                keep[i:j] = raw[i:j]
            i = j
        else:
            i += 1
    return keep


def _apply_two_regime_gate(p: np.ndarray, cfg: GateConfig) -> np.ndarray:
    """Causal two-regime hysteresis: strict entry for fresh bouts, gentler nocturnal re-entry.

    - Fresh bout (no confirmed sleep in the prior ``reenter_lookback_epochs``):
      requires ``p >= tau_enter`` and sustained duration ``>= min_bout_epochs``.
    - Nocturnal re-entry (confirmed sleep exists in the prior ``reenter_lookback_epochs``):
      requires ``p >= tau_reenter`` and sustained duration ``>= min_bout_reenter_epochs``.
    """
    n = len(p)
    # Candidate bouts at the gentler threshold (tau_reenter -> tau_stay) capture both
    # fresh bouts and nocturnal re-entries; we then accept each candidate causally in order.
    in_sleep = False
    raw = np.zeros(n, dtype=np.int8)
    for i in range(n):
        val = p[i]
        if not np.isfinite(val):
            in_sleep = False
            continue
        if not in_sleep:
            if val >= cfg.tau_reenter:
                in_sleep = True
                raw[i] = 1
        else:
            if val >= cfg.tau_stay:
                raw[i] = 1
            else:
                in_sleep = False

    # Ramp backward into adjacent epochs already above tau_stay.
    for i in range(n - 2, -1, -1):
        if raw[i] == 0 and raw[i + 1] == 1 and np.isfinite(p[i]) and p[i] >= cfg.tau_stay:
            raw[i] = 1

    # Bridge very short dips inside a candidate bout.
    bridged = raw.copy()
    if cfg.max_gap_bridge_epochs > 0:
        i = 0
        while i < n:
            if bridged[i] == 0:
                j = i
                while j < n and bridged[j] == 0:
                    j += 1
                if i > 0 and j < n and (j - i) <= cfg.max_gap_bridge_epochs:
                    bridged[i:j] = 1
                i = j
            else:
                i += 1

    # Causal bout acceptance: check if any confirmed sleep occurred in the prior lookback.
    keep = np.zeros(n, dtype=np.int8)
    last_confirmed_sleep = -10**9
    i = 0
    while i < n:
        if bridged[i] == 1:
            j = i
            while j < n and bridged[j] == 1:
                j += 1
            bout_len = j - i
            has_recent_sleep = (i - last_confirmed_sleep) <= cfg.reenter_lookback_epochs
            if has_recent_sleep:
                accepted = bout_len >= cfg.min_bout_reenter_epochs
            else:
                peak_ok = bool(np.nanmax(p[i:j]) >= cfg.tau_enter)
                accepted = peak_ok and (bout_len >= cfg.min_bout_epochs)
            if accepted:
                keep[i:j] = raw[i:j]
                sleep_pos = np.flatnonzero(keep[i:j] == 1)
                if len(sleep_pos) > 0:
                    last_confirmed_sleep = i + int(sleep_pos[-1])
            i = j
        else:
            i += 1
    return keep


def fit_msw_seed(
    x: np.ndarray,
    y_sleep: np.ndarray,
    weights: np.ndarray,
    persons: np.ndarray,
    *,
    seed: int,
    threads: int = 4,
    lgb_cfg: dict[str, Any] | None = None,
    val_share: float = 0.15,
    rounds: int | None = None,
):
    """Fit one LightGBM binary sleep/wake booster with person-level early stopping."""
    import lightgbm as lgb

    cfg = {**CONSTRAINED_LGB, **(lgb_cfg or {})}
    params = {
        "objective": "binary",
        "max_depth": cfg["max_depth"],
        "num_leaves": cfg["num_leaves"],
        "learning_rate": cfg["learning_rate"],
        "feature_fraction": cfg["feature_fraction"],
        "max_bin": cfg["max_bin"],
        "verbose": -1,
        "seed": seed,
        "num_threads": threads,
    }
    dp = {"max_bin": cfg["max_bin"]}
    if rounds is None:
        pool = np.unique(persons)
        rng = np.random.default_rng(seed)
        val_n = max(1, int(round(val_share * pool.size)))
        if pool.size > 1:
            val_mask = np.isin(persons, rng.choice(pool, size=min(val_n, pool.size - 1), replace=False))
            dt = lgb.Dataset(x[~val_mask], y_sleep[~val_mask], weight=weights[~val_mask], params=dp)
            dv = lgb.Dataset(x[val_mask], y_sleep[val_mask], weight=weights[val_mask], reference=dt)
            booster = lgb.train(
                params,
                dt,
                cfg["max_rounds"],
                valid_sets=[dv],
                callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)],
            )
            return booster, max(1, int(booster.best_iteration))
        rounds = min(30, cfg["max_rounds"])

    booster = lgb.train(params, lgb.Dataset(x, y_sleep, weight=weights, params=dp), rounds)
    return booster, int(rounds)


def predict_msw_ensemble(boosters: list[Any], x: np.ndarray) -> np.ndarray:
    """Average predicted ``p_sleep`` across all seed boosters."""
    if not boosters:
        raise ValueError("boosters list must be non-empty")
    preds = [np.asarray(b.predict(x), dtype=np.float64) for b in boosters]
    return np.mean(preds, axis=0)
