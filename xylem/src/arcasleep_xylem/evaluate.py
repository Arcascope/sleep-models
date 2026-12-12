"""Evaluation metrics: nocturnal PSG, SENSE 24h PSG, and growing zero-nap 24h trajectories.

For confirmed zero-nap 24h free-living recordings (such as Eric's daily multi-device logs
and upcoming team 24h logs):
  - There is ZERO ground-truth sleep outside the main nocturnal bout.
  - Every epoch called sleep outside the main bout is a clean daytime false positive.
  - Trajectories are computed both cumulatively and over rolling horizons of
    1d, 3d, 7d, 14d, and 30d, sliced overall, by device, and by wearer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPOCH_MIN = 0.5
DEFAULT_ROLLING_HORIZONS = (1, 3, 7, 14, 30)


def cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    valid = (yt >= 0) & (yt < n_classes) & (yp >= 0) & (yp < n_classes)
    yt, yp = yt[valid], yp[valid]
    if len(yt) == 0:
        return float("nan")
    cm = np.bincount(yt * n_classes + yp, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = float(np.dot(cm.sum(axis=1), cm.sum(axis=0))) / (n * n)
    if pe >= 1.0 - 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def score_psg_recording(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard nocturnal & 24h PSG sleep/wake and 4-stage metrics for one recording."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    valid = (yt >= 0) & (yt <= 3) & (yp >= 0) & (yp <= 3)
    yt, yp = yt[valid], yp[valid]
    if len(yt) == 0:
        return {k: float("nan") for k in ("kappa_sw", "kappa_4", "sleep_sens", "wake_spec", "rem_recall", "tst_err_min")}

    yt_sw = (yt > 0).astype(np.int64)
    yp_sw = (yp > 0).astype(np.int64)
    wake_n = int((yt_sw == 0).sum())
    sleep_n = int((yt_sw == 1).sum())
    rem_n = int((yt == 3).sum())

    return {
        "kappa_sw": cohen_kappa(yt_sw, yp_sw, 2),
        "kappa_4": cohen_kappa(yt, yp, 4),
        "sleep_sens": float(((yp_sw == 1) & (yt_sw == 1)).sum() / sleep_n) if sleep_n else float("nan"),
        "wake_spec": float(((yp_sw == 0) & (yt_sw == 0)).sum() / wake_n) if wake_n else float("nan"),
        "rem_recall": float(((yp == 3) & (yt == 3)).sum() / rem_n) if rem_n else float("nan"),
        "tst_err_min": float(EPOCH_MIN * (int(yp_sw.sum()) - sleep_n)),
        "false_sleep_min": float(EPOCH_MIN * int(((yp_sw == 1) & (yt_sw == 0)).sum())),
    }


def _find_contiguous_bouts(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, dtype=bool)
    bouts: list[tuple[int, int]] = []
    n = len(m)
    i = 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            bouts.append((i, j))
            i = j
        else:
            i += 1
    return bouts


def identify_main_sleep_bout(
    sleep_mask: np.ndarray,
    *,
    bridge_gap_epochs: int = 120,  # 60 min WASO bridge so split nights stay one main bout
) -> tuple[int, int] | None:
    """Return ``(start, end)`` epoch span of the main sleep bout, or ``None`` if no sleep."""
    m = np.asarray(sleep_mask, dtype=bool)
    bouts = _find_contiguous_bouts(m)
    if not bouts:
        return None

    # Merge sleep bouts separated by <= bridge_gap_epochs into candidate episodes.
    merged: list[tuple[int, int]] = [bouts[0]]
    for start, end in bouts[1:]:
        prev_s, prev_e = merged[-1]
        if (start - prev_e) <= bridge_gap_epochs:
            merged[-1] = (prev_s, end)
        else:
            merged.append((start, end))

    # Main bout = candidate episode with the largest total called sleep epochs.
    best = max(merged, key=lambda span: int(m[span[0] : span[1]].sum()))
    return best


@dataclass(frozen=True)
class DaytimeFalseSleepSummary:
    """Zero-nap 24h daytime false-sleep metrics for a single day-recording."""

    main_bout_sleep_min: float
    daytime_false_sleep_min: float
    false_nap_bouts: int
    longest_false_nap_min: float
    zero_false_sleep_day: bool


def score_zero_nap_day(
    stages: np.ndarray,
    *,
    bridge_gap_epochs: int = 120,
    min_nap_epochs: int = 10,  # 5 min minimum to count as a false-nap bout
) -> DaytimeFalseSleepSummary:
    """Score one 24h recording from a confirmed zero-nap wearer (0 sleep outside main bout)."""
    sleep = np.asarray(stages, dtype=np.int64) > 0
    main_span = identify_main_sleep_bout(sleep, bridge_gap_epochs=bridge_gap_epochs)
    if main_span is None:
        return DaytimeFalseSleepSummary(
            main_bout_sleep_min=0.0,
            daytime_false_sleep_min=0.0,
            false_nap_bouts=0,
            longest_false_nap_min=0.0,
            zero_false_sleep_day=True,
        )

    ms, me = main_span
    main_sleep_min = float(EPOCH_MIN * int(sleep[ms:me].sum()))
    outside = sleep.copy()
    outside[ms:me] = False

    daytime_false_min = float(EPOCH_MIN * int(outside.sum()))
    outside_bouts = _find_contiguous_bouts(outside)
    nap_lengths = [e - s for s, e in outside_bouts if (e - s) >= min_nap_epochs]
    return DaytimeFalseSleepSummary(
        main_bout_sleep_min=main_sleep_min,
        daytime_false_sleep_min=daytime_false_min,
        false_nap_bouts=len(nap_lengths),
        longest_false_nap_min=float(EPOCH_MIN * max(nap_lengths)) if nap_lengths else 0.0,
        zero_false_sleep_day=(daytime_false_min == 0.0),
    )


def compute_rolling_trajectories(
    daily_df: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_ROLLING_HORIZONS,
    group_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Compute cumulative and rolling 1d/3d/7d/14d/30d trajectories for a growing 24h cohort.

    ``daily_df`` must have columns:
      - ``date`` (parseable date / datetime)
      - ``daytime_false_sleep_min``
      - ``false_nap_bouts``
      - ``zero_false_sleep_day`` (bool or 0/1)
    Optional grouping columns such as ``device`` or ``wearer`` may be passed via ``group_cols``.
    """
    if daily_df.empty:
        return pd.DataFrame()

    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["zero_false_sleep_day"] = df["zero_false_sleep_day"].astype(float)

    def _roll_one(g: pd.DataFrame) -> pd.DataFrame:
        # Aggregate to one row per calendar date within the group (e.g. if multiple wearers/devices
        # share a date when group_cols == ()).
        by_day = (
            g.groupby("date", as_index=False)
            .agg(
                n_recordings=("daytime_false_sleep_min", "size"),
                daytime_false_sleep_min=("daytime_false_sleep_min", "mean"),
                false_nap_bouts=("false_nap_bouts", "mean"),
                zero_false_sleep_rate=("zero_false_sleep_day", "mean"),
            )
            .sort_values("date")
            .set_index("date")
        )
        out = by_day.copy()
        out["cum_recordings"] = by_day["n_recordings"].cumsum()
        out["cum_false_sleep_min"] = by_day["daytime_false_sleep_min"].expanding().mean()
        out["cum_false_nap_bouts"] = by_day["false_nap_bouts"].expanding().mean()
        out["cum_zero_false_sleep_rate"] = by_day["zero_false_sleep_rate"].expanding().mean()

        for h in horizons:
            win = f"{int(h)}D"
            out[f"roll_{h}d_false_sleep_min"] = by_day["daytime_false_sleep_min"].rolling(win, min_periods=1).mean()
            out[f"roll_{h}d_false_nap_bouts"] = by_day["false_nap_bouts"].rolling(win, min_periods=1).mean()
            out[f"roll_{h}d_zero_false_sleep_rate"] = (
                by_day["zero_false_sleep_rate"].rolling(win, min_periods=1).mean()
            )
        return out.reset_index()

    if not group_cols:
        return _roll_one(df)

    parts = []
    for keys, grp in df.groupby(list(group_cols), sort=True):
        rolled = _roll_one(grp)
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        for col, val in zip(group_cols, key_tuple):
            rolled.insert(0, col, val)
        parts.append(rolled)
    return pd.concat(parts, ignore_index=True)
