"""Causal sleep-history features derived strictly from earlier Stage-1 sleep calls.

For every epoch ``t`` within a recording, only calls at indices ``< t`` are used:
  - ``prior_sleep_min``: minutes called sleep in the previous 8 h (960 epochs)
  - ``prior_sleep_2h_min``: minutes called sleep in the previous 2 h (240 epochs)
  - ``sleep_debt_ema``: S_t = 0.995 * S_{t-1} + 0.005 * sleep_{t-1}, S_0 = 0
  - ``wake_streak_min``: consecutive wake minutes immediately before t, capped at 480;
    NaN until the recording's first sleep call so recording start time is never leaked.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

HISTORY_COLUMNS = (
    "prior_sleep_min",
    "prior_sleep_2h_min",
    "sleep_debt_ema",
    "wake_streak_min",
)
EPOCH_MIN = 0.5


def compute_causal_history(
    sleep_calls: np.ndarray,
    recording_starts: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute the four causal history arrays from binary sleep calls.

    Parameters
    ----------
    sleep_calls
        1D binary array (0 = wake, 1 = sleep) ordered by epoch within each recording.
    recording_starts
        Optional 1D int array of length ``len(sleep_calls)`` giving the first row index of
        each row's recording. When ``None``, all rows belong to a single recording.
    """
    s = np.asarray(sleep_calls, dtype=np.int64)
    n = len(s)
    if n == 0:
        return {col: np.empty(0, dtype=np.float64) for col in HISTORY_COLUMNS}

    if recording_starts is None:
        start = np.zeros(n, dtype=np.int64)
    else:
        start = np.asarray(recording_starts, dtype=np.int64)
        if len(start) != n:
            raise ValueError(f"recording_starts length {len(start)} != sleep_calls length {n}")

    excl = np.cumsum(s) - s
    idx = np.arange(n, dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    for name, win in (("prior_sleep_min", 960), ("prior_sleep_2h_min", 240)):
        lo = np.maximum(idx - win, start)
        out[name] = EPOCH_MIN * (excl - excl[lo])

    ema = np.empty(n, dtype=np.float64)
    streak = np.full(n, np.nan, dtype=np.float64)
    bounds = np.r_[np.flatnonzero(np.r_[True, start[1:] != start[:-1]]), n]
    for a, b in zip(bounds[:-1], bounds[1:]):
        x = s[a:b].astype(np.float64)
        prev = np.r_[0.0, x[:-1]]
        ema[a:b] = lfilter([0.005], [1.0, -0.995], prev)
        seen = np.cumsum(prev) > 0
        last_sleep = np.maximum.accumulate(np.where(prev > 0, np.arange(b - a), -1))
        st = EPOCH_MIN * (np.arange(b - a) - last_sleep).astype(np.float64)
        streak[a:b] = np.where(seen, np.minimum(st, 480.0), np.nan)

    out["sleep_debt_ema"] = ema
    out["wake_streak_min"] = streak
    return out
