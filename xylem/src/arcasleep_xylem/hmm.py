"""Stage 3: Inside-bout 3-class Viterbi HMM (Light / Deep / REM).

Runs strictly inside contiguous Stage-1 sleep bouts, so it is mathematically incapable of
turning a Stage-1 Wake epoch into Sleep or creating false daytime naps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SleepHMM:
    """3-class (Light=0, Deep=1, REM=2) empirical transition & prior log-parameters."""

    log_trans: np.ndarray  # (3, 3)
    log_prior: np.ndarray  # (3,)
    gamma: float = 0.25

    @classmethod
    def fit(
        cls,
        y3_sequences: list[np.ndarray],
        *,
        gamma: float = 0.25,
        smoothing: float = 1.0,
    ) -> SleepHMM:
        counts_t = np.full((3, 3), smoothing, dtype=np.float64)
        counts_p = np.full(3, smoothing, dtype=np.float64)
        for seq in y3_sequences:
            s = np.asarray(seq, dtype=np.int64)
            s = s[(s >= 0) & (s < 3)]
            if len(s) == 0:
                continue
            for v in s:
                counts_p[v] += 1.0
            for a, b in zip(s[:-1], s[1:]):
                counts_t[a, b] += 1.0
        trans = counts_t / counts_t.sum(axis=1, keepdims=True)
        prior = counts_p / counts_p.sum()
        return cls(log_trans=np.log(trans), log_prior=np.log(prior), gamma=float(gamma))

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_trans": self.log_trans.tolist(),
            "log_prior": self.log_prior.tolist(),
            "gamma": float(self.gamma),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SleepHMM:
        return cls(
            log_trans=np.asarray(data["log_trans"], dtype=np.float64),
            log_prior=np.asarray(data["log_prior"], dtype=np.float64),
            gamma=float(data.get("gamma", 0.25)),
        )


def _viterbi_3class(log_emit: np.ndarray, log_trans: np.ndarray, log_prior: np.ndarray, gamma: float) -> np.ndarray:
    t_len = len(log_emit)
    if t_len == 0:
        return np.empty(0, dtype=np.int8)
    if gamma <= 0.0:
        return log_emit.argmax(axis=1).astype(np.int8)

    dp = np.empty((t_len, 3), dtype=np.float64)
    back = np.empty((t_len, 3), dtype=np.int8)
    dp[0] = log_emit[0] + gamma * log_prior
    tr = gamma * log_trans
    for t in range(1, t_len):
        scores = dp[t - 1][:, None] + tr  # (3, 3)
        back[t] = scores.argmax(axis=0).astype(np.int8)
        dp[t] = log_emit[t] + scores.max(axis=0)

    path = np.empty(t_len, dtype=np.int8)
    path[-1] = int(dp[-1].argmax())
    for t in range(t_len - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def decode_inside_bouts(
    sleep_mask: np.ndarray,
    p_ldr: np.ndarray,
    hmm: SleepHMM | None = None,
    stage_offsets: np.ndarray | None = None,
) -> np.ndarray:
    """Decode 4-stage calls (0=wake, 1=light, 2=deep, 3=rem) strictly inside sleep bouts.

    Every epoch with ``sleep_mask == 0`` is guaranteed to remain ``0`` (wake).
    """
    mask = np.asarray(sleep_mask, dtype=bool)
    n = len(mask)
    stages = np.zeros(n, dtype=np.int8)
    if n == 0 or not np.any(mask):
        return stages

    logp = np.log(np.clip(np.asarray(p_ldr, dtype=np.float64), 1e-7, 1.0))
    if stage_offsets is not None:
        logp = logp + np.asarray(stage_offsets, dtype=np.float64)[None, :]

    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if hmm is not None and hmm.gamma > 0.0:
                emit = logp[i:j] - hmm.gamma * hmm.log_prior[None, :]
                seq = _viterbi_3class(emit, hmm.log_trans, hmm.log_prior, hmm.gamma)
            else:
                seq = logp[i:j].argmax(axis=1).astype(np.int8)
            stages[i:j] = seq + 1  # 1=light, 2=deep, 3=rem
            i = j
        else:
            i += 1
    return stages
