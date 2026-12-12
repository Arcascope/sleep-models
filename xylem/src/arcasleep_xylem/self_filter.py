"""Self-filter for persistent narrow-band periodic interference in wrist accelerometry.

Operates on a single recording ``(t, x, y, z)`` without external reference sensors:
  1. Resamples to a uniform grid (default 25 Hz) and computes summed-axis 120 s Hann STFT PSD
     every 30 s (0.0083 Hz resolution).
  2. Detects narrow peaks in ``[f_min, f_max]`` (0.6 Hz to min(f_max, Nyquist - 0.3 Hz)) with
     SNR >= 6.0 over a ±0.15 Hz running median and sharpness >= 0.4 (peak ±1 bin / peak ±6 bins).
  3. Links peaks across 30 s hops (<= 0.03 Hz drift, up to 4 missed windows) into tracks lasting
     >= 10 min with >= 50% fill.
  4. Subtracts fitted sinusoids per axis over overlapping 60 s Hann/triangular windows (hop 30 s)
     with an amplitude cap (3x median amplitude) so genuine wearer movement is untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks


@dataclass(frozen=True)
class SelfFilterConfig:
    fs: float = 25.0
    win_s: float = 120.0
    hop_s: float = 30.0
    fit_s: float = 60.0
    f_min: float = 0.6
    f_max_cap: float = 12.2  # up to Nyquist - 0.3 Hz at 25 Hz
    snr_min: float = 6.0
    sharp_min: float = 0.4
    link_hz: float = 0.03
    max_miss: int = 4
    min_dur_s: float = 600.0
    min_fill: float = 0.5
    amp_cap: float = 3.0


def _stft_summed_psd(g: np.ndarray, fs: float, win_s: float, hop_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_win = int(round(win_s * fs))
    n_hop = int(round(hop_s * fs))
    n = len(g)
    if n < n_win:
        return np.empty(0), np.empty(0), np.empty((0, 0))
    starts = np.arange(0, n - n_win + 1, n_hop)
    hann = np.hanning(n_win).astype(np.float64)
    freqs = np.fft.rfftfreq(n_win, d=1.0 / fs)
    psd = np.zeros((len(starts), len(freqs)), dtype=np.float64)
    for k, s in enumerate(starts):
        seg = g[s : s + n_win]
        seg = seg - seg.mean(axis=0, keepdims=True)
        spec = np.fft.rfft(seg * hann[:, None], axis=0)
        psd[k] = np.sum(np.abs(spec) ** 2, axis=1)
    times = (starts + n_win / 2.0) / fs
    return times, freqs, psd


def _detect_and_track_lines(
    times: np.ndarray,
    freqs: np.ndarray,
    psd: np.ndarray,
    cfg: SelfFilterConfig,
) -> list[list[tuple[int, float, float]]]:
    if len(times) == 0 or len(freqs) < 15:
        return []
    df = float(freqs[1] - freqs[0])
    fmax = min(cfg.f_max_cap, float(freqs[-1]) - 0.3)
    med_bins = max(5, 2 * int(round(0.15 / df)) + 1)
    band = (freqs >= cfg.f_min) & (freqs <= fmax)

    cands: list[tuple[int, float, float]] = []
    for w in range(psd.shape[0]):
        p = psd[w]
        if not np.isfinite(p).all() or p.sum() <= 0:
            continue
        med = np.maximum(median_filter(p, size=med_bins, mode="nearest"), 1e-30)
        snr = p / med
        pks, _ = find_peaks(snr)
        pks = pks[band[pks] & (snr[pks] >= cfg.snr_min) & (pks >= 6) & (pks < len(freqs) - 6)]
        for i in pks:
            sharp = float(p[i - 1 : i + 2].sum() / max(p[i - 6 : i + 7].sum(), 1e-30))
            if sharp >= cfg.sharp_min:
                cands.append((w, float(freqs[i]), float(snr[i])))

    tracks: list[list[tuple[int, float, float]]] = []
    active: list[int] = []
    for w in sorted({c[0] for c in cands}):
        here = sorted([c for c in cands if c[0] == w], key=lambda c: -c[2])
        used: set[int] = set()
        for c in here:
            best = None
            for k in active:
                tr = tracks[k]
                if w - tr[-1][0] <= cfg.max_miss + 1 and abs(tr[-1][1] - c[1]) <= cfg.link_hz and k not in used:
                    if best is None or abs(tr[-1][1] - c[1]) < abs(tracks[best][-1][1] - c[1]):
                        best = k
            if best is None:
                tracks.append([c])
                active.append(len(tracks) - 1)
                used.add(len(tracks) - 1)
            else:
                tracks[best].append(c)
                used.add(best)
        active = [k for k in active if w - tracks[k][-1][0] <= cfg.max_miss]

    lines = []
    for tr in tracks:
        n_span = tr[-1][0] - tr[0][0] + 1
        dur = float(times[tr[-1][0]] - times[tr[0][0]]) + cfg.hop_s
        if dur >= cfg.min_dur_s and (len(tr) / n_span) >= cfg.min_fill:
            lines.append(tr)
    return lines


def self_filter_accel(
    accel: np.ndarray,
    cfg: SelfFilterConfig | None = None,
) -> tuple[np.ndarray, int]:
    """Remove persistent narrow-band periodic interference from ``(N, 4)`` accelerometry.

    Parameters
    ----------
    accel
        ``(N, 4)`` array with columns ``[t_s, x_g, y_g, z_g]``.

    Returns
    -------
    cleaned_accel, n_lines_removed
    """
    cfg = cfg or SelfFilterConfig()
    arr = np.asarray(accel, dtype=np.float64)
    if len(arr) < 20:
        return arr.copy(), 0

    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]
    t = arr[:, 0]
    g = arr[:, 1:4]
    t0 = float(t[0])
    dur = float(t[-1] - t0)
    if dur < cfg.win_s:
        return arr.copy(), 0

    # Measure native sampling rate and cap search band strictly below measured Nyquist.
    dt = np.diff(t)
    dt_pos = dt[(dt > 0.0) & (dt < 1.0)]
    if len(dt_pos) == 0:
        return arr.copy(), 0
    fs_meas = float(1.0 / np.median(dt_pos))
    nyquist = 0.5 * fs_meas
    f_max_eff = min(cfg.f_max_cap, 0.96 * nyquist)
    if f_max_eff <= cfg.f_min:
        return arr.copy(), 0

    # Uniform grid at measured sampling rate (never upsampling past native Nyquist).
    fs_grid = fs_meas
    n_u = int(np.floor(dur * fs_grid)) + 1
    if n_u < int(cfg.win_s * fs_grid):
        return arr.copy(), 0
    tu = t0 + np.arange(n_u, dtype=np.float64) / fs_grid
    gu = np.column_stack([np.interp(tu, t, g[:, axis]) for axis in range(3)])

    eff_cfg = replace(cfg, fs=fs_grid, f_max_cap=f_max_eff)
    times, freqs, psd = _stft_summed_psd(gu, fs_grid, eff_cfg.win_s, eff_cfg.hop_s)
    lines = _detect_and_track_lines(times, freqs, psd, eff_cfg)
    if not lines:
        return arr.copy(), 0

    # Precompute median amplitude per line across its active 60 s windows for amplitude capping.
    fit_half = cfg.fit_s / 2.0
    centers = t0 + np.arange(fit_half, dur - fit_half + 1e-6, cfg.hop_s)
    # Map each line to active (start_t, end_t, window_times, window_freqs).
    line_meta = []
    for tr in lines:
        wt = t0 + np.array([times[c[0]] for c in tr], dtype=np.float64)
        wf = np.array([c[1] for c in tr], dtype=np.float64)
        line_meta.append((float(wt[0] - cfg.hop_s), float(wt[-1] + cfg.hop_s), wt, wf))

    # First pass: estimate per-window sinusoid amplitudes to get robust median amplitude cap.
    win_fits: list[tuple[np.ndarray, np.ndarray, list[int], np.ndarray]] = []
    amps_per_line: list[list[float]] = [[] for _ in line_meta]

    for c_t in centers:
        active_ids = []
        active_f = []
        for lid, (st, en, wt, wf) in enumerate(line_meta):
            if st <= c_t <= en:
                f_est = float(wf[int(np.argmin(np.abs(wt - c_t)))])
                active_ids.append(lid)
                active_f.append(f_est)
        if not active_ids:
            continue

        lo = int(np.searchsorted(t, c_t - fit_half, side="left"))
        hi = int(np.searchsorted(t, c_t + fit_half, side="right"))
        if hi - lo < 20:
            continue
        tw = t[lo:hi] - c_t
        gw = g[lo:hi]

        # Joint least squares: constant + slope + cos/sin for all active lines.
        cols = [np.ones_like(tw), tw / fit_half]
        for f_hz in active_f:
            ang = 2.0 * np.pi * f_hz * tw
            cols.append(np.cos(ang))
            cols.append(np.sin(ang))
        design = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(design, gw, rcond=None)  # (2 + 2*L, 3)

        for k, lid in enumerate(active_ids):
            c_cos = coef[2 + 2 * k]
            c_sin = coef[2 + 2 * k + 1]
            amp = float(np.sqrt(np.sum(c_cos**2 + c_sin**2)))
            amps_per_line[lid].append(amp)

        win_fits.append((np.array([lo, hi]), design[:, 2:], active_ids, coef[2:]))

    med_amp = [float(np.median(a)) if a else 0.0 for a in amps_per_line]

    # Second pass: overlap-add subtraction with triangular weights and amplitude cap.
    sub_num = np.zeros_like(g)
    sub_den = np.zeros(len(g), dtype=np.float64)
    for bounds, basis, active_ids, coef_s in win_fits:
        lo, hi = int(bounds[0]), int(bounds[1])
        tw = t[lo:hi]
        c_t = 0.5 * (tw[0] + tw[-1])
        w_tri = np.maximum(0.0, 1.0 - np.abs(tw - c_t) / fit_half)

        coef_capped = coef_s.copy()
        for k, lid in enumerate(active_ids):
            c_cos = coef_capped[2 * k]
            c_sin = coef_capped[2 * k + 1]
            amp = float(np.sqrt(np.sum(c_cos**2 + c_sin**2)))
            cap = cfg.amp_cap * med_amp[lid]
            if cap > 0 and amp > cap:
                scale = cap / amp
                coef_capped[2 * k] *= scale
                coef_capped[2 * k + 1] *= scale

        sinusoid = basis @ coef_capped
        sub_num[lo:hi] += sinusoid * w_tri[:, None]
        sub_den[lo:hi] += w_tri

    cleaned = arr.copy()
    mask = sub_den > 1e-12
    cleaned[mask, 1:4] = g[mask] - sub_num[mask] / sub_den[mask, None]
    return cleaned, len(lines)
