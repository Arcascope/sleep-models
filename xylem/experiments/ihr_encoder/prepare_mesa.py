"""MESA inputs for the heart-rate encoder experiment, at three heart-rate resolutions.

Per night (one per MESA subject; nights without a stage file are skipped):
  - Labels: 0 wake, 1 light (N1+N2), 2 deep (N3+N4), 3 REM, −1 unscored, on a 1,800-epoch frame;
    epochs after the epoch holding the last beat-level grid sample are −1.
  - Beats: ECG R-points; IBI kept when 0.3 s < IBI < 2.0 s and within 5 SD of the night's mean;
    each beat gives 60 / IBI bpm at its R-point time.
  - Heart rate at resolution R: ``beat`` (every beat), ``1s`` or ``5s`` (mean of the beats in each
    bin, stamped at the bin's end; a bin with no beat has no sample).
  - Encoder input: :func:`arcasleep_xylem.ihr_encoder.heart_rate_grid`.
  - Features, one row per epoch up to the last beat-level grid sample:
      * Actiwatch activity, aligned to the PSG with the actigraphy–PSG overlap table: log count,
        missing flag, centred means over 5, 11 and 21 epochs, centred 11-epoch max, per-night
        z-score of the 11-epoch mean, minutes since the last count > 10 (capped at 60). Centred
        windows use the part inside the recording.
      * The 25 Xylem release heart-rate features (``arcasleep_tree.features``) from the samples
        at resolution R; windows that run past a recording edge use the part inside it.
  - No recording-position inputs.

Split: subjects shuffled with ``numpy.random.default_rng(0)``; 10% test, 10% validation, the rest
train.

Writes OUT/cache/<R>/mesa_XXXX.npz (``high_res`` float16, ``y``), OUT/features/mesa_hr_<R>.parquet
and OUT/split.json.

Usage: python xylem/experiments/ihr_encoder/prepare_mesa.py MESA_ROOT OUT [--workers N]
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from arcasleep_tree.features import (
    INPUTS,
    epoch_heart_rate,
    low_baseline,
    reach,
    window_stat,
    windows,
)
from arcasleep_xylem.ihr_encoder import SAMPLES_PER_EPOCH, bin_heart_rate, heart_rate_grid

N_EPOCH = 1800
STAGE_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2, 5: 3}
RES = {"beat": None, "1s": 1.0, "5s": 5.0}
HR_AT_TIME = ["hr", "hr_std", "hr_n", "hr_missing", "hr_base", "hr_rel"]


def stages(xml_path: Path) -> np.ndarray:
    y = np.full(N_EPOCH, -1, np.int8)
    root = ET.parse(xml_path).getroot()
    for ev in root.iter("ScoredEvent"):
        if not (ev.findtext("EventType") or "").startswith("Stages"):
            continue
        code = int((ev.findtext("EventConcept") or "x|9").split("|")[-1])
        if code not in STAGE_MAP:
            continue
        a = int(round(float(ev.findtext("Start")) / 30))
        b = a + int(round(float(ev.findtext("Duration")) / 30))
        y[max(a, 0) : min(b, N_EPOCH)] = STAGE_MAP[code]
    return y


def beats(rpoint_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    t = pd.read_csv(rpoint_csv, usecols=["seconds"])["seconds"].to_numpy(np.float64)
    t = np.unique(t[np.isfinite(t)])
    ibi = np.diff(t)
    tb = t[1:]
    ok = (ibi > 0.3) & (ibi < 2.0)
    mu, sd = ibi[ok].mean(), ibi[ok].std()
    ok &= np.abs(ibi - mu) < 5 * sd
    return tb[ok], 60.0 / ibi[ok]


def _roll(x: np.ndarray, w: int, fn: str) -> np.ndarray:
    return getattr(pd.Series(x).rolling(w, center=True, min_periods=1), fn)().to_numpy()


def activity(act_csv: Path, line0: int | None, n_ep: int) -> dict[str, np.ndarray]:
    v = np.full(n_ep, np.nan)
    if line0 is not None and act_csv.exists():
        df = pd.read_csv(act_csv, usecols=["line", "activity"])
        act = dict(zip(df["line"].to_numpy(), df["activity"].to_numpy(np.float64)))
        v = np.array([act.get(line0 + k, np.nan) for k in range(n_ep)])
    miss = ~np.isfinite(v)
    lv = np.log1p(np.clip(np.nan_to_num(v, nan=0.0), 0, None))
    out = {"act_log": np.where(miss, np.nan, lv), "act_missing": miss.astype(float)}
    for w in (5, 11, 21):
        out[f"act_mean_{w}"] = _roll(lv, w, "mean")
    out["act_max_11"] = _roll(lv, 11, "max")
    m11 = out["act_mean_11"]
    out["act_z_11"] = (m11 - np.nanmean(m11)) / (np.nanstd(m11) + 1e-8)
    quiet = np.zeros(n_ep)
    c = 60.0
    for e in range(n_ep):
        c = 0.0 if np.nan_to_num(v[e]) > 10 else min(c + 0.5, 60.0)
        quiet[e] = c
    out["act_quiet_min"] = quiet
    if miss.all():
        for k in out:
            if k != "act_missing":
                out[k] = np.full(n_ep, np.nan)
    return out


def hr_features(t: np.ndarray, bpm: np.ndarray, n_ep: int) -> dict[str, np.ndarray]:
    hr, hr_std, hr_n = epoch_heart_rate(t, bpm, n_ep)
    base = low_baseline(hr, reach(INPUTS, "baseline_blocks"))
    series = {"hr": hr, "hr_rel": hr - base, "hr_valid": (hr_n > 0).astype(float)}
    at_time = {
        "hr": hr,
        "hr_std": hr_std,
        "hr_n": hr_n,
        "hr_missing": (hr_n == 0).astype(float),
        "hr_base": base,
        "hr_rel": hr - base,
    }
    cols = {k: at_time[k] for k in HR_AT_TIME}
    for w in windows(INPUTS):
        if w["signal"] in series:
            cols[w["name"]] = window_stat(series[w["signal"]], w["stat"], w["dir"], w["epochs"])
    return cols


def one(args):
    root, out, sid, line0 = args
    psg = root / "polysomnography"
    try:
        y = stages(psg / "annotations-events-nsrr" / f"mesa-sleep-{sid:04d}-nsrr.xml")
        tb, bpm = beats(psg / "annotations-rpoints" / f"mesa-sleep-{sid:04d}-rpoint.csv")
    except (FileNotFoundError, ET.ParseError, ValueError):
        return sid, None
    grids = {}
    for name, width in RES.items():
        t, v = (tb, bpm) if width is None else bin_heart_rate(tb, bpm, width)
        grids[name] = (t, v, heart_rate_grid(t, v, N_EPOCH, width).astype(np.float16))
    q = np.flatnonzero(grids["beat"][2][:, 2])
    if len(q) == 0:
        return sid, None
    n_ep = min(int(q[-1] // SAMPLES_PER_EPOCH) + 1, N_EPOCH)
    y[n_ep:] = -1
    act = activity(root / "actigraphy" / f"mesa-sleep-{sid:04d}.csv", line0, n_ep)
    tables = {}
    for name, (t, v, hi) in grids.items():
        np.savez_compressed(out / "cache" / name / f"mesa_{sid:04d}.npz", high_res=hi, y=y)
        df = pd.DataFrame(
            {k: c.astype(np.float32) for k, c in {**act, **hr_features(t, v, n_ep)}.items()}
        )
        df.insert(0, "y4", y[:n_ep].astype(np.int8))
        df.insert(0, "epoch", np.arange(n_ep, dtype=np.int32))
        df.insert(0, "subject", f"{sid:04d}")
        df.insert(0, "person", f"{sid:04d}")
        df.insert(0, "cohort", "mesa")
        tables[name] = df
    return sid, tables


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for name in RES:
        (a.out / "cache" / name).mkdir(parents=True, exist_ok=True)
    (a.out / "features").mkdir(parents=True, exist_ok=True)
    ov = pd.read_csv(a.root / "overlap" / "mesa-actigraphy-psg-overlap.csv")
    line0 = dict(zip(ov["mesaid"].astype(int), ov["line"].astype(int)))
    sids = sorted(
        int(p.name.split("-")[2])
        for p in (a.root / "polysomnography" / "annotations-rpoints").glob("*.csv")
    )
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in RES}
    kept, skipped = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (sid, tables) in enumerate(
            ex.map(one, [(a.root, a.out, s, line0.get(s)) for s in sids], chunksize=4)
        ):
            if tables is None:
                skipped.append(sid)
                continue
            kept.append(sid)
            for name in RES:
                parts[name].append(tables[name])
            if i % 200 == 0:
                print(i, len(sids), flush=True)
    for name in RES:
        df = pd.concat(parts[name], ignore_index=True)
        df.to_parquet(a.out / "features" / f"mesa_hr_{name}.parquet", index=False)
        print(name, df.shape, flush=True)
    ids = np.array(sorted(kept))
    perm = np.random.default_rng(0).permutation(len(ids))
    n_te = round(0.1 * len(ids))
    te, va, tr = perm[:n_te], perm[n_te : 2 * n_te], perm[2 * n_te :]
    json.dump(
        {
            "train": ids[tr].tolist(),
            "val": ids[va].tolist(),
            "test": ids[te].tolist(),
            "skipped": skipped,
        },
        open(a.out / "split.json", "w"),
    )
    print(
        f"nights {len(ids)} (train {len(tr)} val {len(va)} test {len(te)}); skipped {len(skipped)}"
    )


if __name__ == "__main__":
    main()
