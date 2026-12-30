---
license: mit
tags:
- safetensors
- xylem
- sleep-staging
- actigraphy
- accelerometer
- heart-rate
- gradient-boosted-trees
- tcn
- hybrid-cnn
- time-series
---

# Arcascope/arcasleep-xylem-adult · 0.2.0

**5-stage Hybrid Xylem (`Hybrid-5s + MESA`) with LightGBM convex-hull wake gating: all-day false-sleep rejection with flagship 5-stage and 4-stage accuracy across wrist wearables and clinical PSG.**

| | |
|:---|:---|
| **Predicts** | 5-stage `wake`, `n1`, `n2`, `n3`, `rem` (plus 4-stage `light = n1 + n2`, `deep = n3`) per 30-s epoch |
| **For** | Adults |
| **Input** | Wrist accelerometer (or 30-s ActiGraph-scale counts) + heart rate (binned to 5-s BPM); optional accel-only `nohr/` tier |
| **Architecture** | Stage 1 LightGBM `M_sw` + hysteresis convex-hull gate (`0.010 GFLOPs` / 24h) → ungated 5-stage `Hybrid-5s` (Sridhar et al. 2020 1D-CNN IHR encoder + dilated residual TCN; `1.23 GFLOPs` / 8h hull) |
| **Wearanize+, held out (S1)** | **v0.2.0 `Hybrid-5s`:** 5-stage κ **0.562**, 4-stage κ **0.576** (`+0.046` vs v0.1.0 HR `0.530`), motionless-wake rec **78.1%** |
| **SleepAccel, held out** | **v0.2.0 `Hybrid-5s`:** 5-stage κ **0.571**, 4-stage κ **0.611** (`+0.086` vs v0.1.0 HR `0.525`), N3 rec **86.7%**, REM rec **85.2%** |
| **BOAS, held out (all-cohort v0.2.0)** | **PSG+IMU (`n = 71`):** κ₅ **0.648**, κ₄ **0.669** (`acc₅ 78.4%`); **HB+IMU (`n = 56`):** κ₅ **0.625**, κ₄ **0.648** (`acc₅ 77.0%`) |
| **24h daytime false-sleep (free-living)** | **0.0 min/day** daytime (`09:00–21:00`) false sleep on WHOOP (`n = 9` days), **0.7 min/day** on Hub Oura (`n = 15` days) |
| **License** | MIT |

## What's new in v0.2.0

Xylem v0.2.0 upgrades the adult HR-enabled model from v0.1.0's 4-stage features-only TCN to a **5-stage `Hybrid-5s` architecture** trained on a unified `(30-s ActiGraph-scale counts + 5-s BPM)` surface across **six sleep cohorts including MESA**, paired with **Stage-1 LightGBM convex-hull sleep-window handoff**:

- **Native 5-stage (`Wake / N1 / N2 / N3 / REM`) supervision with large 4-stage gains over v0.1.0.** On strictly held-out **Wearanize+** (`n = 92` nights, Scorer 1), v0.2.0 lifts 4-stage κ from `0.530` (v0.1.0 HR) to **0.576** (`κ₅ = 0.562`, `acc₅ = 69.2%`). On strictly held-out **SleepAccel** (`n = 30` Apple Watch nights), v0.2.0 lifts 4-stage κ from `0.525` (v0.1.0 continuous) / `0.537` (lights-out) to **0.611** (`κ₅ = 0.571`, `acc₅ = 70.6%`).
- **Sridhar et al. (2020) 1D-CNN instantaneous heart-rate encoder (`Hybrid-5s`).** Adding a 5-block residual 1D-CNN encoder with BatchNorm and squeeze-excitation over 2-minute windows of 5-s-binned BPM (following [Sridhar et al. 2020](https://doi.org/10.1038/s41746-020-0291-x), *npj Digital Medicine* 3:106) synergizes strongly with MESA scale (`+0.015` to `+0.061` κ₅ over features-only TCN across every holdout).
- **Avoids the commercial wrist-tracker collapse on motionless wake and low-SE nights.** Benchmarked with Menghini-style discrepancy metrics against Topalidis et al. (2026), `Hybrid-5s (+ MESA)` achieves **78.1%** motionless-wake (`cnt = 0`) recall on Wearanize+, **82.1% / 77.9%** on BOAS PSG/HB, and **74.5%** on MESA test, with Sleep Efficiency proportional-bias slopes of **−0.01 to −0.25** (3–4× flatter than commercial wearables' `−0.61` to `−0.85`).
- **LightGBM convex-hull sleep-window handoff eliminates daytime false sleep and cuts 24h compute ~3×.** Stage-1 LightGBM `M_sw` runs over the full 24h recording (`0.010 GFLOPs`, `1.19 ms` CPU) to identify sleep bouts and their padded convex hull(s), then hands only those windows (~7–9 h) to ungated 5-stage `Hybrid-5s + TCN` (`1.23 GFLOPs` / 8h vs `3.69 GFLOPs` / 24h). Outside the hull, epochs are locked to `Wake`; inside the hull, `Hybrid-5s` runs ungated so motionless wake (WASO) and sleep-onset/offset edges remain sharp.

## Architecture

Xylem v0.2.0 decouples **24-hour sleep-window isolation** from **inside-window 5-stage staging**:

1. **Stage 1 · `M_sw` Binary LightGBM + 24-Hour Hysteresis Gate + Padded Convex Hull.** Three-seed LightGBM binary ensemble (`254` trees, `0.0102 GFLOPs` / 24h) produces `p_sleep`, followed by the hysteresis bout gate (`tau_enter = 0.75`, `tau_stay = 0.50`, `min_bout_epochs = 30` / 15 min, `max_gap_bridge_epochs = 4` / 2 min). Confirmed bouts separated by at most `max_merge_gap_epochs = 240` (2 h, bridging nocturnal WASO) are merged into a contiguous convex hull and padded by `pad_epochs = 60` (30 min) on each edge. Epochs outside all hulls are locked to `Wake` (`p_wake = 1.0`).
2. **Stage 2 · 5-Stage `Hybrid-5s` Encoder + Dilated Residual TCN (inside each hull).**
   - **Instantaneous HR Encoder (Sridhar et al. 2020):** 5 residual 1D-CNN blocks (`3 → 6 → 12 → 24 → 48 → 96` channels, kernel 3, BatchNorm, LeakyReLU `0.15`, 2× max-pool, channel squeeze-excitation) over a 256-sample (2-min) window centred on each 30-s epoch of a 64-sample/epoch 5-s-binned BPM grid, producing 768 learned cardiac features per epoch.
   - **Engineered Features (61-d):** 36 ActiGraph-scale 30-s count-window features (`cnt_log`, `cnt_zero`, `cnt_rel`, `cnt_bout`, `cnt_tsb_min`, `cnt_tnb_min`, multi-horizon backward/forward means, maxima, and SDs) + 25 5-s-binned HR features (`hr`, `hr_std`, `hr_n`, `hr_missing`, `hr_base`, `hr_rel`, multi-horizon summaries).
   - **Dilated Residual TCN:** Concatenated `(768 + 61)` per-epoch features enter a 3-seed dilated depthwise-separable residual TCN (`d_model = 64`, kernel 7, dilations `[1, 2, 4, 8, 16, 32, 64, 128]`, 12.8-hour receptive field, `222,675` params/seed) outputting 5-class probabilities `[Wake, N1, N2, N3, REM]`.
3. **Accel-only (`nohr/`) compatibility:** Existing v0.1.0 3-stage wake-gated bundles (`M_sw` → 3-class TCN → inside-bout 3-class Viterbi HMM) remain supported in `XylemBundle` for accelerometer-only deployments without HR.

## Performance

### Leave-cohort-out validation (Wearanize+ and SleepAccel held out)

Each held-out v0.2.0 `Hybrid-5s (+ MESA)` 3-seed ensemble was trained **without** the evaluated wrist cohort (see [2026-12-29 §2–§3](https://github.com/Arcascope/sleep-models-research-logs) for full 2×2 ablations and paired 5,000-draw participant-bootstrap CIs):

| Holdout Cohort | Model | Protocol | 5-stage κ₅ | 4-stage κ₄ | acc₅ / bacc₅ | N3 rec | REM rec | Light N1vN2 AP / AUC |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| **Wearanize+ S1** (`n = 92`) | **Xylem v0.2.0 `Hybrid-5s` (+ MESA)** | Held out | **0.562** | **0.576** | **69.2% / 59.3%** | 62.2% | **72.4%** | 0.426 / **0.858** |
| | Xylem v0.1.0 HR | Held out (`n = 90`) | — | 0.530 | — | 74.7% | 59.8% | — |
| | Tree HR / BiDoze v0.3.0 | Held out (`n = 90`) | — | 0.447 / 0.400 | — | — | — | — |
| **Wearanize+ S2** (`n = 92`) | **Xylem v0.2.0 `Hybrid-5s` (+ MESA)** | Held out | **0.547** | **0.578** | **67.8% / 57.9%** | 68.7% | **74.7%** | 0.397 / **0.796** |
| | Xylem v0.1.0 HR | Held out (`n = 90`) | — | 0.512 | — | 79.0% | 60.7% | — |
| **SleepAccel** (`n = 30`) | **Xylem v0.2.0 `Hybrid-5s` (+ MESA)** | Held out | **0.571** | **0.611** | **70.6% / 60.6%** | 86.7% | **85.2%** | 0.465 / 0.846 |
| | Xylem v0.1.0 HR (cont. / lights-out) | Held out (`n = 30`) | — | 0.525 / 0.537 | — | 91.7% | 74.1% | — |
| | Tree HR / BiDoze v0.3.0 (`n = 28`) | Held out | — | 0.457 / 0.437 | — | — | — | — |

### Strictly unseen external holdouts (all-cohort v0.2.0 3-seed bundle)

Trained on all 5 wrist cohorts (`Wearanize+ + SleepAccel + BIDSleep + Weaver + AAUWSS`) + `MESA train` (`1,425` nights) and evaluated raw (no prior shift) on strictly unseen BOAS and held-out MESA test:

| Cohort | Nights | 5-stage κ₅ | 4-stage κ₄ | acc₅ | Sleep/wake κ | N3 rec | REM rec |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **BOAS PSG+IMU** (clinical PPG + forehead IMU, unseen) | 71 | **0.648** | **0.669** | **78.4%** | **0.758** | 57.4% | **82.4%** |
| **BOAS HB+IMU** (wearable headband PPG + IMU, unseen) | 56 | **0.625** | **0.648** | **77.0%** | **0.708** | 52.5% | **81.9%** |
| **MESA test** (Actiwatch + ECG, in-distribution holdout) | 193 | **0.652** | **0.705** | **76.4%** | **0.816** | 21.1% | **80.7%** |

- *Optional zero-retraining AASM prior adjustment* (`π_AASM = [0.15, 0.05, 0.50, 0.10, 0.20]`) lifts BOAS PSG+IMU to `κ₅ = 0.666 / κ₄ = 0.683 / acc₅ = 80.4%` and BOAS HB+IMU to `κ₅ = 0.644 / κ₄ = 0.662 / acc₅ = 79.2%`.

### Motionless wake and proportional-bias discrepancy (Topalidis et al. 2026 benchmark)

![Four-class sleep staging benchmark comparing Topalidis et al. (2026) consumer sleep trackers against Hybrid Xylem across BOAS, MESA, SleepAccel, and Wearanize+](assets/topalidis_vs_xylem_benchmark.png)

![Per-cohort Bland-Altman plots for Hybrid-5s (+ MESA) across 5 physiologically distinct cohorts showing Sleep Efficiency, Total Sleep Time, REM duration, and Deep (N3) duration](assets/xylem_bland_altman_grid.png)

| Cohort (Device) | Model | Total Wake rec | Motionless Wake (`cnt = 0`) rec | SE prop. slope `b₁` | SE `ICC(A,1)` | REM `ICC(A,1)` |
|:---|:---|---:|---:|---:|---:|---:|
| **Wearanize+ S1** (Empatica E4, `n = 92`) | **Xylem v0.2.0 `Hybrid-5s`** | **87.1%** | **78.1%** | **−0.21** | 0.56 | **0.67** |
| **SleepAccel** (Apple Watch, `n = 30`) | **Xylem v0.2.0 `Hybrid-5s`** | 59.4% | **56.9%** | **−0.25** | **0.65** | **0.74** |
| **BOAS PSG+IMU** (`n = 71`) | **Xylem v0.2.0 `Hybrid-5s`** | **88.2%** | **82.1%** | **−0.01** | **0.83** | 0.60 |
| **BOAS HB+IMU** (`n = 56`) | **Xylem v0.2.0 `Hybrid-5s`** | **85.2%** | **77.9%** | **−0.21** | **0.65** | **0.61** |
| **MESA test** (`n = 193`) | **Xylem v0.2.0 `Hybrid-5s`** | **87.9%** | **74.5%** | **−0.18** | **0.81** | **0.66** |
| *Topalidis '26 commercial wrist/ring* | *Oura / AW S9 / WHOOP / Fitbit / Garmin* | *29–66%* | *(not split)* | *−0.61 to −0.85* | *0.20–0.49* | *0.54–0.71* |

### 24-hour free-living daytime false-sleep verification (packaged convex-hull v0.2.0)

| Cohort | Days | Mean hull window | 09:00–21:00 sleep (v0.1.0 vs v0.2.0-hull) | Outside Stage-1 gate (mean / med) | Days ≥ 15m outside gate |
|:---|---:|---:|:---|---:|---:|
| **WHOOP** (raw 100 Hz accel + 25 Hz PPG) | 9 | `7.5 h/d` | `0.0m` vs **`0.0m`** | `2.7 / 2.0m` | **0.0%** |
| **Hub DB Oura** (≤ 8h missing filter) | 15 | `7.2 h/d` | `3.8m` vs **`0.7m`** | `1.1 / 0.5m` | **0.0%** |
| **Circadian Multimodal Physiology** (FD/DL) | 39 | `7.0 h/d` | *(protocol schedule)* | `42.4 / 33.0m` (Sched-Wake FP `12.5m` vs `12.1m` v0.1.0) | — |

## How to run

```bash
pip install "arcasleep[xylem,tree,hub]"
hf download Arcascope/arcasleep-xylem-adult --local-dir arcasleep-xylem-adult

# With wrist accelerometer + heart rate (v0.2.0 Hybrid-5s with LightGBM convex-hull gate):
arcasleep xylem predict arcasleep-xylem-adult/hr night.csv --recording --heart-rate night_hr.csv -o night_xylem.csv

# With wrist accelerometer only (v0.1.0 nohr tier):
arcasleep xylem predict arcasleep-xylem-adult/nohr night.csv --recording -o night_xylem.csv
```

In Python:

```python
import pandas as pd
from arcasleep.predict import read_accelerometer
from arcasleep_xylem.bundle import XylemBundle, predict_recording

bundle = XylemBundle.load("arcasleep-xylem-adult/hr")
accel = read_accelerometer("night.csv")                 # (N, 4): t [s], x, y, z [g]
hr = pd.read_csv("night_hr.csv").iloc[:, :2].to_numpy() # (M, 2): t [s], bpm

epochs = predict_recording(bundle, accel, hr)
# v0.2.0 Hybrid-5s columns:
# epoch, epoch_start_s, p_wake, p_n1, p_n2, p_n3, p_rem, p_light, p_deep, stage, stage4, in_hull, p_sleep_stage1
```

## Input requirements

- **Accelerometer CSV.** Timestamp in seconds, then `x, y, z` acceleration in `g` (divide m/s² by 9.81) from a wrist-worn triaxial accelerometer (or precomputed 30-s ActiGraph-scale VM counts for count-only devices).
- **Heart rate (for `hr/` Hybrid-5s tier).** CSV of `t, bpm` on the accelerometer's clock. Binned to 5-s BPM (`bin_heart_rate(..., width_s=5.0)`) for both the 25 engineered HR features and the 64-sample/epoch 1D-CNN encoder grid (`heart_rate_grid`).
- **Missing data.** Leave gaps as gaps; never fill them with zeros or synthetic rows. Epochs with no samples are masked to `Wake` (`p_wake = 1.0`).

## Outputs

One CSV row per 30-s epoch:
- **5-stage probabilities:** `p_wake`, `p_n1`, `p_n2`, `p_n3`, `p_rem` (and 4-stage rollups `p_light = p_n1 + p_n2`, `p_deep = p_n3`).
- **Stages & gating tracks:** `stage` (`0 = wake, 1 = n1, 2 = n2, 3 = n3, 4 = rem`), `stage4` (`0 = wake, 1 = light, 2 = deep, 3 = rem`), `in_hull` (`1` inside a LightGBM convex-hull sleep window, `0` outside), and `p_sleep_stage1` (raw Stage-1 LightGBM probability).

## Limitations

- **Not a medical device.** Intended for research estimates of sleep/wake and sleep stages in adults; do not use for clinical diagnosis or screening of sleep disorders.
- **Raw N1 argmax recall is low on wrist cohorts.** Although Light-only N1-vs-N2 ranking is strong (`0.846–0.858` AUROC on SleepAccel / Wearanize+), unweighted 5-class argmax rarely calls N1 (`1.1–1.6%` F1 on wrist cohorts vs `21.9–24.3%` on MESA); for 4-stage reporting, use `stage4` (`Light = N1 + N2`).
- **Deep (N3) duration shows proportional bias.** Consistent with consumer sleep trackers in Topalidis et al. (2026), per-night Deep sleep duration still exhibits negative proportional-bias slopes (`−0.72` to `−0.91`); report Deep/REM durations primarily as cohort summaries or within-person trends.
- **Accel-only 24h shift-worker recordings (SENSE):** When HR is completely absent, prefer the dedicated accel-only `nohr/` tier (`SW κ = 0.750–0.783`) over `Hybrid-5s` with missing HR (`SW κ = 0.694–0.724`).

## Training data

The released v0.2.0 `Hybrid-5s` ensemble is trained on all six cohorts (`1,425` training nights + `93` wrist validation nights):

- **[MESA](https://sleepdata.org/datasets/mesa)**: `892` QC-passed adult nights (Actiwatch 30-s counts scaled by `9.916` to ActiGraph VM scale + ECG-derived 5-s BPM).
- **BIDSleep**: `253` nights (triaxial accel + HR).
- **Weaver _et al._** ([PubMed 40676371](https://pubmed.ncbi.nlm.nih.gov/40676371/)): `238` unique nights with HR across wrist devices.
- **Wearanize+**: `92` adult nights (Empatica E4, manual PSG scoring).
- **[SleepAccel](https://pubmed.ncbi.nlm.nih.gov/31579900/)**: `30` adult nights (Apple Watch).
- **AAUWSS**: `13` adult nights (Empatica E4).

## References & Provenance

- **IHR Encoder Architecture:** Sridhar, N., Shoeb, A., Stephens, P., Kharbouch, A., Shimol, D. B., Burkart, J., Ghoreyshi, A., & Myers, L. (2020). *Deep learning for automated sleep staging using instantaneous heart rate.* **npj Digital Medicine**, 3:106. https://doi.org/10.1038/s41746-020-0291-x
- **Consumer Sleep Tracker Benchmark:** Topalidis, P. I., Kogler, L. J., Mitterer, C., Hinterberger, A., Baron, S., ter Horst, R., & Schabus, M. (2026). *Beyond the Hype? A Standardised Real-World Evaluation of Consumer Sleep Trackers (CST) in Extracting Sleep.* **Sleep**, zsag327. https://doi.org/10.1093/sleep/zsag327
- **Code:** [Arcascope/sleep-models](https://github.com/Arcascope/sleep-models) (`arcasleep_xylem`: `ihr_encoder.py`, `gate.py`, `bundle.py`, `training.py`).
- **Stage 1:** 3-seed LightGBM binary (`M_sw`) + 24h hysteresis gate + padded convex-hull windowing (`max_merge_gap_epochs = 240`, `pad_epochs = 60`, `min_window_epochs = 30`).
- **Stage 2:** 3-seed 5-stage `HybridTCN` (`d_model = 64`, `k = 7`, `dilations = [1, 2, 4, 8, 16, 32, 64, 128]`, 40 epochs, cosine-warmup AdamW `lr = 1e-3`, `wd = 1e-4`, Gaussian feature noise `0.1`, early-stopped on wrist val `κ₅`).
- Verify downloads with `sha256sum -c checksums.sha256`.
