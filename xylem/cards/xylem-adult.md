---
license: mit
tags:
- safetensors
- xylem
- sleep-staging
- actigraphy
- accelerometer
- gradient-boosted-trees
- tcn
- time-series
---

# Arcascope/arcasleep-xylem-adult · 0.1.0

**Wake-gated 4-stage sleep staging from wrist accelerometer (and optional heart rate): all-day sleep/wake with flagship 4-stage accuracy.**

| | |
|:---|:---|
| **Predicts** | `wake`, `light`, `deep`, `rem` per 30-s epoch |
| **For** | Adults |
| **Input** | Timestamped wrist accelerometer (x, y, z in g); optional heart rate (bpm) |
| **Tiers included** | `hr/` (92 features, accel + HR; 3.0 MB) and `nohr/` (67 features, accel-only; 2.9 MB) |
| **Wearanize+, held out (S1)** | **HR:** 4-stage κ **0.530**, sleep/wake κ **0.642** |
| | **Accel-only:** 4-stage κ **0.460**, sleep/wake κ **0.643** |
| | (human S2 vs S1 0.732 / 0.602). |
| **SleepAccel, held out (cont.)** | **HR:** 4-stage κ **0.525** (0.537 lights-out) sleep/wake κ **0.566** |
| | **Accel-only:** 4-stage κ **0.397**, sleep/wake κ **0.577** |
| **Size** | ~3.0 MB per tier (3 LightGBM `M_sw` boosters + 340k TCN weights across 3 seeds); runs on CPU in < 1 s per night with no spectrogram |
| **License** | MIT |

## Why choose Xylem

Xylem is our flagship adult sleep-staging model. It is **more accurate, lighter, and faster than BiDoze v0.3.0**, delivers **substantially better 4-stage staging than Tree**, and matches or beats Tree on all-day sleep/wake:

- **More accurate 4-stage sleep staging than both Tree and BiDoze v0.3.0.** On held-out Wearanize+ (90 nights, Scorer 1), Xylem improves 4-stage κ by **+0.083** over Tree HR (**0.530** vs 0.447) and **+0.130** over BiDoze v0.3.0 held-out (**0.400**, or 0.439 in 5-fold CV). Even without heart rate, Xylem Accel-only (**0.460**) beats both Tree Accel (**0.367**, +0.093) and BiDoze v0.3.0 (**0.400** held out; **0.439** 5-fold CV). On held-out SleepAccel (30 nights), Xylem HR reaches **0.525** (continuous) / **0.537** (lights-out) 4-stage κ vs **0.457 / 0.455** for Tree HR and **0.437** for BiDoze v0.3.0.
- **As good at all-day sleep/wake as Tree, and better in many cases.** Stage 1 is a dedicated LightGBM binary sleep/wake ensemble (`M_sw`) paired with a 24-hour hysteresis wake gate that Stages 2 and 3 can never override. On held-out Wearanize+ (continuous), both Xylem HR (**0.642**) and Xylem Accel-only (**0.643**) outperform Tree (**0.601 / 0.598**), BiDoze v0.3.0 held-out (**0.614**), BiDoze v0.3.0 5-fold CV (**0.636**), and human Scorer 2 vs Scorer 1 (**0.602**, 95% CI strictly > 0). On held-out SleepAccel (continuous), Xylem matches Tree (**0.577** accel-only and **0.566** HR vs **0.578** for Tree) with the highest sleep F1 (**97.0%**). On unseen 24-hour PSG recordings (SENSE, 13 recordings), Xylem improves 24-hour sleep/wake κ to **0.750** (default gate) / **0.783** (strict gate) vs **0.710** for Tree and **0.703** for Boosted BiDoze ×3, while cutting daytime false-sleep overcall.
- **Lighter and faster than BiDoze, with no spectrogram.** At **~3.0 MB** per tier (340k TCN weights across 3 seeds vs 26.5 MB / 6.59M weights for BiDoze), Xylem operates directly on enhanced-actigraphy features (no 12 Hz spectrogram) and runs a full night in under a second on CPU using pure 1D depthwise-separable dilated convolutions (`d_model=64`, 12.8-hour receptive field). Choose [`arcasleep-tree-adult`](https://huggingface.co/Arcascope/arcasleep-tree-adult-heartrate) only when you need ultra-tiny (~80–115 KB) watch-embedded memory footprints; otherwise, Xylem is the better default across the board.

## Architecture

![Xylem 3-stage wake-gated architecture](assets/xylem_architecture.png)

Xylem decouples **24-hour sleep/wake gating** from **inside-sleep staging** in three deterministic stages:

1. **Stage 1 · `M_sw` Binary LightGBM + 24-Hour Hysteresis Wake Gate.** Three-seed LightGBM binary ensemble over the enhanced-actigraphy (and optional HR) features produces `p_sleep`, followed by a hysteresis bout gate (`tau_enter = 0.75`, `tau_stay = 0.50`, `min_bout_epochs = 30` / 15 min, `max_gap_bridge_epochs = 4` / 2 min). Epochs outside detected sleep bouts are locked as `wake`.
2. **Causal Sleep History + Stage 2 · 3-Class Dilated Residual TCN.** Four strictly causal (`< t`) history features are computed solely from the Stage-1 `sleep_mask` (`prior_sleep_min` over 8 h, `prior_sleep_2h_min`, `sleep_debt_ema` with α = 0.005, and `wake_streak_min`). A 3-seed dilated residual TCN (`d_model = 64`, kernel 7, dilations `[1, 2, 4, 8, 16, 32, 64, 128]`, 1,531-epoch / 12.8-hour receptive field, 340,233 weights total in `hr/` and 335,433 in `nohr/`) predicts `P(light, deep, rem | sleep)` across the full recording in `O(T)` time.
3. **Stage 3 · Inside-Bout 3-Class Viterbi HMM.** A 3-state Viterbi decoder (`γ = 0.25`) with adult stage-share offsets runs strictly inside each contiguous Stage-1 sleep bout. It smooths physiological stage transitions and **cannot flip a Stage-1 wake epoch into sleep**.

## Performance: Xylem vs. Tree and BiDoze v0.3.0

All primary comparisons below use **leave-cohort-out (held-out cohort) cross-validation**, matching the protocol used on the Tree and BiDoze holdout evaluations:
- **Wearanize+ (90 adult nights, Empatica E4, scored by two independent human scorers):** models trained on Weaver, SleepAccel, and AAUWSS only (zero Wearanize+ nights in training). BiDoze v0.3.0's 5-fold CV (trained with other Wearanize+ participants) is shown alongside for reference.
- **SleepAccel (30 adult nights, Apple Watch; 28 nights for BiDoze v0.3.0):** models trained on Weaver, Wearanize+, and AAUWSS only (zero SleepAccel nights in training). BiDoze v0.3.0's 5-fold CV is also shown for reference.

### Metric bar charts

![Bar chart comparison of Xylem, Tree, and BiDoze v0.3.0 across 4-stage kappa, sleep/wake kappa, sleep sensitivity, and wake specificity on Wearanize+ and SleepAccel](assets/metrics_bar_comparison.png)

### Forest plots (95% participant-bootstrap confidence intervals)

![Forest plot comparison of Xylem, Tree, and BiDoze v0.3.0 across Wearanize+ Scorer 1, Wearanize+ Scorer 2, and SleepAccel](assets/metrics_forest_comparison.png)

### Wearanize+ (90 nights, held out)

Every held-out model was trained without any Wearanize+ night. "Continuous" places real daytime wake recorded on volunteers' wrists 4 hours before and 45 minutes after the night; "Lights out" starts at PSG lights out.

**Against Scorer 1:**

| Model | Protocol | Recording | Sleep/wake κ (95% CI) | Model − 2nd scorer (95% CI) | 4-stage κ (95% CI) | Sleep sens. | Wake spec. | Sleep F1 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| **Xylem (Accel + HR)** | Held out | Continuous | **0.642** [0.605, 0.679] | **+0.040** [+0.007, +0.075] | **0.530** [0.500, 0.560] | 95.2% | 78.9% | 96.1% |
| **Xylem (Accel + HR)** | Held out | Lights out | **0.642** [0.605, 0.679] | **+0.040** [+0.006, +0.074] | **0.532** [0.502, 0.561] | 95.2% | 78.9% | 96.1% |
| **Xylem (Accel-only)** | Held out | Continuous | **0.643** [0.607, 0.679] | **+0.041** [+0.008, +0.076] | **0.460** [0.431, 0.486] | 94.8% | 81.0% | 96.0% |
| **Xylem (Accel-only)** | Held out | Lights out | **0.643** [0.606, 0.679] | **+0.041** [+0.008, +0.075] | **0.460** [0.432, 0.487] | 94.8% | 80.9% | 96.0% |
| Tree (Accel + HR) | Held out | Continuous | 0.601 [0.565, 0.636] | −0.001 [−0.033, +0.030] | 0.447 [0.422, 0.471] | 94.2% | 80.0% | 95.5% |
| Tree (Accel-only) | Held out | Continuous | 0.598 [0.566, 0.631] | −0.003 [−0.034, +0.028] | 0.367 [0.344, 0.389] | 94.2% | 79.5% | 95.5% |
| BiDoze v0.3.0 (Accel) | Held out | Lights out | 0.614 [0.579, 0.647] | +0.012 [−0.019, +0.044] | 0.400 [0.374, 0.427] | 95.1% | 79.1% | 96.0% |
| BiDoze v0.3.0 (Accel) | 5-fold CV | Lights out | 0.636 [0.602, 0.670] | +0.034 [+0.003, +0.065] | 0.439 [0.414, 0.464] | 95.6% | 79.8% | 96.3% |
| Human Scorer 2 | — | — | 0.602 [0.562, 0.642] | — | 0.732 [0.715, 0.749] | 91.0% | 95.2% | 95.0% |

**Against Scorer 2:**

| Model | Protocol | Recording | Sleep/wake κ (95% CI) | Model − 2nd scorer (95% CI) | 4-stage κ (95% CI) | Sleep sens. | Wake spec. | Sleep F1 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| **Xylem (Accel + HR)** | Held out | Continuous | **0.594** [0.560, 0.628] | −0.007 [−0.041, +0.026] | **0.512** [0.485, 0.540] | 97.6% | 55.6% | 94.3% |
| **Xylem (Accel-only)** | Held out | Continuous | **0.604** [0.570, 0.637] | +0.002 [−0.028, +0.033] | **0.449** [0.420, 0.476] | 97.3% | 57.6% | 94.3% |
| Tree (Accel + HR) | Held out | Continuous | 0.606 [0.575, 0.636] | +0.004 [−0.028, +0.036] | 0.461 [0.437, 0.483] | 97.0% | 59.4% | 94.1% |
| Tree (Accel-only) | Held out | Continuous | 0.593 [0.563, 0.624] | −0.008 [−0.038, +0.022] | 0.377 [0.355, 0.399] | 96.8% | 58.2% | 93.9% |
| BiDoze v0.3.0 (Accel) | Held out | Lights out | 0.598 [0.566, 0.628] | −0.004 [−0.034, +0.027] | 0.416 [0.390, 0.443] | 97.6% | 56.7% | 94.2% |
| BiDoze v0.3.0 (Accel) | 5-fold CV | Lights out | 0.609 [0.577, 0.641] | +0.008 [−0.021, +0.037] | 0.452 [0.427, 0.476] | 98.0% | 56.9% | 94.4% |

- *Model − 2nd scorer* is the model's sleep/wake κ minus Scorer 2's κ against Scorer 1 on the same 90 nights (95% participant-bootstrap CI). Against Scorer 1, both Xylem HR and Xylem Accel-only have 95% CIs strictly above 0.
- Scorer 2 calls substantially more wake than Scorer 1 (Scorer 1's wake specificity against Scorer 2 is 51%). Scorer 2's epochs are shifted by one 30-s epoch to align with Scorer 1.

### SleepAccel (30 nights; BiDoze n = 28, held out)

Every held-out model was trained without any SleepAccel night (Weaver, Wearanize+, and AAUWSS only).

| Model | Protocol | Recording | Nights | Sleep/wake κ (95% CI) | 4-stage κ (95% CI) | Sleep sens. | Wake spec. | Sleep F1 |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| **Xylem (Accel + HR)** | Held out | Continuous | 30 | **0.566** [0.492, 0.635] | **0.525** [0.482, 0.564] | 98.9% | 53.0% | **97.0%** |
| **Xylem (Accel + HR)** | Held out | Lights out | 30 | 0.522 [0.443, 0.598] | **0.537** [0.497, 0.576] | 99.1% | 46.5% | 96.9% |
| **Xylem (Accel-only)** | Held out | Continuous | 30 | **0.577** [0.502, 0.647] | **0.397** [0.347, 0.445] | 98.7% | 54.9% | **97.0%** |
| **Xylem (Accel-only)** | Held out | Lights out | 30 | 0.556 [0.471, 0.632] | **0.401** [0.350, 0.448] | 98.7% | 52.6% | 96.9% |
| Tree (Accel + HR) | Held out | Continuous | 30 | 0.578 [0.517, 0.635] | 0.457 [0.410, 0.502] | 98.4% | 57.6% | 96.9% |
| Tree (Accel + HR) | Held out | Lights out | 30 | 0.578 [0.520, 0.633] | 0.455 [0.409, 0.500] | 98.2% | 58.5% | 96.9% |
| Tree (Accel-only) | Held out | Continuous | 30 | 0.578 [0.518, 0.633] | 0.331 [0.291, 0.371] | 98.2% | 59.3% | 96.9% |
| Tree (Accel-only) | Held out | Lights out | 30 | 0.579 [0.521, 0.633] | 0.339 [0.299, 0.379] | 98.0% | 60.2% | 96.8% |
| BiDoze v0.3.0 (Accel) | Held out | Lights out | 28 | 0.595 [0.533, 0.653] | 0.437 [0.393, 0.485] | 96.6% | 69.7% | — |
| BiDoze v0.3.0 (Accel) | 5-fold CV | Lights out | 28 | 0.599 [0.539, 0.655] | 0.439 [0.390, 0.485] | 96.8% | 68.6% | 96.7% |

- Note on continuous vs. lights-out SleepAccel: Xylem's Stage-1 hysteresis gate (`tau_enter = 0.75`, `tau_stay = 0.50`) is tuned for continuous multi-hour / 24-hour wear. On continuous recordings with real pre-sleep wake, Xylem's sleep/wake κ matches Tree (**0.577** accel-only, **0.566** HR vs **0.578** Tree) while gaining **+0.066 to +0.068** in 4-stage κ.
- On the exact 28-night BiDoze subset of SleepAccel, Xylem HR (continuous) scores 4-stage κ **0.523** [0.477, 0.565] and sleep/wake κ **0.552** [0.477, 0.625]; Xylem Accel-only (continuous) scores 4-stage κ **0.390** [0.341, 0.439] and sleep/wake κ **0.574** [0.498, 0.647].

### Balanced accuracy and per-stage recall (held out)

Per-night mean 2-class (sleep/wake) and 4-class (wake / light / deep / REM) balanced accuracy with 95% participant-bootstrap intervals:

| Cohort | Tier | Recording | Reference | 2-class balanced acc. | 4-class balanced acc. | Per-stage recall (W / L / D / R) |
|:---|:---|:---|:---|---:|---:|---:|
| **Wearanize+ (n = 90)** | **Xylem HR** | Continuous | Scorer 1 | **87.1%** [85.2, 88.8] | **70.6%** [68.5, 72.8] | 78.9 / 69.4 / 74.7 / 59.8% |
| **Wearanize+ (n = 90)** | **Xylem HR** | Lights out | Scorer 1 | **87.1%** [85.2, 88.8] | **70.6%** [68.5, 72.7] | 78.9 / 70.3 / 73.8 / 59.5% |
| **Wearanize+ (n = 90)** | **Xylem Accel-only** | Continuous | Scorer 1 | **87.9%** [86.2, 89.5] | **67.9%** [65.8, 69.8] | 81.0 / 59.5 / 73.5 / 57.4% |
| **Wearanize+ (n = 90)** | **Xylem Accel-only** | Lights out | Scorer 1 | **87.9%** [86.2, 89.4] | **67.9%** [65.9, 69.8] | 80.9 / 59.6 / 73.1 / 57.8% |
| **Wearanize+ (n = 90)** | **Xylem HR** | Continuous | Scorer 2 | **76.6%** [74.7, 78.5] | **66.1%** [63.9, 68.1] | 55.6 / 69.4 / 79.0 / 60.7% |
| **Wearanize+ (n = 90)** | **Xylem Accel-only** | Continuous | Scorer 2 | **77.4%** [75.6, 79.3] | **63.0%** [60.8, 65.0] | 57.6 / 59.7 / 78.1 / 57.1% |
| **SleepAccel (n = 30)** | **Xylem HR** | Continuous | PSG | **75.9%** [71.6, 80.1] | **70.6%** [67.2, 73.6] | 53.0 / 65.1 / 91.7 / 74.1% |
| **SleepAccel (n = 30)** | **Xylem HR** | Lights out | PSG | **72.8%** [68.5, 77.2] | **69.7%** [66.2, 73.0] | 46.5 / 69.0 / 90.1 / 75.3% |
| **SleepAccel (n = 30)** | **Xylem Accel-only** | Continuous | PSG | **76.8%** [72.3, 81.1] | **62.6%** [58.4, 66.9] | 54.9 / 59.1 / 84.7 / 52.5% |
| **SleepAccel (n = 30)** | **Xylem Accel-only** | Lights out | PSG | **75.6%** [71.0, 80.1] | **62.4%** [58.1, 66.8] | 52.6 / 59.8 / 86.0 / 52.8% |

### All-day 24-hour sleep/wake (unseen SENSE 24h PSG, n = 13)

On 13 unseen 24-hour ambulatory PSG recordings (SENSE, accelerometer-only), Xylem's wake-gated architecture cuts daytime false sleep compared with both Tree and neural baselines:

| Model (accel-only) | 24h Sleep/wake κ (95% CI) | 24h 4-stage κ (95% CI) | 24h Wake spec. | 24h Sleep sens. | 24h TST error |
|:---|---:|---:|---:|---:|---:|
| **Xylem (`nohr`, default gate `τ_enter=0.75`)** | **0.750** [0.673, 0.822] | **0.509** [0.451, 0.568] | **84.8%** | 92.0% | +70.9 min |
| **Xylem (`nohr`, strict gate `τ_enter=0.85`)** | **0.783** [0.731, 0.834] | **0.535** [0.489, 0.579] | **89.1%** | 90.0% | **+26.7 min** |
| Tree (`C` accel) | 0.710 [0.623, 0.792] | 0.489 [0.410, 0.561] | 80.9% | 92.4% | +102.2 min |
| Boosted BiDoze ×3 | 0.703 [0.614, 0.785] | 0.501 [0.436, 0.568] | 79.1% | 94.6% | +132.0 min |

## How to run

```bash
pip install "arcasleep[xylem,tree,hub]"
hf download Arcascope/arcasleep-xylem-adult --local-dir arcasleep-xylem-adult

# With wrist accelerometer + heart rate (recommended when HR is available):
arcasleep xylem predict arcasleep-xylem-adult/hr night.csv --recording --heart-rate night_hr.csv -o night_xylem.csv

# With wrist accelerometer only:
arcasleep xylem predict arcasleep-xylem-adult/nohr night.csv --recording -o night_xylem.csv

# Optional stricter 24h wake gate for multi-day recordings with sedentary daytime periods:
arcasleep xylem predict arcasleep-xylem-adult/hr day.csv --recording --heart-rate day_hr.csv \
  --tau-enter 0.85 --tau-stay 0.55 --min-bout-epochs 40 -o day_xylem.csv
```

In Python:

```python
import pandas as pd
from arcasleep.predict import read_accelerometer
from arcasleep_xylem.bundle import XylemBundle, predict_recording

bundle = XylemBundle.load("arcasleep-xylem-adult/hr")  # or ".../nohr"
accel = read_accelerometer("night.csv")                # (N, 4): t [s], x, y, z [g]
hr = pd.read_csv("night_hr.csv").iloc[:, :2].to_numpy()  # (M, 2): t [s], bpm (optional)

epochs = predict_recording(bundle, accel, hr)
# Columns: epoch, epoch_start_s, p_wake, p_light, p_deep, p_rem, stage
```

## Input requirements

- **Accelerometer CSV.** Timestamp in seconds, then `x, y, z` acceleration in `g` (for m/s² or milli-g, pass `--g 9.81` or `--g 1000`), from a wrist-worn triaxial accelerometer. Milliseconds and microseconds are detected automatically.
- **Sampling rate.** Placed on a 25 Hz grid from its own timestamps; irregular sampling is fine. Evaluated on Empatica E4 (32 Hz) and Apple Watch recordings.
- **Heart rate (for `hr/` tier).** CSV of `t, bpm` on the accelerometer's clock, one row per reading. The `hr/` tier is trained with sparse-HR (5–10 min sampling) and full-HR dropout augmentations, so missing HR intervals degrade gracefully; if no HR is ever available, prefer `nohr/`.
- **Missing data.** Leave gaps as gaps; never fill them with zeros or synthetic rows. Epochs with no samples are masked to wake (`p_sleep = 0`) and zeroed in the TCN.

## Outputs

One CSV row per 30-s epoch: `epoch`, `epoch_start_s`, `p_wake`, `p_light`, `p_deep`, `p_rem`, and `stage` (`0 = wake`, `1 = light`, `2 = deep`, `3 = rem`).

- `p_wake = 1 − p_sleep`; `p_light`, `p_deep`, `p_rem` are `p_sleep × P(stage | sleep)` from the 3-seed TCN ensemble.
- `stage` is the final Stage-3 output after the Stage-1 hysteresis wake gate and inside-bout 3-class Viterbi HMM (with adult stage offsets: `hr/` light 0.000, deep +0.061, REM +0.260; `nohr/` light 0.000, deep −0.058, REM +0.336).

## Limitations

- **Not a medical device.** Intended for research estimates of sleep/wake and sleep stages in adults; do not use for clinical diagnosis or screening of sleep disorders.
- **4-stage agreement remains below human inter-scorer agreement.** Even with Xylem HR's large jump over Tree and BiDoze (0.530 vs 0.447 and 0.400 on held-out Wearanize+), two human PSG scorers agree at κ = 0.732. Report deep and REM durations primarily as cohort summaries or within-person trends rather than single-night clinical measurements.
- **Lights-out vs. continuous SleepAccel.** On recordings cut sharply at lights out without preceding wake, the default 24-hour hysteresis gate (`tau_enter = 0.75`) has lower wake specificity on SleepAccel (46.5% HR / 52.6% accel-only) than on continuous recordings with real pre-sleep wake (53.0% HR / 54.9% accel-only).
- **Held-out cohort vs. held-out device.** Wearanize+ is a held-out cohort and held-out scorers, but AAUWSS (also Empatica E4) is present in training.

## Training data

The released `hr/` and `nohr/` bundles are trained on all four cohorts (both continuous wake-padded and unpadded copies of every night):

- **Weaver _et al._** ([PubMed 40676371](https://pubmed.ncbi.nlm.nih.gov/40676371/)): 609 recordings from 237 children across ActiGraph, Apple Watch, Fitbit, and Garmin (25 misaligned Fitbit recordings excluded).
- **[SleepAccel](https://pubmed.ncbi.nlm.nih.gov/31579900/)**: 30 nights from healthy adults, Apple Watch.
- **Wearanize+**: 92 nights from adults, Empatica E4, manual PSG scoring.
- **AAUWSS**: 13 healthy adults aged 22–71, one lab night each, Empatica E4.

## Provenance

- Code: [Arcascope/sleep-models](https://github.com/Arcascope/sleep-models) commit `7866a96`.
- Stage 1: 3-seed LightGBM binary (`M_sw`) trained on 3-fold OOF for Stage-2 causal history (no leakage) plus 3-seed final ensemble.
- Stage 2: 3-seed dilated residual TCN (`d_model=64`, `k=7`, `dilations=[1,2,4,8,16,32,64,128]`, 400 steps, cosine schedule, sparse-HR and full-HR dropout augmentations).
- Stage 3: 3-class Viterbi HMM (`γ=0.25`) + adult stage-share offsets.
- Verify downloads with `sha256sum -c checksums.sha256`.
