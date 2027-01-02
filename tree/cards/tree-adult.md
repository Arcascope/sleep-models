---
license: mit
tags:
- sleep-staging
- actigraphy
- accelerometer
- gradient-boosted-trees
- time-series
---

# Arcascope/{repo} · {version}

**Sleep stages from {title_inputs}, scored by a small gradient-boosted tree.**

| | |
|:---|:---|
| **Predicts** | `wake`, `light`, `deep`, `rem` per 30-s epoch |
| **For** | Adults |
| **Input** | Timestamped wrist accelerometer (x, y, z in g){hr_short} |
| **Wearanize+, held out** | {glance_w} |
| **SleepAccel, held out** | {glance_s} |
| **Cost** | {size_kb} KB model; a 24-hour recording is scored in about 1 s on one CPU core |

## What this model is

- A forest of {n_trees} decision trees ({rounds} boosting rounds, depth ≤ 6) with integer thresholds and 8-bit leaves. The same model format runs on Garmin watches, so it can score continuously on the wrist.
- Each epoch is scored from the 120 minutes of data before it and the 45 minutes after it. An epoch's stage is final 45 minutes after the epoch ends.
- The {n_features} inputs are computed from the accelerometer the way Garmin's enhanced actigraphy reports motion on the CIRQA band: wrist jerk, and the energy, time above 10 mg, zero crossings and share of still 5-s intervals of a 0.25–2.5 Hz band-pass filter applied before and after taking the magnitude, with their ratio. From raw accelerometer data the package computes these itself.
- The companion model [`Arcascope/{other}`](https://huggingface.co/Arcascope/{other}) uses {other_inputs}.

## Which inputs the trees use

![Share of splits and of split gain by input family (a), and how the gain of the four highest-gain families divides between the epoch itself and the windows before and after it (b)](assets/feature_importance.png)

The forest grows one tree per stage in every boosting round: wake trees, light trees, deep trees and REM trees. In (a), each pair of bars shows one set of trees. "Splits" is the share of decision nodes that test an input of that family. "Gain" is the share of the training loss those splits removed. Each bar sums to 100%.

{importance}

- Inputs within a family are strongly correlated: a tree can split on one where it would otherwise split on another. Shares are not a ranking of which inputs the model needs; leaving out a family has not been tested.
- "Other accelerometer" is the share of still 5-s intervals, zero crossings and the before/after energy ratio.{hr_groups} The windows before an epoch reach up to 120 minutes back, and the windows after it up to 45 minutes ahead.

<details>
<summary>Shares by family (%)</summary>

{importance_table}

</details>

## Why use it

- **Continuous use at very low compute and memory cost.** The model is {size_kb} KB, scores a day of data in about a second on a laptop CPU and needs only 2 h 45 min of recent data in memory. It suits long multi-day recordings and on-device scoring.
- **Sleep/wake agreement at the level of a second human scorer on a held-out cohort.** On Wearanize+, scored by models trained without it, sleep/wake κ against either scorer is not significantly different from scorer 2's κ against scorer 1 (table below).
- **Recordings do not need to be cut to the night.** The model was trained both on nights with real daytime wake around them and on nights cut at lights out, so either kind of recording can be scored as it is.

## How to run

```bash
pip install "arcasleep[tree,hub]"
hf download Arcascope/{repo} --local-dir {repo}
arcasleep tree predict {repo}/arcasleep_tree.safetensors night.csv --recording{hr_flag} -o night_tree.csv
```

In Python:

```python
from arcasleep.predict import read_accelerometer
from arcasleep_tree import recording, tree

model = tree.load("{repo}/arcasleep_tree.safetensors")
epochs = recording.predict(model, read_accelerometer("night.csv"))
```

## Input requirements

- **Columns.** Timestamp in seconds, then x, y, z acceleration in g (for m/s² or milli-g, pass `--g 9.81` or `--g 1000`), from a wrist-worn triaxial accelerometer. Milliseconds and microseconds are detected, or set with `--time-unit`.
- **Sampling rate.** The recording is placed on a 25 Hz grid from its own timestamps; irregular sampling is fine. Evaluated on Empatica E4 (32 Hz) and Apple Watch recordings.
- **Missing data.** Leave gaps as gaps; never fill them with zeros or synthetic rows.
- **Recording edges.** Inputs whose 120-minute or 45-minute window runs past the start or end of the recording are left missing, as in training.
{hr_input}
## Outputs

One CSV row per 30-s epoch from the first sample: `epoch`, `epoch_start_s` (seconds on the input clock), `p_wake`, `p_light`, `p_deep`, `p_rem` and `stage`.

- `stage` is the stage with the largest log probability after the stage offsets ({offsets}; wake 0). The offsets make the stage shares of held-out training nights match their PSG shares.
- The four probabilities are the forest's own, without the offsets.

## Performance

**Wearanize+** (90 adult nights, Empatica E4, each night scored by two independent human scorers). Every number comes from models trained without any Wearanize+ night (Weaver, SleepAccel and AAUWSS only).

{wplus}

- Model − second scorer is the model's sleep/wake κ against that scorer minus scorer 2's κ against scorer 1 on the same epochs, with a 95% participant-bootstrap interval. An interval that includes 0 means the difference is not significant.
- Scorer 2 calls much more wake than scorer 1, so wake specificity against scorer 2 is lower for any model; scorer 1's wake specificity against scorer 2 is 51%.
- Scorer 2's epochs are moved one epoch (30 s) to line up with scorer 1; this is the shift at which the two scorers agree most.

**SleepAccel** (30 adult nights, Apple Watch). Every number comes from models trained without any SleepAccel night (Weaver, Wearanize+ and AAUWSS only).

{sleepaccel}

How these were computed: per-night κ, sensitivity, specificity and sleep F1 (sleep as the positive class), averaged over three training seeds, then over nights; 95% participant-bootstrap intervals. "Continuous" adds real daytime wake recorded on other wrists before and after the night, as a continuous recording has. The released model (seed 0) is trained on all four cohorts.

## Limitations

- **Sleep/wake is the primary task.** 4-stage κ is far below the agreement between two human scorers (0.73 on Wearanize+). Report deep sleep and REM as cohort means, not per night.
- **About one wake epoch in five is called sleep** against scorer 1 on Wearanize+ (wake specificity {w_spec1}).
- **The Wearanize+ result is a held-out cohort and held-out scorers, not a held-out device.** AAUWSS, also recorded with an Empatica E4, is in training.
- **Only PSG nights are evaluated.** Daytime sleep and naps in multi-day recordings have not been compared against a reference.
- **Device features.** Inputs are computed from raw accelerometer data. Logs from a device that computes enhanced actigraphy itself have not been evaluated with this model.

## Training data

- **Weaver _et al_** ([PubMed 40676371](https://pubmed.ncbi.nlm.nih.gov/40676371/)): 609 recordings from 237 children, each night recorded by up to four wrist devices (ActiGraph, Apple Watch, Fitbit and Garmin). 25 Fitbit recordings whose timestamps do not line up with the PSG are left out.
- **[SleepAccel](https://pubmed.ncbi.nlm.nih.gov/31579900/)**: 30 nights from healthy adults, Apple Watch.
- **Wearanize+**: 92 nights from adults, Empatica E4.
- **AAUWSS**: 13 healthy adults aged 22–71, one lab night each, Empatica E4. Each night is weighted 92/13, so AAUWSS counts as much as Wearanize+.
- Every training night is used twice at half weight: once with real daytime wake recorded on volunteers' wrists placed 4 hours before and 45 minutes after it, and once as recorded, with windows that run past its edges missing.

## Provenance

- Code: [Arcascope/sleep-models](https://github.com/Arcascope/sleep-models) commit `{commit}`.
- LightGBM multiclass, learning rate 0.1, depth 6, 64 leaves, feature fraction 0.8, 15 bins per feature, early stopping on 15% of training participants (at most 130 rounds).
- Check a download with `sha256sum -c checksums.sha256`.
