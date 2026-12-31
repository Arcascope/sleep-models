"""Unit and end-to-end tests for arcasleep_xylem."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from arcasleep_xylem.augment import (
    AugmentConfig,
    apply_sparse_hr_augmentation,
    identify_hr_indices,
    splice_wake_block,
)
from arcasleep_xylem.bundle import XylemBundle, predict_table, resolve_tier
from arcasleep_xylem.evaluate import (
    compute_rolling_trajectories,
    score_psg_recording,
    score_zero_nap_day,
)
from arcasleep_xylem.gate import GateConfig, apply_hysteresis_gate
from arcasleep_xylem.history import compute_causal_history
from arcasleep_xylem.hmm import SleepHMM, decode_inside_bouts
from arcasleep_xylem.tcn import (
    TCNConfig,
    init_tcn,
    load_tcn_safetensors,
    predict_tcn_probs,
    save_tcn_safetensors,
)
from arcasleep_xylem.training import TrainConfig, covering_window_starts, train_xylem


def test_causal_history_strict_causality():
    calls = np.array([0, 0, 1, 1, 1, 0, 0, 1], dtype=np.int8)
    h1 = compute_causal_history(calls)
    # Flipping future epochs (indices >= 4) must not change history at indices <= 4.
    calls_mod = calls.copy()
    calls_mod[4:] = 1 - calls_mod[4:]
    h2 = compute_causal_history(calls_mod)

    for col in ("prior_sleep_min", "prior_sleep_2h_min", "sleep_debt_ema"):
        np.testing.assert_allclose(h1[col][:5], h2[col][:5])
    # wake_streak_min is NaN before the first sleep call (indices 0, 1, 2).
    assert np.isnan(h1["wake_streak_min"][0])
    assert np.isnan(h1["wake_streak_min"][1])
    assert np.isnan(h1["wake_streak_min"][2])
    assert h1["wake_streak_min"][3] == 0.0
    assert h1["wake_streak_min"][6] == 0.5


def test_hysteresis_gate_kills_short_daytime_blips_and_keeps_main_bout():
    # 200 epochs wake with a 6-epoch (3 min) daytime desk blip, then 60-epoch sleep bout.
    p = np.full(300, 0.1, dtype=np.float64)
    p[50:56] = 0.85  # short daytime blip (< 20 epochs)
    p[150:210] = 0.85  # main nocturnal sleep bout (30 min)
    p[148:150] = 0.55  # ramp-up above tau_stay

    cfg = GateConfig(mode="hysteresis", tau_enter=0.65, tau_stay=0.45, min_bout_epochs=20)
    mask = apply_hysteresis_gate(p, cfg)

    assert mask[50:56].sum() == 0, "short daytime blip must be suppressed"
    assert mask[148:210].sum() == 62, "main bout + ramp-up above tau_stay must be preserved"


def test_two_regime_gate_blocks_daytime_allows_nocturnal_reentry():
    p = np.full(400, 0.1, dtype=np.float64)
    # Daytime moderate false-nap (15 epochs, peak 0.72 < tau_enter=0.85) -> MUST BE BLOCKED.
    p[40:55] = 0.72
    # Main sleep bout (50 epochs, peak 0.92 >= 0.85, len >= 40) -> ACCEPTED.
    p[150:200] = 0.92
    # Nocturnal fragmented re-entry 20 epochs later (12 epochs, peak 0.70 >= tau_reenter=0.60) -> ACCEPTED.
    p[220:232] = 0.70

    cfg = GateConfig(
        mode="two_regime",
        tau_enter=0.85,
        tau_stay=0.50,
        min_bout_epochs=40,
        tau_reenter=0.60,
        min_bout_reenter_epochs=10,
        reenter_lookback_epochs=240,
    )
    mask = apply_hysteresis_gate(p, cfg)
    assert mask[40:55].sum() == 0, "daytime fresh bout below tau_enter must be rejected"
    assert mask[150:200].sum() == 50, "main bout must be accepted"
    assert mask[220:232].sum() == 12, "nocturnal re-entry within lookback must be accepted"


def test_self_filter_removes_narrowband_interference():
    from arcasleep_xylem.self_filter import self_filter_accel

    fs = 25.0
    n = int(15 * 60 * fs)  # 15 min recording
    t = np.arange(n, dtype=np.float64) / fs
    rng = np.random.default_rng(42)
    base_noise = rng.normal(0.0, 0.005, size=(n, 3))
    base_noise[:, 2] += 1.0  # gravity
    # Steady narrow-band periodic interference across the whole 15 min recording.
    tone = 0.05 * np.sin(2.0 * np.pi * 3.2 * t)[:, None] * np.array([[1.0, 0.5, 0.2]])
    accel = np.column_stack([t, base_noise + tone])

    cleaned, n_lines = self_filter_accel(accel)
    assert n_lines >= 1
    # Residual std on x-axis should drop dramatically after line subtraction.
    raw_std = np.std(accel[:, 1])
    clean_std = np.std(cleaned[:, 1])
    assert clean_std < 0.35 * raw_std


def test_sparse_hr_and_spliced_wake_augmentations():
    rng = np.random.default_rng(7)
    names = ["accel_enmo", "hr", "hr_rel", "jerk"]
    hr_idx = identify_hr_indices(names)
    assert hr_idx == [1, 2]

    x = rng.normal(size=(100, 4)).astype(np.float32)
    x_drop = apply_sparse_hr_augmentation(x, hr_idx, rng, AugmentConfig(full_hr_drop_prob=1.0, sparse_hr_prob=0.0))
    assert np.all(x_drop[:, hr_idx] == 0.0)
    np.testing.assert_allclose(x_drop[:, [0, 3]], x[:, [0, 3]])

    # Spliced wake recomputes causal history (wake_streak_min > 0 after splice).
    base = rng.normal(size=(240, 4)).astype(np.float64)
    calls = np.ones(240, dtype=np.int8)
    ps = np.full(240, 0.9, dtype=np.float64)
    y4 = np.full(240, 2, dtype=np.int64)
    donor = rng.normal(size=(80, 4)).astype(np.float64)

    _, new_calls, _, new_y4, new_hist = splice_wake_block(
        base, calls, ps, y4, donor, rng, AugmentConfig(splice_min_epochs=40, splice_max_epochs=60)
    )
    assert (new_calls == 0).sum() >= 40
    assert (new_y4 == 0).sum() >= 40
    assert np.nanmax(new_hist["wake_streak_min"]) >= 19.5


def test_tcn_safetensors_roundtrip_and_hmm_never_overrides_wake(tmp_path: Path):
    cfg = TCNConfig(d_model=16, dilations=(1, 2, 4))
    p0 = init_tcn(cfg, n_features=6, seed=0)
    p1 = init_tcn(cfg, n_features=6, seed=1)
    path = tmp_path / "tcn.safetensors"
    save_tcn_safetensors([p0, p1], path)
    loaded = load_tcn_safetensors(path)

    x = np.random.default_rng(0).normal(size=(40, 6)).astype(np.float32)
    probs_a = predict_tcn_probs(cfg, [p0, p1], x)
    probs_b = predict_tcn_probs(cfg, loaded, x)
    np.testing.assert_allclose(probs_a, probs_b, atol=1e-6)

    # Inside-bout 3-class HMM must NEVER turn a Stage-1 wake epoch into sleep.
    sleep_mask = np.zeros(40, dtype=np.int8)
    sleep_mask[10:30] = 1
    hmm = SleepHMM.fit([np.array([0, 0, 1, 1, 2, 2, 0, 0])], gamma=0.35)
    stages = decode_inside_bouts(sleep_mask, probs_a, hmm=hmm)
    assert np.all(stages[:10] == 0)
    assert np.all(stages[30:] == 0)
    assert np.all(stages[10:30] >= 1)


def test_zero_nap_evaluator_and_rolling_trajectories():
    # Day 1: clean 400-epoch main bout, 0 daytime false sleep.
    day1 = np.zeros(2880, dtype=np.int8)
    day1[100:500] = 1
    s1 = score_zero_nap_day(day1)
    assert s1.main_bout_sleep_min == 200.0
    assert s1.daytime_false_sleep_min == 0.0
    assert s1.false_nap_bouts == 0
    assert s1.zero_false_sleep_day is True

    # Day 2: 400-epoch main bout + 20-epoch (10 min) afternoon false nap.
    day2 = day1.copy()
    day2[1800:1820] = 1
    s2 = score_zero_nap_day(day2)
    assert s2.daytime_false_sleep_min == 10.0
    assert s2.false_nap_bouts == 1
    assert s2.longest_false_nap_min == 10.0
    assert s2.zero_false_sleep_day is False

    daily = pd.DataFrame(
        [
            {
                "date": f"2026-12-{d:02d}",
                "wearer": "eric",
                "device": "apple_watch",
                "daytime_false_sleep_min": 0.0 if d % 2 else 10.0,
                "false_nap_bouts": 0 if d % 2 else 1,
                "zero_false_sleep_day": (d % 2 == 1),
            }
            for d in range(1, 16)
        ]
    )
    traj = compute_rolling_trajectories(daily, horizons=(1, 3, 7, 14, 30))
    for h in (1, 3, 7, 14, 30):
        assert f"roll_{h}d_false_sleep_min" in traj.columns
        assert f"roll_{h}d_zero_false_sleep_rate" in traj.columns
    assert traj["cum_recordings"].iloc[-1] == 15

    # Deterministic tier routing check.
    assert resolve_tier(has_raw_accel=True, has_hr=True) == "hr"
    assert resolve_tier(has_raw_accel=True, has_hr=False) == "nohr"
    assert resolve_tier(has_raw_accel=False, has_hr=True) == "whoop_history"


def test_end_to_end_train_save_load_predict_and_cli(tmp_path: Path):
    rng = np.random.default_rng(123)
    rows = []
    for subj_idx in range(4):
        n = 160
        y4 = np.zeros(n, dtype=np.int64)
        y4[30:70] = 1
        y4[70:100] = 2
        y4[100:130] = 3
        # Separable synthetic features so M_sw and TCN learn quickly.
        motion = np.where(y4 == 0, rng.normal(2.0, 0.3, n), rng.normal(-2.0, 0.3, n))
        hr = np.where(y4 == 2, rng.normal(-1.5, 0.2, n), np.where(y4 == 3, rng.normal(1.2, 0.2, n), rng.normal(0.0, 0.2, n)))
        hr_rel = hr * 0.5
        for ep in range(n):
            rows.append(
                {
                    "subject": f"s{subj_idx}",
                    "person": f"p{subj_idx}",
                    "epoch": ep,
                    "y4": int(y4[ep]),
                    "motion": float(motion[ep]),
                    "hr": float(hr[ep]),
                    "hr_rel": float(hr_rel[ep]),
                }
            )
    df = pd.DataFrame(rows)
    cfg = TrainConfig(
        seeds=(0, 1),
        window_epochs=160,
        tcn_steps=15,
        tcn_batch_size=4,
        tcn=TCNConfig(d_model=16, dilations=(1, 2, 4)),
        gate=GateConfig(mode="hysteresis", tau_enter=0.6, tau_stay=0.4, min_bout_epochs=10),
    )
    bundle = train_xylem(df, ["motion", "hr", "hr_rel"], tier="hr", cfg=cfg)
    bundle_dir = bundle.save(tmp_path / "bundle")
    loaded = XylemBundle.load(bundle_dir)

    sub0 = df[df["subject"] == "s0"].reset_index(drop=True)
    pred = predict_table(loaded, sub0)
    assert list(pred.columns) == ["epoch", "p_wake", "p_light", "p_deep", "p_rem", "stage"]
    metrics = score_psg_recording(sub0["y4"].to_numpy(), pred["stage"].to_numpy())
    assert metrics["kappa_sw"] > 0.7

    # CLI smoke test: arcasleep xylem --help
    res = subprocess.run([sys.executable, "-m", "arcasleep.cli", "xylem", "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "train" in res.stdout and "predict" in res.stdout and "evaluate" in res.stdout


def test_pr53_review_regressions(tmp_path: Path):
    import pytest

    from arcasleep_xylem.augment import (
        AugmentConfig,
        apply_sparse_hr_augmentation,
        identify_hr_indicator_indices,
        identify_hr_indices,
    )
    from arcasleep_xylem.bundle import predict_recording
    from arcasleep_xylem.export import export_msw_trees, score_exported_msw
    from arcasleep_xylem.gate import fit_msw_seed
    from arcasleep_xylem.self_filter import SelfFilterConfig, self_filter_accel
    from arcasleep_xylem.training import _recording_starts

    # #3: HR indicators excluded from value indices and set to real dropout values
    cols = ["motion", "hr", "hr_rel", "hr_missing", "hr_n", "hr_valid_mean_b15"]
    assert identify_hr_indices(cols) == [1, 2]
    miss_idx, zero_idx = identify_hr_indicator_indices(cols)
    assert miss_idx == [3]
    assert zero_idx == [4, 5]
    x = np.ones((20, len(cols)), dtype=np.float32) * 0.5
    out = apply_sparse_hr_augmentation(
        x,
        [1, 2],
        np.random.default_rng(0),
        AugmentConfig(full_hr_drop_prob=1.0, sparse_hr_prob=0.0),
        missing_indices=miss_idx,
        zero_indices=zero_idx,
        scaled_missing_vals=np.array([2.5], dtype=np.float32),
        scaled_zero_vals=np.array([-1.5, -1.5], dtype=np.float32),
    )
    assert np.all(out[:, [1, 2]] == 0.0)
    assert np.all(out[:, 3] == 2.5)
    assert np.all(out[:, [4, 5]] == -1.5)
    # Also exercise sparse-HR branch with multi-column zero_indices
    out_sp = apply_sparse_hr_augmentation(
        x,
        [1, 2],
        np.random.default_rng(1),
        AugmentConfig(full_hr_drop_prob=0.0, sparse_hr_prob=1.0, sparse_hr_stride_min=4, sparse_hr_stride_max=5),
        missing_indices=miss_idx,
        zero_indices=zero_idx,
        scaled_missing_vals=np.array([2.5], dtype=np.float32),
        scaled_zero_vals=np.array([-1.5, -1.5], dtype=np.float32),
    )
    assert out_sp.shape == x.shape

    # #10: Recording starts split on (cohort, subject)
    df_two = pd.DataFrame(
        {
            "cohort": ["A", "A", "B", "B"],
            "subject": ["1", "1", "1", "1"],
        }
    )
    assert list(_recording_starts(df_two)) == [0, 0, 2, 2]

    # #12: Exported tree matches LightGBM missing_type="None" when scored with NaNs
    rng = np.random.default_rng(7)
    x_tr = rng.normal(0.0, 1.0, size=(200, 3))
    y_tr = (x_tr[:, 0] > 0.2).astype(np.int64)
    persons = np.repeat(np.arange(10).astype(str), 20)
    booster, _ = fit_msw_seed(x_tr, y_tr, np.ones(200), persons, seed=0)
    exported = export_msw_trees([booster])
    x_te = rng.normal(0.0, 1.0, size=(30, 3))
    x_te[:15, 0] = np.nan
    p_lgb = booster.predict(x_te)
    p_exp = score_exported_msw(exported, x_te)
    assert np.max(np.abs(p_lgb - p_exp)) < 1e-6

    # #13: Self-filter on 10 Hz recording caps below 5 Hz Nyquist and removes 3 Hz tone cleanly
    fs = 10.0
    t = np.arange(0.0, 600.0, 1.0 / fs)
    tone = 0.08 * np.sin(2.0 * np.pi * 3.0 * t)
    noise = rng.normal(0.0, 0.005, size=(len(t), 3))
    acc10 = np.column_stack([t, noise[:, 0] + tone, noise[:, 1], noise[:, 2] + 1.0])
    cleaned, n_lines = self_filter_accel(acc10, SelfFilterConfig(min_dur_s=180.0))
    assert n_lines == 1
    assert np.std(cleaned[600:-600, 1]) < 0.010

    # #6, #7, #8: two-regime fields preserved, missing feature raises, empty inputs_spec rejects --recording
    rows = []
    for s in range(2):
        for ep in range(80):
            y = 0 if ep < 20 or ep >= 60 else (1 if ep < 40 else (2 if ep < 50 else 3))
            rows.append(
                {
                    "cohort": "c0",
                    "subject": f"s{s}",
                    "person": f"p{s}",
                    "epoch": ep,
                    "y4": y,
                    "feat_a": 2.0 if y == 0 else -2.0,
                    "hr": 70.0 if y == 0 else 55.0,
                }
            )
    tdf = pd.DataFrame(rows)
    gate = GateConfig(mode="two_regime", tau_reenter=0.72, min_bout_reenter_epochs=8, reenter_lookback_epochs=120)
    b = train_xylem(
        tdf,
        ["feat_a", "hr"],
        tier="whoop_history",
        cfg=TrainConfig(
            seeds=(0,),
            window_epochs=80,
            tcn_steps=5,
            tcn_batch_size=2,
            tcn=TCNConfig(d_model=8, dilations=(1, 2)),
            gate=gate,
        ),
    )
    assert b.gate_cfg.tau_reenter == pytest.approx(0.72)
    assert b.gate_cfg.min_bout_reenter_epochs == 8
    assert b.gate_cfg.reenter_lookback_epochs == 120
    with pytest.raises(ValueError, match="missing required feature"):
        predict_table(b, tdf[["epoch", "hr"]])
    # Missing HR explicitly allowed
    pred_nohr = predict_table(b, tdf[["epoch", "feat_a"]], allow_missing_hr=True)
    assert len(pred_nohr) == len(tdf)
    with pytest.raises(ValueError, match="inputs_spec"):
        predict_recording(b, acc10[:100])


def test_default_features_exclude_label_person_and_text():
    import pytest

    from arcasleep_xylem.cli import default_feature_names

    df = pd.DataFrame(
        {
            "subject": ["a", "a"],
            "person": ["p", "p"],
            "epoch": [0, 1],
            "stage": [0, 1],
            "dataset": ["x", "x"],
            "motion": [0.1, 0.2],
            "hr": [60.0, 61.0],
        }
    )
    assert default_feature_names(df, "stage") == ["motion", "hr"]
    with pytest.raises(ValueError):
        train_xylem(df, ["motion", "stage"], tier="whoop_history", label_col="stage")


def test_recordings_keyed_on_copy_and_repeated_epochs_rejected():
    import pytest

    from arcasleep_xylem.training import _recording_starts, _sort_recordings, check_unique_epochs

    night = pd.DataFrame({"subject": ["a"] * 3, "epoch": [0, 1, 2]})
    both = pd.concat([night, night], ignore_index=True)
    with pytest.raises(ValueError):
        check_unique_epochs(both)

    tagged = both.assign(copy=[0, 0, 0, 1, 1, 1])
    check_unique_epochs(tagged)
    ordered = _sort_recordings(tagged)
    assert list(ordered["copy"]) == [0, 0, 0, 1, 1, 1]
    assert list(_recording_starts(ordered)) == [0, 0, 0, 3, 3, 3]

    split = pd.DataFrame({"subject": ["a", "b", "a"], "epoch": [1, 0, 0]})
    ordered = _sort_recordings(split)
    assert list(ordered["subject"]) == ["a", "a", "b"]
    assert list(ordered["epoch"]) == [0, 1, 0]


def test_excluded_recordings_and_adult_priors():
    from arcasleep.data.excluded import EXCLUDED_RECORDINGS
    from arcasleep_xylem.training import _drop_excluded_recordings

    excl_weaver = next(iter(EXCLUDED_RECORDINGS["weaver_revised"]))
    df = pd.DataFrame(
        {
            "cohort": ["weaver_revised", "weaver_revised", "weaver_revised", "aauwss"],
            "subject": [excl_weaver, f"{excl_weaver}__unp", "keep_subj", "s01"],
            "epoch": [0, 0, 0, 0],
        }
    )
    filtered = _drop_excluded_recordings(df)
    assert list(filtered["subject"]) == ["keep_subj", "s01"]

    # Verify adult_priors_only excludes pediatric weaver rows when adult sleep rows exist
    rows = []
    # Weaver pediatric subjects with heavy Deep (y4 == 2)
    for s in range(2):
        for ep in range(40):
            y = 2 if ep >= 10 else 0
            rows.append({"cohort": "weaver_revised", "subject": f"w{s}", "person": f"wp{s}", "epoch": ep, "y4": y, "m": -1.0 if y else 1.0})
    # Adult subjects with heavy REM (y4 == 3)
    for s in range(2):
        for ep in range(40):
            y = 3 if ep >= 10 else 0
            rows.append({"cohort": "SleepAccel", "subject": f"a{s}", "person": f"ap{s}", "epoch": ep, "y4": y, "m": -1.0 if y else 1.0})
    tdf = pd.DataFrame(rows)
    b_adult = train_xylem(
        tdf,
        ["m"],
        tier="whoop_history",
        cfg=TrainConfig(
            seeds=(0,),
            window_epochs=64,
            tcn_steps=5,
            tcn_batch_size=2,
            adult_priors_only=True,
            cohort_weights={"weaver_revised": 0.25},
            tcn=TCNConfig(d_model=8, dilations=(1, 2)),
        ),
    )
    # Adult sleep has only REM (index 2 in 3-class HMM), so HMM prior must strongly favor REM over Deep (index 1)
    assert b_adult.hmm.log_prior[2] > b_adult.hmm.log_prior[1]


def test_covering_window_starts():
    assert covering_window_starts(500, 960) == [0]
    assert covering_window_starts(960, 960) == [0]
    assert covering_window_starts(1800, 960) == [0, 840]
    starts = covering_window_starts(3000, 960)
    assert len(starts) == 4 and starts[0] == 0 and starts[-1] == 3000 - 960
    assert all(b - a <= 960 for a, b in zip(starts[:-1], starts[1:]))


def test_extract_sleep_hull_windows():
    from arcasleep_xylem.gate import HullConfig, extract_sleep_hull_windows

    assert extract_sleep_hull_windows(np.zeros(200, dtype=np.int8)) == []

    # Two nocturnal bouts separated by 40 epochs (20 min WASO) -> merged into one hull, padded by 10
    mask = np.zeros(500, dtype=np.int8)
    mask[100:160] = 1
    mask[200:260] = 1
    cfg = HullConfig(max_merge_gap_epochs=100, pad_epochs=10, min_window_epochs=30)
    assert extract_sleep_hull_windows(mask, cfg) == [(90, 270)]

    # Distant afternoon nap (>100 epochs away) stays a separate padded hull
    mask[420:460] = 1
    assert extract_sleep_hull_windows(mask, cfg) == [(90, 270), (410, 470)]

    # Isolated short blip (< min_window_epochs) is dropped
    short = np.zeros(200, dtype=np.int8)
    short[50:60] = 1
    assert extract_sleep_hull_windows(short, cfg) == []


def test_hybrid_5stage_bundle_hull_handoff_roundtrip(tmp_path):
    from arcasleep_xylem.gate import HullConfig, fit_msw_seed
    from arcasleep_xylem.hmm import SleepHMM
    from arcasleep_xylem.ihr_encoder import (
        bin_heart_rate,
        heart_rate_grid,
        init_hybrid_tcn,
        load_hybrid_safetensors,
        predict_hybrid_probs,
        save_hybrid_safetensors,
    )
    from arcasleep_xylem.tcn import FeatureScaler

    # 1. Verify bin_heart_rate + heart_rate_grid + hybrid safetensors roundtrip
    t_beats = np.arange(0.0, 600.0, 1.0)
    bpm = 60.0 + 5.0 * np.sin(t_beats / 30.0)
    tb, mb = bin_heart_rate(t_beats, bpm, 5.0)
    grid = heart_rate_grid(tb, mb, n_epochs=20, width_s=5.0)
    assert grid.shape == (20 * 64, 3)
    assert grid[:, 2].mean() > 0.9

    tcn_cfg = TCNConfig(d_model=8, dilations=(1, 2), n_out=5)
    p0, bs0 = init_hybrid_tcn(tcn_cfg, n_features=2, use_encoder=True, seed=0)
    st_path = tmp_path / "hybrid.safetensors"
    save_hybrid_safetensors([p0], [bs0], st_path)
    p_load, bs_load = load_hybrid_safetensors(st_path)
    x_small = np.zeros((20, 2), dtype=np.float32)
    pr_a = predict_hybrid_probs(tcn_cfg, [p0], [bs0], x_small, grid, use_encoder=True)
    pr_b = predict_hybrid_probs(tcn_cfg, p_load, bs_load, x_small, grid, use_encoder=True)
    assert pr_a.shape == (20, 5)
    assert np.allclose(pr_a, pr_b, atol=1e-5)
    assert np.allclose(pr_a.sum(axis=1), 1.0, atol=1e-5)

    # 2. End-to-end XylemBundle in hybrid_5stage mode with LightGBM convex-hull handoff
    rng = np.random.default_rng(42)
    # 300 epochs (2.5 h): sleep only in [100, 180)
    n = 300
    is_slp = np.zeros(n, dtype=np.int64)
    is_slp[100:180] = 1
    x_feat = np.column_stack(
        [
            np.where(is_slp == 1, -2.5, 2.5) + rng.normal(0, 0.2, n),
            np.where(is_slp == 1, 55.0, 75.0) + rng.normal(0, 1.0, n),
        ]
    )
    persons = np.repeat(np.arange(10).astype(str), n // 10)
    booster, _ = fit_msw_seed(x_feat, is_slp, np.ones(n), persons, seed=0)
    scaler = FeatureScaler.fit(x_feat)
    bundle = XylemBundle(
        tier="hybrid_5stage",
        base_feature_names=["motion", "hr"],
        inputs_spec={},
        gate_cfg=GateConfig(tau_enter=0.75, tau_stay=0.50, min_bout_epochs=20),
        tcn_cfg=tcn_cfg,
        scaler=scaler,
        stage_offsets=np.zeros(3),
        hmm=SleepHMM(log_prior=np.zeros(3), log_trans=np.zeros((3, 3))),
        msw_boosters=[booster],
        tcn_params=[p0],
        use_hr_encoder=True,
        hr_bin_width_s=5.0,
        tcn_batch_stats=[bs0],
        hull_cfg=HullConfig(max_merge_gap_epochs=60, pad_epochs=15, min_window_epochs=20),
    )
    bdir = tmp_path / "bundle_v020"
    bundle.save(bdir)
    loaded = XylemBundle.load(bdir)
    assert loaded.is_hybrid_5stage
    assert loaded.use_hr_encoder
    assert loaded.hull_cfg == bundle.hull_cfg

    df = pd.DataFrame({"epoch": np.arange(n), "motion": x_feat[:, 0], "hr": x_feat[:, 1]})
    hr_raw = np.column_stack([np.arange(0.0, n * 30.0, 1.0), np.full(n * 30, 60.0)])
    pred = predict_table(loaded, df, heart_rate=hr_raw, origin=0.0)
    assert len(pred) == n
    assert {"p_wake", "p_n1", "p_n2", "p_n3", "p_rem", "p_light", "p_deep", "stage", "stage4", "in_hull"} <= set(pred.columns)
    # Daytime epochs well outside the padded hull [~85, ~195) must be strictly Wake (p_wake == 1.0)
    outside = pred["in_hull"].to_numpy() == 0
    assert outside[:70].all() and outside[210:].all()
    assert np.all(pred.loc[outside, "p_wake"] == 1.0)
    assert np.all(pred.loc[outside, "stage"] == 0)
    # Inside hull, 5-stage probabilities sum to 1
    inside = pred["in_hull"].to_numpy() == 1
    assert inside[105:175].all()
    p5_sum = pred.loc[inside, ["p_wake", "p_n1", "p_n2", "p_n3", "p_rem"]].sum(axis=1)
    assert np.allclose(p5_sum, 1.0, atol=1e-5)
