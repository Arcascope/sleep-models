"""End-to-end 3-stage training pipeline for Xylem (M_sw -> 3-class TCN -> 3-class HMM).

Training flow (no test-person leakage):
  1. Fit 3-inner-fold out-of-person M_sw boosters to generate honest causal sleep history
     for every training recording.
  2. Fit final M_sw ensemble (3 seeds) on all training recordings.
  3. Build Stage-2 TCN windows with sparse-HR / HR-dropout and spliced-wake augmentation
     (recomputing causal history after every wake splice).
  4. Fit 3-seed 3-class Dilated Residual TCN on PSG sleep epochs only.
  5. Fit Stage-3 inside-bout 3-class Viterbi HMM on PSG sleep sequences.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from arcasleep_xylem.augment import (
    AugmentConfig,
    apply_feature_noise_and_dropout,
    apply_sparse_hr_augmentation,
    identify_hr_indices,
    splice_wake_block,
)
from arcasleep_xylem.bundle import XylemBundle
from arcasleep_xylem.gate import (
    GateConfig,
    fit_msw_seed,
    fit_share_offset,
    logit,
)
from arcasleep_xylem.history import HISTORY_COLUMNS, compute_causal_history
from arcasleep_xylem.hmm import SleepHMM
from arcasleep_xylem.tcn import (
    FeatureScaler,
    TCNConfig,
    fit_share_offsets_3class,
    train_tcn_seed,
)


@dataclass(frozen=True)
class TrainConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    window_epochs: int = 960
    tcn_steps: int = 400
    tcn_batch_size: int = 16
    tcn_lr: float = 2e-3
    hmm_gamma: float = 0.25
    threads: int = 4
    n_inner_folds: int = 3
    gate: GateConfig = GateConfig()
    tcn: TCNConfig = TCNConfig()
    augment: AugmentConfig = AugmentConfig()


def _recording_starts(df: pd.DataFrame) -> np.ndarray:
    if "subject" not in df.columns:
        return np.zeros(len(df), dtype=np.int64)
    subj = df["subject"].astype(str).to_numpy()
    change = np.r_[True, subj[1:] != subj[:-1]]
    starts = np.flatnonzero(change)
    out = np.empty(len(df), dtype=np.int64)
    for a, b in zip(starts, np.r_[starts[1:], len(df)]):
        out[a:b] = a
    return out


def _extract_feature_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    x = np.full((len(df), len(columns)), np.nan, dtype=np.float64)
    for j, col in enumerate(columns):
        if col in df.columns:
            x[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    return x


def _build_training_windows(
    x_base: np.ndarray,
    sleep_calls: np.ndarray,
    p_sleep: np.ndarray,
    y4: np.ndarray,
    starts: np.ndarray,
    scaler: FeatureScaler,
    hr_indices: list[int],
    cfg: TrainConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice recordings into fixed-length TCN windows with multi-device augmentations."""
    bounds = np.r_[np.flatnonzero(np.r_[True, starts[1:] != starts[:-1]]), len(x_base)]
    # Pool of wake donor slices for spliced-wake augmentation.
    wake_donors = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        w_idx = np.flatnonzero(y4[a:b] == 0)
        if len(w_idx) >= cfg.augment.splice_min_epochs:
            wake_donors.append(x_base[a:b][w_idx])

    win = cfg.window_epochs
    n_feat = x_base.shape[1] + 1 + len(HISTORY_COLUMNS)
    x_list, y3_list, smask_list, pres_list = [], [], [], []

    for a, b in zip(bounds[:-1], bounds[1:]):
        rec_x = x_base[a:b]
        rec_calls = sleep_calls[a:b]
        rec_ps = p_sleep[a:b]
        rec_y4 = y4[a:b]

        # Generate unaugmented + augmented copies per recording.
        variants = [(rec_x, rec_calls, rec_ps, rec_y4, compute_causal_history(rec_calls), False)]
        if wake_donors and rng.random() < cfg.augment.spliced_wake_prob:
            donor = wake_donors[int(rng.integers(0, len(wake_donors)))]
            sx, sc, sps, sy4, shist = splice_wake_block(
                rec_x, rec_calls, rec_ps, rec_y4, donor, rng, cfg.augment
            )
            variants.append((sx, sc, sps, sy4, shist, True))

        for vx, _vc, vps, vy4, vhist, is_aug in variants:
            raw = np.column_stack([vx, vps, *(vhist[c] for c in HISTORY_COLUMNS)])
            scaled = scaler.transform(raw)
            if is_aug or rng.random() < 0.5:
                scaled = apply_sparse_hr_augmentation(scaled, hr_indices, rng, cfg.augment)
                scaled = apply_feature_noise_and_dropout(scaled, rng, cfg.augment)

            t_len = len(scaled)
            for off in range(0, max(1, t_len), win):
                sl = slice(off, min(off + win, t_len))
                chunk_len = sl.stop - sl.start
                xw = np.zeros((win, n_feat), dtype=np.float32)
                yw = np.zeros(win, dtype=np.int32)
                mw = np.zeros(win, dtype=np.float32)
                pw = np.zeros(win, dtype=bool)

                xw[:chunk_len] = scaled[sl]
                y_sub = vy4[sl]
                is_sleep = (y_sub >= 1) & (y_sub <= 3)
                yw[:chunk_len] = np.where(is_sleep, y_sub - 1, 0)
                mw[:chunk_len] = is_sleep.astype(np.float32)
                pw[:chunk_len] = True

                if mw.sum() > 0:
                    x_list.append(xw)
                    y3_list.append(yw)
                    smask_list.append(mw)
                    pres_list.append(pw)

    return (
        np.stack(x_list, axis=0),
        np.stack(y3_list, axis=0),
        np.stack(smask_list, axis=0),
        np.stack(pres_list, axis=0),
    )


def train_xylem(
    table: pd.DataFrame,
    base_feature_names: list[str],
    *,
    tier: str = "hr",
    inputs_spec: dict[str, Any] | None = None,
    cfg: TrainConfig | None = None,
    label_col: str = "y4",
    person_col: str = "person",
) -> XylemBundle:
    """Train a complete XylemBundle from a labeled CIRQA-style feature table."""
    cfg = cfg or TrainConfig()
    df = table.reset_index(drop=True)
    x_base = _extract_feature_matrix(df, base_feature_names)
    # Drop unlabeled rows (e.g. donor padding where y4 < 0 or NaN) for M_sw fitting.
    y4_raw = pd.to_numeric(df[label_col], errors="coerce").to_numpy(dtype=np.float64)
    labeled = np.isfinite(y4_raw) & (y4_raw >= 0) & (y4_raw <= 3)
    y4 = np.where(labeled, y4_raw, -1).astype(np.int64)
    y_sleep = (y4 > 0).astype(np.int64)
    if "cohort" in df.columns:
        weights = np.where(df["cohort"].astype(str).to_numpy() == "aauwss", 92.0 / 13.0, 1.0)
    else:
        weights = np.ones(len(df), dtype=np.float64)
    persons = (
        df[person_col].astype(str).to_numpy()
        if person_col in df.columns
        else (df["subject"].astype(str).to_numpy() if "subject" in df.columns else np.zeros(len(df), dtype=str))
    )
    starts = _recording_starts(df)

    if inputs_spec is None and tier in ("hr", "nohr"):
        try:
            from arcasleep_tree import enhanced_actigraphy

            inputs_spec = enhanced_actigraphy.release_inputs(tier == "hr")
        except ImportError:
            inputs_spec = {}

    # Step 1: Out-of-person inner-fold M_sw predictions for leakage-free Stage-2 causal history.
    uniq_p = np.unique(persons[labeled])
    n_inner = min(cfg.n_inner_folds, max(1, len(uniq_p)))
    print(f"[xylem] Step 1/5: fitting {n_inner}-fold OOF M_sw on {int(labeled.sum()):,} labeled epochs...", flush=True)
    rng = np.random.default_rng(100)
    fold_map = dict(zip(uniq_p, rng.permutation(len(uniq_p)) % n_inner))
    inner_id = np.array([fold_map.get(p, -1) for p in persons], dtype=np.int64)

    oof_p_sleep = np.zeros(len(df), dtype=np.float64)
    if n_inner > 1:
        for k in range(n_inner):
            tr = labeled & (inner_id != k)
            va = inner_id == k
            b, _ = fit_msw_seed(
                x_base[tr], y_sleep[tr], weights[tr], persons[tr], seed=100 + k, threads=cfg.threads
            )
            oof_p_sleep[va] = b.predict(x_base[va])
    else:
        b, _ = fit_msw_seed(
            x_base[labeled], y_sleep[labeled], weights[labeled], persons[labeled], seed=100, threads=cfg.threads
        )
        oof_p_sleep = b.predict(x_base)

    o_sw = fit_share_offset(oof_p_sleep[labeled], y_sleep[labeled])
    oof_calls = (logit(oof_p_sleep) + o_sw > 0.0).astype(np.int8)

    # Step 2: Fit final M_sw seed ensemble on all labeled training data.
    print(f"[xylem] Step 2/5: fitting final M_sw ({len(cfg.seeds)} seeds, o_sw={o_sw:+.3f})...", flush=True)
    msw_boosters = []
    for seed in cfg.seeds:
        b, _ = fit_msw_seed(
            x_base[labeled], y_sleep[labeled], weights[labeled], persons[labeled], seed=seed, threads=cfg.threads
        )
        msw_boosters.append(b)

    # Step 3: Fit feature scaler on Stage-2 inputs (base + p_sleep + 4 causal history).
    oof_hist = compute_causal_history(oof_calls, starts)
    tcn_raw_all = np.column_stack([x_base, oof_p_sleep, *(oof_hist[c] for c in HISTORY_COLUMNS)])
    scaler = FeatureScaler.fit(tcn_raw_all)
    hr_indices = identify_hr_indices(base_feature_names)

    # Step 4: Train 3-class TCN seed ensemble with sparse-HR and spliced-wake augmentations.
    tcn_params = []
    for seed in cfg.seeds:
        print(f"[xylem] Step 4/5: training TCN seed {seed} ({cfg.tcn_steps} steps)...", flush=True)
        seed_rng = np.random.default_rng(seed + 42)
        xw, yw, mw, pw = _build_training_windows(
            x_base, oof_calls, oof_p_sleep, y4, starts, scaler, hr_indices, cfg, seed_rng
        )
        params = train_tcn_seed(
            cfg.tcn,
            xw,
            yw,
            mw,
            pw,
            seed=seed,
            steps=cfg.tcn_steps,
            batch_size=cfg.tcn_batch_size,
            lr=cfg.tcn_lr,
        )
        tcn_params.append(params)

    # Fit 3-class share offsets on sleep epochs using batched fixed-length windows (fast on GPU).
    print("[xylem] Step 5/5: fitting 3-class share offsets & Stage-3 HMM...", flush=True)
    bounds = np.r_[np.flatnonzero(np.r_[True, starts[1:] != starts[:-1]]), len(df)]
    tcn_x_all = scaler.transform(tcn_raw_all)
    p_ldr_all = np.zeros((len(df), 3), dtype=np.float64)
    win = cfg.window_epochs
    n_feat = tcn_x_all.shape[1]
    spans: list[tuple[int, int]] = []
    chunks_x, chunks_p = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        for off in range(a, b, win):
            end = min(off + win, b)
            clen = end - off
            xw = np.zeros((win, n_feat), dtype=np.float32)
            pw = np.zeros(win, dtype=bool)
            xw[:clen] = tcn_x_all[off:end]
            pw[:clen] = True
            chunks_x.append(xw)
            chunks_p.append(pw)
            spans.append((off, end))

    import jax
    import jax.numpy as jnp

    from arcasleep_xylem.tcn import XylemTCN

    tcn_model = XylemTCN(cfg.tcn)

    @jax.jit
    def _batch_probs(p, bx, bp):
        return jax.nn.softmax(tcn_model.apply({"params": p}, bx, bp, train=False), axis=-1)

    bx_all = np.stack(chunks_x, axis=0)
    bp_all = np.stack(chunks_p, axis=0)
    bs = 64
    for s_idx in range(0, len(bx_all), bs):
        bx = jnp.asarray(bx_all[s_idx : s_idx + bs])
        bp = jnp.asarray(bp_all[s_idx : s_idx + bs])
        mean_p = np.mean([np.asarray(_batch_probs(p, bx, bp), dtype=np.float64) for p in tcn_params], axis=0)
        for j, (off, end) in enumerate(spans[s_idx : s_idx + bs]):
            p_ldr_all[off:end] = mean_p[j, : end - off]

    sleep_rows = (y4 >= 1) & (y4 <= 3)
    stage_offsets = fit_share_offsets_3class(
        np.log(np.clip(p_ldr_all[sleep_rows], 1e-7, 1.0)), y4[sleep_rows] - 1
    )

    # Step 5: Fit Stage-3 3-class HMM on contiguous PSG sleep sequences.
    y3_seqs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        rec_y = y4[a:b]
        rec_y = rec_y[(rec_y >= 1) & (rec_y <= 3)] - 1
        if len(rec_y) > 0:
            y3_seqs.append(rec_y)
    hmm = SleepHMM.fit(y3_seqs, gamma=cfg.hmm_gamma)

    gate_cfg = GateConfig(
        mode=cfg.gate.mode,
        tau_enter=cfg.gate.tau_enter,
        tau_stay=cfg.gate.tau_stay,
        min_bout_epochs=cfg.gate.min_bout_epochs,
        max_gap_bridge_epochs=cfg.gate.max_gap_bridge_epochs,
        o_sw=o_sw,
    )

    return XylemBundle(
        tier=tier,
        base_feature_names=list(base_feature_names),
        inputs_spec=dict(inputs_spec or {}),
        gate_cfg=gate_cfg,
        tcn_cfg=cfg.tcn,
        scaler=scaler,
        stage_offsets=stage_offsets,
        hmm=hmm,
        msw_boosters=msw_boosters,
        tcn_params=tcn_params,
    )
