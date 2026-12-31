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

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from arcasleep_xylem.augment import (
    AugmentConfig,
    apply_feature_noise_and_dropout,
    apply_sparse_hr_augmentation,
    identify_hr_indicator_indices,
    identify_hr_indices,
    splice_wake_block,
)
from arcasleep_xylem.bundle import XylemBundle
from arcasleep_xylem.gate import (
    GateConfig,
    HullConfig,
    apply_hysteresis_gate,
    fit_msw_seed,
    fit_share_offset,
)
from arcasleep_xylem.history import HISTORY_COLUMNS, compute_causal_history
from arcasleep_xylem.hmm import SleepHMM
from arcasleep_xylem.ihr_encoder import train_hybrid_5stage_seed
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
    drop_excluded: bool = True
    refit_full_msw: bool = True
    adult_priors_only: bool = True
    cohort_weights: dict[str, float] | None = None
    tcn_cohort_weights: dict[str, float] | None = None
    gate: GateConfig = GateConfig()
    tcn: TCNConfig = TCNConfig()
    augment: AugmentConfig = AugmentConfig()


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``(start, stop)`` half-open spans of contiguous True runs in a 1D boolean mask."""
    if len(mask) == 0:
        return []
    m = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, m, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


RECORDING_KEYS = ("cohort", "subject", "copy")


def recording_key_columns(df: pd.DataFrame) -> list[str]:
    """The columns of ``RECORDING_KEYS`` present in ``df``; together they name one recording."""
    return [c for c in RECORDING_KEYS if c in df.columns]


def check_unique_epochs(df: pd.DataFrame) -> None:
    """Raise if any recording has the same epoch twice.

    Two copies of a night (for example wake-padded and unpadded) need distinct
    ``copy`` values or distinct subject IDs; otherwise they would be read as one
    recording with every epoch twice.
    """
    keys = recording_key_columns(df)
    if not keys or "epoch" not in df.columns:
        return
    dup = df.duplicated(keys + ["epoch"], keep=False)
    if dup.any():
        clashes = df.loc[dup, keys].drop_duplicates().astype(str).agg("/".join, axis=1).tolist()
        shown = ", ".join(clashes[:5]) + (f" and {len(clashes) - 5} more" if len(clashes) > 5 else "")
        raise ValueError(
            f"{len(clashes)} recording(s) have repeated epochs ({'/'.join(keys)}: {shown}). "
            "Give each copy of a night its own `copy` value or subject ID."
        )


def _recording_starts(df: pd.DataFrame) -> np.ndarray:
    """Per-row start index of each run of rows that share the recording key columns."""
    keys = recording_key_columns(df)
    if not keys or len(df) == 0:
        return np.zeros(len(df), dtype=np.int64)
    change = np.zeros(len(df), dtype=bool)
    change[0] = True
    for c in keys:
        v = df[c].astype(str).to_numpy()
        change[1:] |= v[1:] != v[:-1]
    starts = np.flatnonzero(change)
    out = np.empty(len(df), dtype=np.int64)
    for a, b in zip(starts, np.r_[starts[1:], len(df)]):
        out[a:b] = a
    return out


def _sort_recordings(df: pd.DataFrame) -> pd.DataFrame:
    """Gather each recording's rows in order of first appearance, epochs ascending within each."""
    keys = recording_key_columns(df)
    if not keys or len(df) == 0:
        if "epoch" in df.columns:
            df = df.sort_values("epoch", kind="mergesort")
        return df.reset_index(drop=True)
    rec = df.groupby(keys, sort=False, dropna=False).ngroup().to_numpy()
    ep = df["epoch"].to_numpy() if "epoch" in df.columns else np.zeros(len(df))
    return df.iloc[np.lexsort((ep, rec))].reset_index(drop=True)


def _extract_feature_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Training table is missing required feature columns: {missing[:10]}")
    x = np.empty((len(df), len(columns)), dtype=np.float64)
    for j, col in enumerate(columns):
        x[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    return x


def _drop_excluded_recordings(df: pd.DataFrame) -> pd.DataFrame:
    """Drop recordings listed in ``arcasleep.data.excluded.EXCLUDED_RECORDINGS`` (ignoring copy suffixes)."""
    if "cohort" not in df.columns or "subject" not in df.columns or len(df) == 0:
        return df
    try:
        from arcasleep.data.excluded import EXCLUDED_RECORDINGS
    except ModuleNotFoundError:
        return df
    cohorts = df["cohort"].astype(str).to_numpy()
    raw_subj = df["subject"].astype(str).str.split("|", n=1).str[0].str.split("__", n=1).str[0]
    drop = np.zeros(len(df), dtype=bool)
    for cohort_name, ids in EXCLUDED_RECORDINGS.items():
        drop |= (cohorts == cohort_name) & raw_subj.isin(ids).to_numpy()
    if not drop.any():
        return df
    return df.loc[~drop].reset_index(drop=True)


def covering_window_starts(t_len: int, win: int) -> list[int]:
    """Start epochs of the fewest ``win``-epoch copies that cover a recording of ``t_len`` epochs.

    The first copy starts at epoch 0 and the last ends at the final epoch; any copies between
    them are spaced evenly. A recording of ``win`` epochs or fewer gets one copy.
    """
    if t_len <= win:
        return [0]
    n = -(-t_len // win)
    return [int(round(i * (t_len - win) / (n - 1))) for i in range(n)]


def _build_training_windows(
    x_base: np.ndarray,
    sleep_calls: np.ndarray,
    p_sleep: np.ndarray,
    y4: np.ndarray,
    starts: np.ndarray,
    rec_weights: np.ndarray,
    scaler: FeatureScaler,
    hr_indices: list[int],
    missing_indices: list[int],
    zero_indices: list[int],
    scaled_missing_vals: np.ndarray | None,
    scaled_zero_vals: np.ndarray | None,
    cfg: TrainConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice recordings into fixed-length TCN windows with multi-device augmentations."""
    bounds = np.r_[np.flatnonzero(np.r_[True, starts[1:] != starts[:-1]]), len(x_base)]
    # Pool of contiguous wake donor runs for spliced-wake augmentation (no cross-bout jumps).
    wake_donors = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        rec_x_ab = x_base[a:b]
        for ra, rb in _contiguous_runs(y4[a:b] == 0):
            if rb - ra >= cfg.augment.splice_min_epochs:
                wake_donors.append(rec_x_ab[ra:rb])

    win = cfg.window_epochs
    n_feat = x_base.shape[1] + 1 + len(HISTORY_COLUMNS)
    x_list, y3_list, smask_list, pres_list, w_list = [], [], [], [], []

    for rec_idx, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        rec_x = x_base[a:b]
        rec_calls = sleep_calls[a:b]
        rec_ps = p_sleep[a:b]
        rec_y4 = y4[a:b]
        rw = float(rec_weights[rec_idx])
        if rw <= 0.0:
            continue

        # Generate unaugmented + augmented copies per recording.
        variants = [(rec_x, rec_calls, rec_ps, rec_y4, compute_causal_history(rec_calls), False)]
        if wake_donors and rng.random() < cfg.augment.spliced_wake_prob:
            donor = wake_donors[int(rng.integers(0, len(wake_donors)))]
            sx, sc, sps, sy4, shist = splice_wake_block(
                rec_x, rec_calls, rec_ps, rec_y4, donor, rng, cfg.augment
            )
            variants.append((sx, sc, sps, sy4, shist, True))

        for vx, _vc, vps, vy4, vhist, is_aug in variants:
            v_present = np.any(np.isfinite(vx), axis=1)
            raw = np.column_stack([vx, vps, *(vhist[c] for c in HISTORY_COLUMNS)])
            scaled = scaler.transform(raw)
            if is_aug or rng.random() < 0.5:
                scaled = apply_sparse_hr_augmentation(
                    scaled,
                    hr_indices,
                    rng,
                    cfg.augment,
                    missing_indices=missing_indices,
                    zero_indices=zero_indices,
                    scaled_missing_vals=scaled_missing_vals,
                    scaled_zero_vals=scaled_zero_vals,
                )
                scaled = apply_feature_noise_and_dropout(scaled, rng, cfg.augment)

            t_len = len(scaled)
            for off in covering_window_starts(t_len, win):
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
                pw[:chunk_len] = v_present[sl]

                n_sleep = float(mw.sum())
                if n_sleep > 0.0:
                    x_list.append(xw)
                    y3_list.append(yw)
                    smask_list.append(mw)
                    pres_list.append(pw)
                    w_list.append(rw * n_sleep)

    return (
        np.stack(x_list, axis=0),
        np.stack(y3_list, axis=0),
        np.stack(smask_list, axis=0),
        np.stack(pres_list, axis=0),
        np.asarray(w_list, dtype=np.float64),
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
    leaked = [c for c in (label_col, person_col) if c in base_feature_names]
    if leaked:
        raise ValueError(f"feature columns include the label or person column: {leaked}")
    check_unique_epochs(table)
    if cfg.drop_excluded:
        table = _drop_excluded_recordings(table)
    df = _sort_recordings(table)
    x_base = _extract_feature_matrix(df, base_feature_names)
    present_all = np.any(np.isfinite(x_base), axis=1)
    # Drop unlabeled rows (e.g. donor padding where y4 < 0 or NaN) for M_sw fitting.
    y4_raw = pd.to_numeric(df[label_col], errors="coerce").to_numpy(dtype=np.float64)
    labeled = np.isfinite(y4_raw) & (y4_raw >= 0) & (y4_raw <= 3)
    y4 = np.where(labeled, y4_raw, -1).astype(np.int64)
    y_sleep = (y4 > 0).astype(np.int64)

    msw_cw = {"aauwss": 92.0 / 13.0, **(cfg.cohort_weights or {})}
    tcn_cw = {"aauwss": 92.0 / 13.0, **(cfg.tcn_cohort_weights if cfg.tcn_cohort_weights is not None else (cfg.cohort_weights or {}))}
    base_w = (
        pd.to_numeric(df["weight"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        if "weight" in df.columns
        else np.ones(len(df), dtype=np.float64)
    )
    if "cohort" in df.columns:
        cohort_arr = df["cohort"].astype(str).to_numpy()
        weights = base_w * np.array([msw_cw.get(c, 1.0) for c in cohort_arr], dtype=np.float64)
        tcn_row_weights = base_w * np.array([tcn_cw.get(c, 1.0) for c in cohort_arr], dtype=np.float64)
    else:
        cohort_arr = np.full(len(df), "", dtype=str)
        weights = base_w.copy()
        tcn_row_weights = base_w.copy()

    persons = (
        (df["cohort"].astype(str) + "/" + df[person_col].astype(str)).to_numpy()
        if ("cohort" in df.columns and person_col in df.columns)
        else (
            df[person_col].astype(str).to_numpy()
            if person_col in df.columns
            else (df["subject"].astype(str).to_numpy() if "subject" in df.columns else np.zeros(len(df), dtype=str))
        )
    )
    starts = _recording_starts(df)

    if inputs_spec is None and tier in ("hr", "nohr"):
        try:
            from arcasleep_tree import enhanced_actigraphy, features
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"tier {tier!r} needs arcasleep_tree for the raw-recording inputs_spec; "
                "install arcasleep[xylem]"
            ) from exc
        cand = enhanced_actigraphy.release_inputs(tier == "hr")
        cand_names = set(features.feature_names(cand))
        inputs_spec = cand if set(base_feature_names).issubset(cand_names) else {}

    # Step 1: Out-of-person inner-fold M_sw predictions for leakage-free Stage-2 causal history.
    uniq_p = np.unique(persons[labeled])
    n_inner = min(cfg.n_inner_folds, max(1, len(uniq_p)))
    print(f"[xylem] Step 1/5: fitting {n_inner}-fold OOF M_sw on {int(labeled.sum()):,} labeled epochs...", flush=True)
    rng = np.random.default_rng(100)
    fold_map = dict(zip(uniq_p, rng.permutation(len(uniq_p)) % n_inner))
    inner_id = np.array([fold_map.get(p, -1) for p in persons], dtype=np.int64)

    oof_p_sleep = np.zeros(len(df), dtype=np.float64)
    oof_iters: list[int] = []
    if n_inner > 1:
        for k in range(n_inner):
            tr = labeled & (inner_id != k) & (weights > 0.0)
            va = inner_id == k
            b, b_iter = fit_msw_seed(
                x_base[tr], y_sleep[tr], weights[tr], persons[tr], seed=100 + k, threads=cfg.threads
            )
            oof_iters.append(b_iter)
            oof_p_sleep[va] = b.predict(x_base[va])
    else:
        tr = labeled & (weights > 0.0)
        b, b_iter = fit_msw_seed(
            x_base[tr], y_sleep[tr], weights[tr], persons[tr], seed=100, threads=cfg.threads
        )
        oof_iters.append(b_iter)
        oof_p_sleep = b.predict(x_base)

    fit_labeled = labeled & (weights > 0.0)
    o_sw = float(-np.quantile(np.log(np.clip(oof_p_sleep[fit_labeled], 1e-7, 1 - 1e-7) / (1 - np.clip(oof_p_sleep[fit_labeled], 1e-7, 1 - 1e-7))), 1.0 - float(np.average(y_sleep[fit_labeled], weights=weights[fit_labeled])))) if fit_labeled.any() else fit_share_offset(oof_p_sleep[labeled], y_sleep[labeled])
    gate_cfg = replace(cfg.gate, o_sw=o_sw)
    bounds = np.r_[np.flatnonzero(np.r_[True, starts[1:] != starts[:-1]]), len(df)]
    oof_p_sleep = np.where(present_all, np.clip(oof_p_sleep, 0.0, 1.0), 0.0)
    oof_calls = np.zeros(len(df), dtype=np.int8)
    for a, b in zip(bounds[:-1], bounds[1:]):
        rec_mask = apply_hysteresis_gate(oof_p_sleep[a:b], gate_cfg)
        oof_calls[a:b] = np.where(present_all[a:b], rec_mask, 0).astype(np.int8)

    # Step 2: Fit final M_sw seed ensemble on all labeled training data.
    full_rounds = max(10, int(round(float(np.median(oof_iters))))) if (cfg.refit_full_msw and n_inner > 1 and oof_iters) else None
    print(
        f"[xylem] Step 2/5: fitting final M_sw ({len(cfg.seeds)} seeds, o_sw={o_sw:+.3f}, rounds={full_rounds or 'early_stop'})...",
        flush=True,
    )
    msw_boosters = []
    for seed in cfg.seeds:
        b, _ = fit_msw_seed(
            x_base[fit_labeled],
            y_sleep[fit_labeled],
            weights[fit_labeled],
            persons[fit_labeled],
            seed=seed,
            threads=cfg.threads,
            rounds=full_rounds,
        )
        msw_boosters.append(b)

    # Step 3: Fit feature scaler on Stage-2 inputs (base + p_sleep + 4 causal history).
    oof_hist = compute_causal_history(oof_calls, starts)
    tcn_raw_all = np.column_stack([x_base, oof_p_sleep, *(oof_hist[c] for c in HISTORY_COLUMNS)])
    scaler = FeatureScaler.fit(tcn_raw_all)
    hr_indices = identify_hr_indices(base_feature_names)
    missing_indices, zero_indices = identify_hr_indicator_indices(base_feature_names)
    scaled_missing_vals = (
        np.clip((1.0 - scaler.median[missing_indices]) / scaler.scale[missing_indices], -scaler.clip, scaler.clip).astype(
            np.float32
        )
        if missing_indices
        else None
    )
    scaled_zero_vals = (
        np.clip((0.0 - scaler.median[zero_indices]) / scaler.scale[zero_indices], -scaler.clip, scaler.clip).astype(
            np.float32
        )
        if zero_indices
        else None
    )

    # Step 4: Train 3-class TCN seed ensemble with sparse-HR and spliced-wake augmentations.
    rec_tcn_weights = np.array([float(np.mean(tcn_row_weights[a:b])) for a, b in zip(bounds[:-1], bounds[1:])], dtype=np.float64)
    tcn_params = []
    for seed in cfg.seeds:
        print(f"[xylem] Step 4/5: training TCN seed {seed} ({cfg.tcn_steps} steps)...", flush=True)
        seed_rng = np.random.default_rng(seed + 42)
        xw, yw, mw, pw, ww = _build_training_windows(
            x_base,
            oof_calls,
            oof_p_sleep,
            y4,
            starts,
            rec_tcn_weights,
            scaler,
            hr_indices,
            missing_indices,
            zero_indices,
            scaled_missing_vals,
            scaled_zero_vals,
            cfg,
            seed_rng,
        )
        params = train_tcn_seed(
            cfg.tcn,
            xw,
            yw,
            mw,
            pw,
            window_weights=ww,
            seed=seed,
            steps=cfg.tcn_steps,
            batch_size=cfg.tcn_batch_size,
            lr=cfg.tcn_lr,
        )
        tcn_params.append(params)

    # Fit 3-class share offsets on sleep epochs using batched fixed-length windows (fast on GPU).
    print("[xylem] Step 5/5: fitting 3-class share offsets & Stage-3 HMM...", flush=True)
    tcn_x_all = scaler.transform(tcn_raw_all)
    p_ldr_sum = np.zeros((len(df), 3), dtype=np.float64)
    p_ldr_count = np.zeros(len(df), dtype=np.float64)
    win = cfg.window_epochs
    n_feat = tcn_x_all.shape[1]
    spans: list[tuple[int, int]] = []
    chunks_x, chunks_p = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        for rel in covering_window_starts(b - a, win):
            start = a + rel
            end = min(start + win, b)
            xw = np.zeros((win, n_feat), dtype=np.float32)
            pw = np.zeros(win, dtype=bool)
            xw[: end - start] = tcn_x_all[start:end]
            pw[: end - start] = present_all[start:end]
            chunks_x.append(xw)
            chunks_p.append(pw)
            spans.append((start, end))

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
        for j, (start, end) in enumerate(spans[s_idx : s_idx + bs]):
            p_ldr_sum[start:end] += mean_p[j, : end - start]
            p_ldr_count[start:end] += 1.0
    # Epochs covered by two copies get the mean of both.
    p_ldr_all = p_ldr_sum / np.maximum(p_ldr_count, 1.0)[:, None]

    is_pediatric = np.char.startswith(cohort_arr.astype(str), "weaver")
    has_adult_sleep = bool(np.any((~is_pediatric) & (y4 >= 1) & (y4 <= 3) & (tcn_row_weights > 0.0)))
    prior_mask = (~is_pediatric) if (cfg.adult_priors_only and has_adult_sleep) else np.ones(len(df), dtype=bool)

    sleep_rows = (y4 >= 1) & (y4 <= 3) & prior_mask & (tcn_row_weights > 0.0)
    stage_offsets = fit_share_offsets_3class(
        np.log(np.clip(p_ldr_all[sleep_rows], 1e-7, 1.0)),
        y4[sleep_rows] - 1,
        weights=tcn_row_weights[sleep_rows],
    )

    # Step 5: Fit Stage-3 3-class HMM on contiguous PSG sleep bouts (never across wake gaps).
    y3_seqs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if not prior_mask[a]:
            continue
        rec_y = y4[a:b]
        sleep_m = (rec_y >= 1) & (rec_y <= 3)
        for ra, rb in _contiguous_runs(sleep_m):
            y3_seqs.append(rec_y[ra:rb] - 1)
    hmm = SleepHMM.fit(y3_seqs, gamma=cfg.hmm_gamma)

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


def package_hybrid_v020_bundle(
    stage1_bundle: XylemBundle,
    *,
    tcn_cfg: TCNConfig,
    tcn_scaler: FeatureScaler,
    tcn_feature_names: list[str],
    tcn_params: list[dict[str, Any]],
    tcn_batch_stats: list[dict[str, Any]],
    tier: str = "hybrid_5stage",
    use_hr_encoder: bool = True,
    hr_bin_width_s: float | None = 5.0,
    hull_cfg: HullConfig | None = None,
) -> XylemBundle:
    """Pair a Stage-1 LightGBM wake-gating bundle with a trained 5-stage Hybrid-5s TCN ensemble."""
    return XylemBundle(
        tier=tier,
        base_feature_names=list(stage1_bundle.base_feature_names),
        inputs_spec=dict(stage1_bundle.inputs_spec),
        gate_cfg=stage1_bundle.gate_cfg,
        tcn_cfg=tcn_cfg,
        scaler=tcn_scaler,
        stage_offsets=np.zeros(3, dtype=np.float64),
        hmm=stage1_bundle.hmm,
        msw_boosters=list(stage1_bundle.msw_boosters),
        tcn_params=list(tcn_params),
        use_hr_encoder=use_hr_encoder,
        hr_bin_width_s=hr_bin_width_s,
        tcn_feature_names_override=list(tcn_feature_names),
        tcn_batch_stats=list(tcn_batch_stats),
        hull_cfg=hull_cfg or HullConfig(),
    )
