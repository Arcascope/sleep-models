"""Self-contained Xylem release bundle (config.json + M_sw + TCN safetensors + 3-class HMM).

Deterministic multi-device routing:
  - ``resolve_tier(has_raw_accel, has_hr)`` -> ``"hr"`` | ``"nohr"`` | ``"whoop_history"``
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from arcasleep_xylem import FAMILY_NAME, STAGES, STAGES_5
from arcasleep_xylem.gate import (
    GateConfig,
    HullConfig,
    apply_hysteresis_gate,
    extract_sleep_hull_windows,
    predict_msw_ensemble,
)
from arcasleep_xylem.history import HISTORY_COLUMNS, compute_causal_history
from arcasleep_xylem.hmm import SleepHMM, decode_inside_bouts
from arcasleep_xylem.ihr_encoder import (
    SAMPLES_PER_EPOCH,
    bin_heart_rate,
    heart_rate_grid,
    load_hybrid_safetensors,
    predict_hybrid_probs,
    save_hybrid_safetensors,
)
from arcasleep_xylem.tcn import (
    FeatureScaler,
    TCNConfig,
    load_tcn_safetensors,
    predict_tcn_probs,
    save_tcn_safetensors,
)


def resolve_tier(*, has_raw_accel: bool, has_hr: bool) -> str:
    """Deterministic sensor-tier routing across Apple Watch, Garmin, Galaxy, and WHOOP."""
    if not has_raw_accel:
        return "whoop_history"
    return "hr" if has_hr else "nohr"


@dataclass
class XylemBundle:
    """All artifacts needed to run Stage 1 -> Stage 2 -> Stage 3 inference."""

    tier: str  # "hr" | "nohr" | "whoop_history"
    base_feature_names: list[str]
    inputs_spec: dict[str, Any]
    gate_cfg: GateConfig
    tcn_cfg: TCNConfig
    scaler: FeatureScaler
    stage_offsets: np.ndarray  # (3,) Light/Deep/REM share offsets
    hmm: SleepHMM
    msw_boosters: list[Any]
    tcn_params: list[dict[str, Any]]
    # v0.2.0 Hybrid-5s + convex-hull handoff fields (all optional for v0.1.0 compatibility)
    use_hr_encoder: bool = False
    hr_bin_width_s: float | None = 5.0
    tcn_feature_names_override: list[str] | None = None
    tcn_batch_stats: list[dict[str, Any]] | None = None
    hull_cfg: HullConfig | None = None

    @property
    def is_hybrid_5stage(self) -> bool:
        return self.tcn_cfg.n_out == 5 or self.use_hr_encoder

    @property
    def tcn_feature_names(self) -> list[str]:
        if self.tcn_feature_names_override is not None:
            return list(self.tcn_feature_names_override)
        if self.is_hybrid_5stage:
            return list(self.base_feature_names)
        return [*self.base_feature_names, "p_sleep", *HISTORY_COLUMNS]

    def save(self, directory: Path | str) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        msw_files = []
        for k, booster in enumerate(self.msw_boosters):
            fname = f"m_sw_seed{k}.txt"
            booster.save_model(str(out / fname))
            msw_files.append(fname)

        use_hybrid_fmt = self.is_hybrid_5stage or self.tcn_batch_stats is not None
        if use_hybrid_fmt:
            save_hybrid_safetensors(self.tcn_params, self.tcn_batch_stats, out / "tcn.safetensors")
        else:
            save_tcn_safetensors(self.tcn_params, out / "tcn.safetensors")
        (out / "hmm.json").write_text(json.dumps(self.hmm.to_dict(), indent=2))
        cfg: dict[str, Any] = {
            "model_type": FAMILY_NAME,
            "tier": self.tier,
            "base_feature_names": self.base_feature_names,
            "inputs_spec": self.inputs_spec,
            "gate": self.gate_cfg.to_dict(),
            "tcn": self.tcn_cfg.to_dict(),
            "scaler": self.scaler.to_dict(),
            "stage_offsets": [float(v) for v in self.stage_offsets],
            "msw_files": msw_files,
            "tcn_weights": "tcn.safetensors",
            "hmm_file": "hmm.json",
        }
        if use_hybrid_fmt:
            cfg["tcn_format"] = "hybrid_safetensors"
            cfg["use_hr_encoder"] = bool(self.use_hr_encoder)
            cfg["hr_bin_width_s"] = self.hr_bin_width_s
            if self.tcn_feature_names_override is not None:
                cfg["tcn_feature_names"] = list(self.tcn_feature_names_override)
            if self.hull_cfg is not None:
                cfg["hull"] = self.hull_cfg.to_dict()
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        return out

    @classmethod
    def load(cls, directory: Path | str) -> XylemBundle:
        import lightgbm as lgb

        root = Path(directory)
        cfg = json.loads((root / "config.json").read_text())
        msw_boosters = [lgb.Booster(model_file=str(root / fname)) for fname in cfg["msw_files"]]
        weights_path = root / cfg.get("tcn_weights", "tcn.safetensors")
        if cfg.get("tcn_format") == "hybrid_safetensors":
            tcn_params, tcn_batch_stats = load_hybrid_safetensors(weights_path)
        else:
            tcn_params = load_tcn_safetensors(weights_path)
            tcn_batch_stats = None
        hmm = SleepHMM.from_dict(json.loads((root / cfg.get("hmm_file", "hmm.json")).read_text()))
        hull_cfg = HullConfig.from_dict(cfg["hull"]) if "hull" in cfg else None
        return cls(
            tier=str(cfg["tier"]),
            base_feature_names=list(cfg["base_feature_names"]),
            inputs_spec=dict(cfg.get("inputs_spec", {})),
            gate_cfg=GateConfig.from_dict(cfg["gate"]),
            tcn_cfg=TCNConfig.from_dict(cfg["tcn"]),
            scaler=FeatureScaler.from_dict(cfg["scaler"]),
            stage_offsets=np.asarray(cfg.get("stage_offsets", [0.0, 0.0, 0.0]), dtype=np.float64),
            hmm=hmm,
            msw_boosters=msw_boosters,
            tcn_params=tcn_params,
            use_hr_encoder=bool(cfg.get("use_hr_encoder", False)),
            hr_bin_width_s=cfg.get("hr_bin_width_s", 5.0),
            tcn_feature_names_override=(
                list(cfg["tcn_feature_names"]) if "tcn_feature_names" in cfg else None
            ),
            tcn_batch_stats=tcn_batch_stats,
            hull_cfg=hull_cfg,
        )


def _is_hr_column(name: str) -> bool:
    return name == "hr" or name.startswith("hr_") or "_hr_" in name or name.endswith("_hr")


def _extract_matrix(
    table: pd.DataFrame,
    columns: list[str],
    *,
    allow_missing_hr: bool = False,
) -> np.ndarray:
    missing = [c for c in columns if c not in table.columns]
    if allow_missing_hr:
        missing = [c for c in missing if not _is_hr_column(c)]
    if missing:
        raise ValueError(f"Input table is missing required feature columns: {missing[:10]}")
    x = np.full((len(table), len(columns)), np.nan, dtype=np.float64)
    for j, col in enumerate(columns):
        if col in table.columns:
            x[:, j] = pd.to_numeric(table[col], errors="coerce").to_numpy(dtype=np.float64)
    return x


def predict_table(
    bundle: XylemBundle,
    table: pd.DataFrame,
    *,
    gate_override: GateConfig | None = None,
    hull_override: HullConfig | None = None,
    high_res: np.ndarray | None = None,
    heart_rate: np.ndarray | None = None,
    origin: float | None = None,
    allow_missing_hr: bool = False,
) -> pd.DataFrame:
    """Run Xylem inference on one ordered recording feature table.

    - v0.1.0 bundles (3-class TCN + HMM): Stage 1 LightGBM + hysteresis gate -> causal history ->
      Stage 2 3-class TCN -> Stage 3 inside-bout Viterbi HMM.
    - v0.2.0 Hybrid-5s bundles (5-class HybridTCN): Stage 1 LightGBM + hysteresis gate identifies
      sleep bouts and their padded convex-hull windows; ungated 5-stage Hybrid-5s + TCN runs only
      inside each hull window, while epochs outside the hulls are locked to Wake.
    """
    n = len(table)
    out = pd.DataFrame(index=table.index)
    out["epoch"] = table["epoch"].to_numpy() if "epoch" in table.columns else np.arange(n)
    if "epoch_start_s" in table.columns:
        out["epoch_start_s"] = table["epoch_start_s"].to_numpy()

    if n == 0:
        if bundle.is_hybrid_5stage:
            for name in (*STAGES_5, "light", "deep"):
                out[f"p_{name}"] = np.empty(0, dtype=np.float64)
            out["stage"] = np.empty(0, dtype=np.int8)
            out["stage4"] = np.empty(0, dtype=np.int8)
            out["in_hull"] = np.empty(0, dtype=np.int8)
            out["p_sleep_stage1"] = np.empty(0, dtype=np.float64)
        else:
            for name in STAGES:
                out[f"p_{name}"] = np.empty(0, dtype=np.float64)
            out["stage"] = np.empty(0, dtype=np.int8)
        return out

    x_base = _extract_matrix(table, bundle.base_feature_names, allow_missing_hr=allow_missing_hr)
    present = np.any(np.isfinite(x_base), axis=1)

    # Stage 1: M_sw LightGBM ensemble + 24h hysteresis gate.
    p_sleep = predict_msw_ensemble(bundle.msw_boosters, x_base)
    p_sleep = np.where(present, np.clip(p_sleep, 0.0, 1.0), 0.0)
    gate_cfg = gate_override or bundle.gate_cfg
    sleep_mask = apply_hysteresis_gate(p_sleep, gate_cfg)
    sleep_mask = np.where(present, sleep_mask, 0).astype(np.int8)

    if bundle.is_hybrid_5stage:
        # Stage 1 -> padded convex-hull sleep windows -> ungated 5-stage Hybrid-5s + TCN inside hulls.
        hull_cfg = hull_override or bundle.hull_cfg or HullConfig()
        windows = extract_sleep_hull_windows(sleep_mask, hull_cfg)
        tcn_cols = bundle.tcn_feature_names
        x_tcn_raw = _extract_matrix(table, tcn_cols, allow_missing_hr=allow_missing_hr)
        x_tcn = bundle.scaler.transform(x_tcn_raw)

        hr_grid = high_res
        if hr_grid is None and bundle.use_hr_encoder and heart_rate is not None and len(heart_rate) > 0:
            hr_arr = np.asarray(heart_rate, dtype=np.float64)
            t0 = (
                float(origin)
                if origin is not None
                else (float(table["epoch_start_s"].iloc[0]) if "epoch_start_s" in table.columns else 0.0)
            )
            hr_t = hr_arr[:, 0] - t0
            hr_bpm = hr_arr[:, 1]
            if bundle.hr_bin_width_s is not None:
                hr_t, hr_bpm = bin_heart_rate(hr_t, hr_bpm, float(bundle.hr_bin_width_s))
            hr_grid = heart_rate_grid(hr_t, hr_bpm, n, width_s=bundle.hr_bin_width_s)

        probs = np.zeros((n, 5), dtype=np.float64)
        probs[:, 0] = 1.0  # Wake outside sleep hulls
        in_hull = np.zeros(n, dtype=np.int8)
        for lo, hi in windows:
            in_hull[lo:hi] = 1
            hr_slice = (
                hr_grid[lo * SAMPLES_PER_EPOCH : hi * SAMPLES_PER_EPOCH]
                if hr_grid is not None
                else None
            )
            p_win = predict_hybrid_probs(
                bundle.tcn_cfg,
                bundle.tcn_params,
                bundle.tcn_batch_stats,
                x_tcn[lo:hi],
                hr_slice,
                present=present[lo:hi],
                use_encoder=bundle.use_hr_encoder,
            )
            # Keep absent epochs as Wake
            p_win = np.where(present[lo:hi, None], p_win, np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
            probs[lo:hi] = p_win

        stage5 = probs.argmax(axis=1).astype(np.int8)
        m5_to_4 = np.array([0, 1, 1, 2, 3], dtype=np.int8)
        out["p_wake"] = probs[:, 0]
        out["p_n1"] = probs[:, 1]
        out["p_n2"] = probs[:, 2]
        out["p_n3"] = probs[:, 3]
        out["p_rem"] = probs[:, 4]
        out["p_light"] = probs[:, 1] + probs[:, 2]
        out["p_deep"] = probs[:, 3]
        out["stage"] = stage5
        out["stage4"] = m5_to_4[stage5]
        out["in_hull"] = in_hull
        out["p_sleep_stage1"] = p_sleep
        return out

    # Causal sleep history from Stage-1 calls.
    hist = compute_causal_history(sleep_mask)
    tcn_raw = np.column_stack([x_base, p_sleep, *(hist[col] for col in HISTORY_COLUMNS)])
    tcn_x = bundle.scaler.transform(tcn_raw)

    # Stage 2: 3-class Dilated Residual TCN ensemble.
    p_ldr = predict_tcn_probs(bundle.tcn_cfg, bundle.tcn_params, tcn_x, present=present)

    # Stage 3: Inside-bout 3-class Viterbi HMM (never overrides Stage-1 Wake).
    stages = decode_inside_bouts(sleep_mask, p_ldr, hmm=bundle.hmm, stage_offsets=bundle.stage_offsets)

    out["p_wake"] = 1.0 - p_sleep
    out["p_light"] = p_sleep * p_ldr[:, 0]
    out["p_deep"] = p_sleep * p_ldr[:, 1]
    out["p_rem"] = p_sleep * p_ldr[:, 2]
    out["stage"] = stages.astype(np.int8)
    return out


def predict_recording(
    bundle: XylemBundle,
    accel: np.ndarray,
    heart_rate: np.ndarray | None = None,
    *,
    origin: float | None = None,
    gate_override: GateConfig | None = None,
    self_filter: bool = False,
) -> pd.DataFrame:
    """Score one raw recording (t, x, y, z in g + optional t, bpm) with a XylemBundle."""
    if not bundle.inputs_spec or "features" not in bundle.inputs_spec:
        raise ValueError(
            f"Bundle tier={bundle.tier!r} does not define raw-accelerometer inputs_spec; "
            "pass a precomputed feature table instead of --recording."
        )
    from arcasleep_tree import recording as tree_recording

    if self_filter:
        from arcasleep_xylem.self_filter import self_filter_accel

        accel, _ = self_filter_accel(accel)
    table = tree_recording.feature_table(accel, bundle.inputs_spec, heart_rate, origin=origin)
    return predict_table(
        bundle,
        table,
        gate_override=gate_override,
        heart_rate=heart_rate,
        origin=origin,
    )
