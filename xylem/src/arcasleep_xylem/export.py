"""Portable multi-platform exporter for Xylem bundles (Swift/Accelerate, Kotlin/Android, C).

Exports a self-contained directory with:
  - ``xylem_runtime.json``: feature schema, scaler (median/scale/clip), Stage-1 gate config,
    TCN hyperparams, 3-class stage offsets, and Stage-3 3x3 HMM parameters.
  - ``m_sw_trees.json``: compact array-based representation of every LightGBM decision tree
    across all M_sw seeds (split_feature, threshold, default_left, left_child, right_child,
    leaf_value) so Swift/Kotlin/C can score M_sw with ~25 lines of code and zero LightGBM dependency.
  - ``tcn_weights.bin`` + ``tcn_index.json``: flat little-endian Float32 tensor blob and
    ``{name: {offset, shape}}`` index matching ``BiDozeModel.bin`` / ``BiDozeModel.json``.
  - ``golden_parity.json`` (optional): exact intermediate & final stage outputs on a reference
    recording for automated cross-platform parity tests.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flax.traverse_util import flatten_dict

from arcasleep_xylem import FAMILY_NAME
from arcasleep_xylem.bundle import XylemBundle, _extract_matrix
from arcasleep_xylem.gate import apply_hysteresis_gate, predict_msw_ensemble
from arcasleep_xylem.history import HISTORY_COLUMNS, compute_causal_history
from arcasleep_xylem.hmm import decode_inside_bouts
from arcasleep_xylem.tcn import predict_tcn_probs

_MISSING_TYPE_MAP = {"None": 0, "Zero": 1, "NaN": 2}


def _flatten_lgb_tree(node: dict[str, Any]) -> dict[str, Any]:
    """Convert one LightGBM recursive tree dict into compact flat arrays."""
    split_feature: list[int] = []
    threshold: list[float] = []
    default_left: list[int] = []
    missing_type: list[int] = []
    left_child: list[int] = []
    right_child: list[int] = []
    leaf_value: list[float] = []

    def _visit(nd: dict[str, Any]) -> int:
        idx = len(split_feature)
        if "split_feature" not in nd:
            split_feature.append(-1)
            threshold.append(0.0)
            default_left.append(1)
            missing_type.append(2)
            left_child.append(-1)
            right_child.append(-1)
            leaf_value.append(float(nd["leaf_value"]))
            return idx
        split_feature.append(int(nd["split_feature"]))
        threshold.append(float(nd["threshold"]))
        default_left.append(1 if nd.get("default_left", True) else 0)
        missing_type.append(_MISSING_TYPE_MAP.get(str(nd.get("missing_type", "NaN")), 2))
        left_child.append(-1)
        right_child.append(-1)
        leaf_value.append(0.0)
        lc = _visit(nd["left_child"])
        rc = _visit(nd["right_child"])
        left_child[idx] = lc
        right_child[idx] = rc
        return idx

    _visit(node)
    return {
        "split_feature": split_feature,
        "threshold": threshold,
        "default_left": default_left,
        "missing_type": missing_type,
        "left_child": left_child,
        "right_child": right_child,
        "leaf_value": leaf_value,
    }


def export_msw_trees(boosters: list[Any]) -> dict[str, Any]:
    """Export LightGBM binary M_sw ensemble to compact JSON-serializable flat arrays."""
    members = []
    for booster in boosters:
        dump = booster.dump_model()
        trees = [_flatten_lgb_tree(t["tree_structure"]) for t in dump["tree_info"]]
        members.append({"n_trees": len(trees), "trees": trees})
    return {"objective": "binary", "n_members": len(members), "members": members}


def score_exported_msw(exported: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Reference pure-NumPy scorer for ``m_sw_trees.json`` (verifies bit-exact tree export)."""
    n = len(x)
    probs = np.zeros((exported["n_members"], n), dtype=np.float64)
    for m_idx, member in enumerate(exported["members"]):
        margin = np.zeros(n, dtype=np.float64)
        for tr in member["trees"]:
            sf = tr["split_feature"]
            th = tr["threshold"]
            dl = tr["default_left"]
            mt = tr.get("missing_type")
            lc = tr["left_child"]
            rc = tr["right_child"]
            lv = tr["leaf_value"]
            for i in range(n):
                node = 0
                while sf[node] >= 0:
                    val = x[i, sf[node]]
                    mtype = mt[node] if mt is not None else 2
                    if mtype == 0:  # LightGBM missing_type="None": NaN treated as 0.0
                        v = 0.0 if not np.isfinite(val) else val
                        go_left = v <= th[node]
                    elif mtype == 1:  # LightGBM missing_type="Zero": 0.0 and NaN take default_left
                        if (not np.isfinite(val)) or val == 0.0:
                            go_left = bool(dl[node])
                        else:
                            go_left = val <= th[node]
                    else:  # LightGBM missing_type="NaN": NaN takes default_left
                        if not np.isfinite(val):
                            go_left = bool(dl[node])
                        else:
                            go_left = val <= th[node]
                    node = lc[node] if go_left else rc[node]
                margin[i] += lv[node]
        probs[m_idx] = 1.0 / (1.0 + np.exp(-np.clip(margin, -40.0, 40.0)))
    return probs.mean(axis=0)


def export_tcn_binary(params_list: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Write ``tcn_weights.bin`` (little-endian Float32) and ``tcn_index.json``."""
    chunks: list[np.ndarray] = []
    index: dict[str, dict[str, Any]] = {}
    offset = 0
    for k, params in enumerate(params_list):
        flat = flatten_dict(params, sep="/")
        for key in sorted(flat):
            arr = np.ascontiguousarray(np.asarray(flat[key], dtype="<f4"))
            index[f"member{k}/{key}"] = {"offset": offset, "shape": list(arr.shape)}
            chunks.append(arr.ravel())
            offset += int(arr.size)

    bin_path = out_dir / "tcn_weights.bin"
    idx_path = out_dir / "tcn_index.json"
    np.concatenate(chunks).tofile(bin_path)
    idx_path.write_text(json.dumps(index, indent=2) + "\n")
    return bin_path, idx_path


def export_portable_bundle(
    bundle: XylemBundle,
    out_dir: Path | str,
    *,
    golden_table: pd.DataFrame | None = None,
    golden_max_epochs: int = 240,
) -> Path:
    """Export a XylemBundle into a cross-platform directory (Swift, Kotlin, C)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Stage-1 M_sw flat decision trees.
    msw_json = export_msw_trees(bundle.msw_boosters)
    (out / "m_sw_trees.json").write_text(json.dumps(msw_json, separators=(",", ":")) + "\n")

    # 2. Stage-2 TCN Float32 binary + offset index (matches BiDozeModel.bin/json).
    export_tcn_binary(bundle.tcn_params, out)

    # 3. Unified runtime metadata.
    runtime = {
        "model_type": FAMILY_NAME,
        "format_version": 1,
        "tier": bundle.tier,
        "n_seeds": len(bundle.tcn_params),
        "base_feature_names": bundle.base_feature_names,
        "tcn_feature_names": bundle.tcn_feature_names,
        "inputs_spec": bundle.inputs_spec,
        "gate": bundle.gate_cfg.to_dict(),
        "tcn": bundle.tcn_cfg.to_dict(),
        "scaler": bundle.scaler.to_dict(),
        "stage_offsets": [float(v) for v in bundle.stage_offsets],
        "hmm": bundle.hmm.to_dict(),
    }
    (out / "xylem_runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")

    # 4. Optional Golden Parity Pack for automated Swift/Kotlin/C unit tests.
    if golden_table is not None and len(golden_table) > 0:
        sub = golden_table.iloc[:golden_max_epochs].reset_index(drop=True)
        x_base = _extract_matrix(sub, bundle.base_feature_names)
        present = np.any(np.isfinite(x_base), axis=1)
        p_sleep = np.where(present, np.clip(predict_msw_ensemble(bundle.msw_boosters, x_base), 0.0, 1.0), 0.0)
        sleep_mask = np.where(present, apply_hysteresis_gate(p_sleep, bundle.gate_cfg), 0).astype(np.int8)
        hist = compute_causal_history(sleep_mask)
        tcn_raw = np.column_stack([x_base, p_sleep, *(hist[col] for col in HISTORY_COLUMNS)])
        tcn_x = bundle.scaler.transform(tcn_raw)
        p_ldr = predict_tcn_probs(bundle.tcn_cfg, bundle.tcn_params, tcn_x, present=present)
        stages = decode_inside_bouts(sleep_mask, p_ldr, hmm=bundle.hmm, stage_offsets=bundle.stage_offsets)

        def _clean_2d(a: np.ndarray) -> list[list[float | None]]:
            return [[None if not np.isfinite(v) else round(float(v), 6) for v in row] for row in a]

        golden = {
            "n_epochs": len(sub),
            "present": [bool(v) for v in present],
            "x_base": _clean_2d(x_base),
            "p_sleep": [round(float(v), 6) for v in p_sleep],
            "sleep_mask": [int(v) for v in sleep_mask],
            "history": {col: [None if not np.isfinite(v) else round(float(v), 6) for v in hist[col]] for col in HISTORY_COLUMNS},
            "p_ldr": [[round(float(v), 6) for v in row] for row in p_ldr],
            "stages": [int(v) for v in stages],
        }
        (out / "golden_parity.json").write_text(json.dumps(golden, separators=(",", ":")) + "\n")

    return out
