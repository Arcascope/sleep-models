"""Official ``arcasleep xylem`` CLI subcommands (train, predict, evaluate, publish)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from arcasleep_xylem import FAMILY_NAME

META_COLS = frozenset(
    {
        "cohort",
        "subject",
        "person",
        "epoch",
        "real_epoch",
        "epoch_start_s",
        "psg_epoch",
        "y4",
        "in_psg",
        "copy",
    }
)


def default_feature_names(df, label_col: str, person_col: str = "person") -> list[str]:
    """Numeric columns other than the meta columns, the label and the person ID."""
    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    excluded = META_COLS | {label_col, person_col}
    return [
        c
        for c in df.columns
        if c not in excluded and is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])
    ]


def _xylem_train(args: argparse.Namespace) -> int:
    import pandas as pd

    from arcasleep_xylem.gate import GateConfig
    from arcasleep_xylem.training import TrainConfig, check_unique_epochs, train_xylem

    parts = [pd.read_parquet(t) if str(t).endswith(".parquet") else pd.read_csv(t) for t in args.table]
    df = pd.concat(parts, ignore_index=True)
    try:
        check_unique_epochs(df)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.features:
        feature_names = [c.strip() for c in args.features.split(",") if c.strip()]
    else:
        feature_names = None
        if args.tier in ("hr", "nohr"):
            try:
                from arcasleep_tree import enhanced_actigraphy, features
            except ModuleNotFoundError as exc:
                raise SystemExit(
                    f"--tier {args.tier} without --features needs the tree feature list; "
                    "install arcasleep[xylem]"
                ) from exc
            cand = features.feature_names(enhanced_actigraphy.release_inputs(args.tier == "hr"))
            if all(c in df.columns for c in cand):
                feature_names = cand
        if feature_names is None:
            feature_names = default_feature_names(df, args.label_col)
            print(f"training on {len(feature_names)} columns: {', '.join(feature_names)}")

    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    cfg = TrainConfig(
        seeds=seeds,
        window_epochs=args.window_epochs,
        tcn_steps=args.tcn_steps,
        tcn_batch_size=args.batch_size,
        hmm_gamma=args.hmm_gamma,
        threads=args.threads,
        gate=GateConfig(
            mode=args.gate_mode,
            tau_enter=args.tau_enter,
            tau_stay=args.tau_stay,
            min_bout_epochs=args.min_bout_epochs,
        ),
    )
    bundle = train_xylem(
        df,
        feature_names,
        tier=args.tier,
        cfg=cfg,
        label_col=args.label_col,
    )
    out = bundle.save(Path(args.output))
    print(f"wrote {FAMILY_NAME} bundle to {out} ({len(feature_names)} features, {len(seeds)} seeds)")
    return 0


def _xylem_predict(args: argparse.Namespace) -> int:
    from dataclasses import replace

    import pandas as pd

    from arcasleep_xylem.bundle import XylemBundle, predict_recording, predict_table

    from arcasleep.cli import reject_g_without_recording

    reject_g_without_recording(args)
    bundle = XylemBundle.load(Path(args.bundle))
    overrides: dict[str, object] = {}
    if args.gate_mode is not None:
        overrides["mode"] = args.gate_mode
    if args.tau_enter is not None:
        overrides["tau_enter"] = args.tau_enter
    if args.tau_stay is not None:
        overrides["tau_stay"] = args.tau_stay
    if args.min_bout_epochs is not None:
        overrides["min_bout_epochs"] = args.min_bout_epochs
    gate_override = replace(bundle.gate_cfg, **overrides) if overrides else None

    hr_files: list[str] | None = args.heart_rate
    if hr_files is not None and len(hr_files) != len(args.inputs):
        raise SystemExit(
            f"--heart-rate requires one file per input ({len(args.inputs)} inputs, got {len(hr_files)} HR files)."
        )

    out_path = Path(args.output)
    many = len(args.inputs) > 1
    if many:
        out_path.mkdir(parents=True, exist_ok=True)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, src in enumerate(args.inputs):
        p = Path(src)
        if args.recording:
            from arcasleep.predict import read_accelerometer

            accel = read_accelerometer(p, g=args.g or 1.0)
            hr = None
            if hr_files is not None:
                hr_df = pd.read_csv(hr_files[idx])
                hr = hr_df.iloc[:, :2].to_numpy()
            pred = predict_recording(bundle, accel, hr, gate_override=gate_override, self_filter=args.self_filter)
        else:
            table = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            pred = predict_table(bundle, table, gate_override=gate_override)
        dst = out_path / f"{p.stem}_{FAMILY_NAME}.csv" if many else out_path
        pred.to_csv(dst, index=False)
        print(f"wrote {dst} ({len(pred)} epochs)")
    return 0


def _xylem_evaluate(args: argparse.Namespace) -> int:
    import pandas as pd

    from arcasleep_xylem.bundle import XylemBundle, predict_table
    from arcasleep_xylem.evaluate import (
        DEFAULT_ROLLING_HORIZONS,
        compute_rolling_trajectories,
        score_psg_recording,
        score_zero_nap_day,
    )
    from arcasleep_xylem.training import check_unique_epochs, recording_key_columns

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.zero_nap_manifest:
        # Growing 24h zero-nap team cohort trajectory evaluation.
        manifest = pd.read_csv(args.zero_nap_manifest)
        bundle = XylemBundle.load(Path(args.bundle)) if args.bundle else None
        rows = []
        for rec in manifest.itertuples(index=False):
            src = Path(rec.path)
            df = pd.read_parquet(src) if src.suffix == ".parquet" else pd.read_csv(src)
            if "stage" in df.columns:
                stages = df["stage"].to_numpy()
            else:
                if bundle is None:
                    raise SystemExit("Pass --bundle when zero-nap inputs are feature tables without 'stage'.")
                stages = predict_table(bundle, df)["stage"].to_numpy()
            summary = score_zero_nap_day(stages)
            rows.append(
                {
                    "date": rec.date,
                    "wearer": getattr(rec, "wearer", "unknown"),
                    "device": getattr(rec, "device", "unknown"),
                    "main_bout_sleep_min": summary.main_bout_sleep_min,
                    "daytime_false_sleep_min": summary.daytime_false_sleep_min,
                    "false_nap_bouts": summary.false_nap_bouts,
                    "longest_false_nap_min": summary.longest_false_nap_min,
                    "zero_false_sleep_day": summary.zero_false_sleep_day,
                }
            )
        daily = pd.DataFrame(rows)
        daily.to_csv(out_dir / "daily_zero_nap.csv", index=False)

        horizons = tuple(int(h) for h in args.horizons.split(",") if h.strip()) if args.horizons else DEFAULT_ROLLING_HORIZONS
        overall = compute_rolling_trajectories(daily, horizons=horizons)
        overall.to_csv(out_dir / "trajectory_overall.csv", index=False)
        by_device = compute_rolling_trajectories(daily, horizons=horizons, group_cols=("device",))
        by_device.to_csv(out_dir / "trajectory_by_device.csv", index=False)
        by_wearer = compute_rolling_trajectories(daily, horizons=horizons, group_cols=("wearer",))
        by_wearer.to_csv(out_dir / "trajectory_by_wearer.csv", index=False)
        print(
            f"evaluated {len(daily)} zero-nap 24h recordings -> {out_dir} "
            f"(mean daytime false sleep: {daily['daytime_false_sleep_min'].mean():.2f} min/day)"
        )
        return 0

    if not args.bundle or not args.table:
        raise SystemExit("Provide --bundle and --table (or --zero-nap-manifest).")

    bundle = XylemBundle.load(Path(args.bundle))
    df = pd.read_parquet(args.table) if str(args.table).endswith(".parquet") else pd.read_csv(args.table)
    try:
        check_unique_epochs(df)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    group_cols = recording_key_columns(df)
    per_rec = []
    if group_cols:
        for key, grp in df.groupby(group_cols, sort=False, dropna=False):
            if "epoch" in grp.columns:
                grp = grp.sort_values("epoch", kind="mergesort")
            pred = predict_table(bundle, grp)
            in_psg = grp["in_psg"].to_numpy(dtype=bool) if "in_psg" in grp.columns else slice(None)
            m = score_psg_recording(grp[args.label_col].to_numpy()[in_psg], pred["stage"].to_numpy()[in_psg])
            for col, val in zip(group_cols, key if isinstance(key, tuple) else (key,)):
                m[col] = str(val)
            per_rec.append(m)
    else:
        if "epoch" in df.columns:
            df = df.sort_values("epoch", kind="mergesort")
        pred = predict_table(bundle, df)
        in_psg = df["in_psg"].to_numpy(dtype=bool) if "in_psg" in df.columns else slice(None)
        m = score_psg_recording(df[args.label_col].to_numpy()[in_psg], pred["stage"].to_numpy()[in_psg])
        m["subject"] = "recording_0"
        per_rec.append(m)

    res = pd.DataFrame(per_rec)
    res.to_csv(out_dir / "psg_per_recording.csv", index=False)
    drop_cols = [c for c in ("cohort", "subject", "copy") if c in res.columns]
    summary = res.drop(columns=drop_cols).mean(numeric_only=True).to_dict()
    (out_dir / "psg_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def _xylem_publish(args: argparse.Namespace) -> int:
    from arcasleep_xylem.bundle import XylemBundle

    bundle = XylemBundle.load(Path(args.bundle))
    dst = bundle.save(Path(args.output))
    print(f"published {FAMILY_NAME} release bundle to {dst}")
    return 0


def _xylem_export(args: argparse.Namespace) -> int:
    import pandas as pd

    from arcasleep_xylem.bundle import XylemBundle
    from arcasleep_xylem.export import export_portable_bundle

    bundle = XylemBundle.load(Path(args.bundle))
    golden = None
    if args.golden_table:
        p = Path(args.golden_table)
        golden = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        if "subject" in golden.columns:
            first_subj = golden["subject"].iloc[0]
            golden = golden[golden["subject"] == first_subj].reset_index(drop=True)
    dst = export_portable_bundle(bundle, Path(args.output), golden_table=golden, golden_max_epochs=args.golden_epochs)
    print(f"exported portable {FAMILY_NAME} bundle to {dst}")
    return 0


def add_xylem_commands(commands: argparse._SubParsersAction) -> None:
    """Register ``arcasleep xylem <train|predict|evaluate|publish>`` on the root CLI."""
    from arcasleep.cli import add_gravity_argument

    group = commands.add_parser(
        FAMILY_NAME,
        help="train, run, evaluate and publish the M_sw + 3-class TCN + 3-class HMM model",
    )
    sub = group.add_subparsers(dest="family_command", required=True)

    tr = sub.add_parser("train", help="fit M_sw -> 3-class TCN -> 3-class HMM from a feature table")
    tr.add_argument("table", nargs="+", help="one or more labeled feature tables (.parquet or .csv)")
    tr.add_argument("-o", "--output", required=True, help="output bundle directory")
    tr.add_argument("--tier", default="hr", choices=("hr", "nohr", "whoop_history"))
    tr.add_argument(
        "--features",
        help=(
            "comma-separated base feature columns (default for hr/nohr: the tree release features "
            "when all are present; otherwise every numeric column except meta, label and person)"
        ),
    )
    tr.add_argument("--label-col", default="y4")
    tr.add_argument("--seeds", default="0,1,2")
    tr.add_argument("--window-epochs", type=int, default=960)
    tr.add_argument("--tcn-steps", type=int, default=400)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--hmm-gamma", type=float, default=0.25)
    tr.add_argument("--gate-mode", default="two_regime", choices=("hysteresis", "two_regime", "offset"))
    tr.add_argument("--tau-enter", type=float, default=0.65)
    tr.add_argument("--tau-stay", type=float, default=0.45)
    tr.add_argument("--min-bout-epochs", type=int, default=20)
    tr.add_argument("--threads", type=int, default=4)
    tr.set_defaults(handler=_xylem_train)

    pr = sub.add_parser("predict", help="score raw recordings (--recording) or feature tables")
    pr.add_argument("bundle", help="path to xylem bundle directory")
    pr.add_argument("inputs", nargs="+", help="recording files (with --recording) or feature tables")
    pr.add_argument("-o", "--output", required=True, help="output CSV path (or directory for multiple inputs)")
    pr.add_argument("--recording", action="store_true", help="inputs are raw accelerometer files")
    add_gravity_argument(pr, needs_recording=True)
    pr.add_argument(
        "--heart-rate",
        nargs="+",
        default=None,
        help="optional heart-rate CSV(s) (t, bpm) for --recording (one per input, matched positionally)",
    )
    pr.add_argument("--gate-mode", choices=("hysteresis", "two_regime", "offset"), default=None)
    pr.add_argument("--self-filter", action="store_true", help="remove steady narrow-band vibration lines before scoring")
    pr.add_argument("--tau-enter", type=float, default=None)
    pr.add_argument("--tau-stay", type=float, default=None)
    pr.add_argument("--min-bout-epochs", type=int, default=None)
    pr.set_defaults(handler=_xylem_predict)

    ev = sub.add_parser("evaluate", help="evaluate nocturnal/24h PSG or zero-nap rolling trajectories")
    ev.add_argument("-o", "--output", required=True, help="output directory for evaluation tables")
    ev.add_argument("--bundle", help="path to xylem bundle directory")
    ev.add_argument("--table", help="labeled PSG feature table (.parquet or .csv)")
    ev.add_argument("--label-col", default="y4")
    ev.add_argument(
        "--zero-nap-manifest",
        help="CSV with columns (date, wearer, device, path) for 24h zero-nap rolling trajectory metrics",
    )
    ev.add_argument("--horizons", default="1,3,7,14,30", help="rolling day horizons (default: 1,3,7,14,30)")
    ev.set_defaults(handler=_xylem_evaluate)

    pub = sub.add_parser("publish", help="export a clean Hub-ready release bundle")
    pub.add_argument("bundle", help="trained xylem bundle directory")
    pub.add_argument("-o", "--output", required=True, help="release output directory")
    pub.set_defaults(handler=_xylem_publish)

    exp = sub.add_parser(
        "export",
        help="export portable Swift/Kotlin/C runtime files (m_sw_trees.json, tcn_weights.bin, xylem_runtime.json)",
    )
    exp.add_argument("bundle", help="trained xylem bundle directory")
    exp.add_argument("-o", "--output", required=True, help="portable export output directory")
    exp.add_argument("--golden-table", help="optional feature table to generate golden_parity.json test vectors")
    exp.add_argument("--golden-epochs", type=int, default=240, help="max epochs in golden_parity.json (default: 240)")
    exp.set_defaults(handler=_xylem_export)
