"""Score boosted and independent chains of small BiDozes at every chain length, next to v0.3.0 F2 on the same fold.

For a chain truncated after M members, the probabilities are
  boost:       softmax(nu * sum of the members' blended logits),
  independent: mean over members of softmax(member's blended logits).
With a base model (test_logits/base.npz), boost adds the base's log-probabilities to the sum, and
independent counts the base's probabilities as one more model in the mean.
v0.3.0 F2 x1 (seed 0) and x3 (seeds 0-2) are scored by the v0.3.0 scoring (8 h windows every 120 epochs,
taper-weighted probability average, seeds averaged).
Decoding as v0.3.0: sleep when the summed sleep probability >= 0.5; stages divided by the fold's adult stage divisor.
Metrics per night against scorer 1, then the mean over nights, per cohort.

Usage: chain_eval.py --run <results run dir> --fold K --chains <chain dir> [...] -> <run>/tables/curve_f<K>.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

TREE_RUN = Path("/home/eric/Engineering/Work/autopisces/sleep-models/bidoze/results/2026-11-02-tree-features-bidoze")
V030 = Path("/home/eric/Engineering/Work/autopisces/sleep-models/bidoze/results/2026-11-27-bidoze-v030")
sys.path.insert(0, str(V030 / "setup"))
import score as v030  # noqa: E402

COHORTS = {"BiDozeSleepAccelFold": "SleepAccel", "BiDozeWearanizeFold": "Wearanize+", "BiDozeAAUWSSFold": "AAUWSS",
           "SleepAccel-Clinical": "SleepAccel-Clinical"}


def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    labels = np.union1d(a, b)
    if len(labels) < 2:
        return np.nan
    po = np.mean(a == b)
    pe = sum(np.mean(a == k) * np.mean(b == k) for k in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def night_metrics(P: np.ndarray, y: np.ndarray, scored: np.ndarray, divisor: np.ndarray) -> dict:
    P, y = P[scored], y[scored]
    sleep = P[:, 1:4].sum(1) >= P[:, 0]
    stage = np.where(sleep, 1 + (P[:, 1:4] / divisor[1:4]).argmax(1), 0)
    ts = y > 0
    return dict(kappa_sw=kappa(ts, sleep), kappa4=kappa(y, stage), sleep_sensitivity=sleep[ts].mean(),
                wake_specificity=(~sleep[~ts]).mean(), tst_error_min=(sleep.sum() - ts.sum()) * 0.5)


def load_labels(cache: Path, names):
    out = {}
    for name in names:
        dataset, subject = name.split("_", 1) if not name.startswith("SleepAccel-Clinical") else (
            "SleepAccel-Clinical", name[len("SleepAccel-Clinical_"):])
        x, y, raw = v030.load(cache / f"{dataset}_subject_{subject}_features.npz")
        gap = x[:, -1, 0] >= 1
        out[name] = (x, y, (y >= 0) & ~gap & (raw != -3))
    return out


def tree_reference(arm: str, fold: int, data) -> tuple[dict, int]:
    """Out-of-fold probabilities of the 2026-11-02 BiDoze on tree features (F2 x3, seeds averaged), on the cache's
    epochs (NaN where it has none), and the parameters of its 3 seed models."""
    from arcasleep_bidoze.model import BiDozeNetModel
    import jax

    d = pd.read_parquet(TREE_RUN / "analysis" / f"bidoze_{arm}.parquet")
    d = d[d.fold == fold]
    out = {}
    for name, (x, _, _) in data.items():
        cohort = "SleepAccel" if name.startswith("BiDozeSleepAccel") else "wearanize"
        sub = d[(d.cohort == cohort) & (d.subject.astype(str) == name.split("_", 1)[1])]
        P = np.full((len(x), 5), np.nan)
        e = sub.epoch.to_numpy()
        keep = e < len(x)
        P[e[keep], :4] = sub[["p_wake", "p_light", "p_deep", "p_rem"]].to_numpy()[keep]
        P[e[keep], 4] = 0.0
        out[name] = P
    model = BiDozeNetModel.loadz(next((TREE_RUN / "run" / arm / f"f{fold}_s0").rglob("*.pisces")))
    n = sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(model.params))
    return out, 3 * n


def cohort_of(name: str) -> str:
    return next(c for p, c in COHORTS.items() if name.startswith(p))


def f2_probabilities(fold: int, data, seeds=(0, 1, 2)) -> dict:
    """Per-seed v0.3.0 probabilities of each recording (taper-weighted probability average)."""
    import jax
    import jax.numpy as jnp
    from arcasleep.predict import window_starts, window_taper
    from arcasleep_bidoze.model import BiDozeNetModel

    models = [BiDozeNetModel.loadz(V030 / f"run/f{fold}_s{s}/B/model_outputs/model_fold{fold}_seed_{s}.pisces")
              for s in seeds]
    module = models[0].module
    jit = jax.jit(lambda p, xb: module.apply({"params": p}, xb, jnp.ones(xb.shape[:2], jnp.float32), train=False))
    taper = window_taper(v030.L)
    out = {}
    for name, (x, _, _) in data.items():
        n = len(x)
        starts = np.array(sorted(set(window_starts(n, v030.L, v030.STEP))))
        lg = v030.window_logits(models, jit, x, starts)
        out[name] = np.stack([v030.blend(lg[s], starts, n, taper)[1] for s in range(len(models))])
    return out


def chain_probabilities(chain: Path, names, n_members: int, arm: str, nu: float, fixed: dict) -> dict:
    """``(members, probabilities)`` after each chain length 1..n_members."""
    # boost: acc sums logits (the base's log-probabilities, then nu * each member's logits);
    # independent: acc sums probabilities (the base's, then each member's), averaged over n_avg models
    acc = {name: np.zeros((len(fixed[name][0]), 4)) for name in names}
    n_avg = 0
    if (chain / "test_logits" / "base.npz").exists():
        with np.load(chain / "test_logits" / "base.npz") as z:
            base = {name: z[name].astype(np.float64) for name in names}
        acc = {name: base[name] if arm == "boost" else softmax(base[name], axis=1) for name in names}
        n_avg = 1
        yield 0, {name: np.concatenate([softmax(base[name], axis=1), np.zeros((len(base[name]), 1))], axis=1)
                  for name in names}
    for m in range(n_members):
        with np.load(chain / "test_logits" / f"m{m:03d}.npz") as z:
            for name in names:
                lg = z[name].astype(np.float64)
                acc[name] += nu * lg if arm == "boost" else softmax(lg, axis=1)
        n_avg += 1
        probs = {}
        for name in names:
            P4 = softmax(acc[name], axis=1) if arm == "boost" else acc[name] / n_avg
            probs[name] = np.concatenate([P4, np.zeros((len(P4), 1))], axis=1)
        yield m + 1, probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--chains", type=Path, nargs="+", required=True)
    ap.add_argument("--cohorts", nargs="+", default=["SleepAccel", "Wearanize+"])
    ap.add_argument("--gap-caches", type=Path, nargs="*", default=[],
                    help="other caches (e.g. tree features): an epoch is scored only if present in every one")
    ap.add_argument("--tree-refs", nargs="*", default=[], help="2026-11-02 tree-feature BiDoze arms, e.g. tree_hr-weaver")
    ap.add_argument("--every", type=int, default=1, help="score every k-th chain length (and the last)")
    args = ap.parse_args()
    cache = args.run / "setup/cache"
    divisor = pd.read_csv(V030 / "tables/divisors_cv.csv").set_index("phase").loc[args.fold].to_numpy()
    names = sorted(n for n in json.loads((args.chains[0] / "recordings.json").read_text())["test"]
                   if cohort_of(n) in args.cohorts)
    data = load_labels(cache, names)
    for other in args.gap_caches:
        for name, (x, y, scored) in data.items():
            ox = load_labels(other, [name])[name][0]
            present = np.zeros(len(x), bool)
            present[: len(ox)] = ox[: len(x), -1, 0] < 1
            data[name] = (x, y, scored & present)
    refs = {arm: tree_reference(arm, args.fold, data) for arm in args.tree_refs}
    for arm, (P, _) in refs.items():
        for name, (x, y, scored) in data.items():
            data[name] = (x, y, scored & ~np.isnan(P[name][:, 0]))
    rows = []

    def record(arm, label, members, params, probs):
        for name in names:
            _, y, scored = data[name]
            rows.append(dict(arm=arm, chain=label, members=members, total_params=params, cohort=cohort_of(name),
                             night=name, **night_metrics(probs[name], y, scored, divisor)))

    f2_file = args.run / "tables" / f"f2_probs_f{args.fold}.npz"
    if f2_file.exists():
        with np.load(f2_file) as z:
            f2 = {n: z[n] for n in names}
    else:
        f2 = f2_probabilities(args.fold, data)
        f2_file.parent.mkdir(exist_ok=True)
        np.savez_compressed(f2_file, **f2)
    record("v030", "F2 x1 (seed 0)", 1, 2_196_792, {n: f2[n][0] for n in names})
    record("v030", "F2 x3", 3, 3 * 2_196_792, {n: f2[n].mean(0) for n in names})
    for arm, (P, params) in refs.items():
        record("tree-features", f"F2 x3 {arm} (Nov 2, no AAUWSS)", 3, params, P)

    for chain in args.chains:
        a = json.loads((chain / "args.json").read_text())
        members = [json.loads(line) for line in (chain / "members.jsonl").read_text().splitlines()]
        total = np.cumsum([m["n_params"] for m in members])
        n = len(members)
        label = chain.name
        for m, probs in chain_probabilities(chain, names, n, a["arm"], float(a["nu"]), data):
            if m % args.every == 0 or m == n:
                record(a["arm"], label, m, int(total[m - 1]) if m else 0, probs)
    per = pd.DataFrame(rows)
    out = args.run / "tables"
    per.to_csv(out / f"curve_per_night_f{args.fold}.csv", index=False)
    curve = per.groupby(["arm", "chain", "members", "total_params", "cohort"]).agg(
        nights=("night", "size"), **{k: (k, "mean") for k in
                                     ("kappa4", "kappa_sw", "sleep_sensitivity", "wake_specificity", "tst_error_min")}
    ).reset_index()
    curve.to_csv(out / f"curve_f{args.fold}.csv", index=False)
    pd.set_option("display.width", 250)
    print(curve.round(4).to_string())


if __name__ == "__main__":
    main()
