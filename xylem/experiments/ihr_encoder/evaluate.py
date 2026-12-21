"""Score the heart-rate resolution runs: hybrid vs features-only TCN at each resolution.

For each (arch, resolution): single-seed test κ, mean ± SD over seeds, and the 3-seed average
(mean softmax probabilities, then argmax) with pooled accuracy / κ, per-night κ and per-class
recall. Contrasts on the 3-seed averages, pooled κ, with 95% intervals from resampling test nights
(5,000 draws, the same draws for every contrast):
  - encoder gain: hybrid − each features-only arm (``xtcn``; ``xtcn92``, the hybrid's size, when
    its runs exist) at each resolution;
  - resolution cost: 1s − beat and 5s − beat within each arch.

Usage: python xylem/experiments/ihr_encoder/evaluate.py RUN_DIR CACHE SPLIT.json OUT.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from train import confusion, kappa, metrics

ARCHS = ("xtcn", "xtcn92", "hybrid")
BASELINES = ("xtcn", "xtcn92")
RES = ("beat", "1s", "5s")
SEEDS = (0, 1, 2)
CLASSES_ORDER = ("wake", "light", "deep", "rem")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("split", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--draws", type=int, default=5000)
    a = ap.parse_args()

    test = json.load(open(a.split))["test"]
    y = np.stack([np.load(a.cache / f"mesa_{int(s):04d}.npz")["y"] for s in test]).astype(np.int64)
    n = len(test)
    draws = np.random.default_rng(0).integers(0, n, size=(a.draws, n))

    def contrast(h: np.ndarray, x: np.ndarray) -> dict:
        boot = np.array([kappa(h[j].sum(0)) - kappa(x[j].sum(0)) for j in draws])
        return {
            "delta_kappa": kappa(h.sum(0)) - kappa(x.sum(0)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        }

    res: dict = {
        "n_test_nights": n,
        "n_scored_epochs": int((y >= 0).sum()),
        "arms": {},
        "encoder_gain": {},
        "resolution_cost": {},
    }
    cms: dict[tuple[str, str], np.ndarray] = {}
    archs = [x for x in ARCHS if (a.run_dir / f"{x}_beat_s0" / "results.json").exists()]
    for arch in archs:
        for r in RES:
            probs, single = [], []
            for s in SEEDS:
                d = a.run_dir / f"{arch}_{r}_s{s}"
                probs.append(np.load(d / "probs.npz")["test"])
                single.append(json.load(open(d / "results.json"))["test"]["kappa"])
            pred = np.mean(probs, 0).argmax(-1)
            cms[(arch, r)] = np.stack([confusion(pred[i], y[i]) for i in range(n)])
            res["arms"][f"{arch}_{r}"] = {
                "single_seed_kappa": single,
                "mean_seed_kappa": float(np.mean(single)),
                "sd_seed_kappa": float(np.std(single, ddof=1)),
                "avg3": metrics(pred, y),
            }
    for base in [b for b in BASELINES if b in archs]:
        for r in RES:
            res["encoder_gain"][f"{r}_vs_{base}"] = contrast(cms[("hybrid", r)], cms[(base, r)])
    for arch in archs:
        for r in RES[1:]:
            res["resolution_cost"][f"{arch}_{r}_vs_beat"] = contrast(
                cms[(arch, r)], cms[(arch, "beat")]
            )
    json.dump(res, open(a.out, "w"), indent=1)

    print(
        f"{'arm':<14}{'seeds κ':>24}{'mean±SD':>16}{'avg3 acc':>10}{'avg3 κ':>9}{'night κ':>9}  recall W/L/D/R"
    )
    for k, v in res["arms"].items():
        m = v["avg3"]
        rec = "/".join(f"{m['recall'][c]:.2f}" for c in CLASSES_ORDER)
        print(
            f"{k:<14}{' '.join(f'{s:.3f}' for s in v['single_seed_kappa']):>24}"
            f"{v['mean_seed_kappa']:>10.3f}±{v['sd_seed_kappa']:.3f}{m['accuracy']:>10.3f}{m['kappa']:>9.3f}"
            f"{m['night_kappa_mean']:>9.3f}  {rec}"
        )
    for group in ("encoder_gain", "resolution_cost"):
        for k, g in res[group].items():
            print(
                f"{group} {k}: {g['delta_kappa']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"
            )


if __name__ == "__main__":
    main()
