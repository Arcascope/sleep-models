"""4-class whole-night staging on MESA: XylemTCN on features, with or without the heart-rate encoder.

--arch xtcn    engineered features -> XylemTCN (n_out = 4, no wake gate, no HMM)
--arch hybrid  heart-rate encoder (arcasleep_xylem.ihr_encoder) on the encoder input, its 768
               outputs per epoch concatenated with the features -> XylemTCN

Features are robust-scaled (median / IQR fitted on train, clipped ±5, NaN -> 0); train-time
Gaussian noise (σ = --noise) on present epochs. Loss: mean cross-entropy over scored epochs.
AdamW with warmup + cosine decay, gradient clip 1.0. The checkpoint with the best validation κ
(argmax) is scored on test; probabilities go to OUT/probs.npz.

Usage: python xylem/experiments/ihr_encoder/train.py --arch hybrid CACHE FEATURES.parquet SPLIT.json OUT [...]
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from arcasleep_xylem.ihr_encoder import HIGH_RES_CHANNELS, SAMPLES_PER_EPOCH, HybridTCN
from arcasleep_xylem.tcn import FeatureScaler, TCNConfig

N_EPOCH = 1800
META = ["cohort", "person", "subject", "epoch", "y4"]
CLASSES = ["wake", "light", "deep", "rem"]


def kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n**2
    return float((po - pe) / (1 - pe))


def confusion(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = y >= 0
    cm = np.zeros((4, 4), np.int64)
    np.add.at(cm, (y[m], pred[m]), 1)
    return cm


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    """Pooled accuracy / κ over scored epochs, per-night means, per-class recall and precision."""
    cm = confusion(pred, y)
    nights_acc, nights_k = [], []
    for p_, y_ in zip(pred, y):
        mm = y_ >= 0
        if mm.sum() == 0:
            continue
        c = confusion(p_, y_)
        nights_acc.append(np.trace(c) / c.sum())
        nights_k.append(kappa(c) if len(np.unique(y_[mm])) > 1 else np.nan)
    rec = cm.diagonal() / cm.sum(1)
    prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "kappa": kappa(cm),
        "night_accuracy_mean": float(np.mean(nights_acc)),
        "night_accuracy_sd": float(np.std(nights_acc)),
        "night_kappa_mean": float(np.nanmean(nights_k)),
        "night_kappa_sd": float(np.nanstd(nights_k)),
        "recall": dict(zip(CLASSES, map(float, rec))),
        "precision": dict(zip(CLASSES, map(float, prec))),
        "confusion_ref_rows": cm.tolist(),
        "n_nights": len(nights_acc),
        "n_epochs": int((y >= 0).sum()),
    }


def load(cache: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(cache.glob("mesa_*.npz"))
    ids = np.array([int(f.stem.split("_")[1]) for f in files])
    hr = np.empty((len(files), N_EPOCH * SAMPLES_PER_EPOCH, HIGH_RES_CHANNELS), np.float16)
    y = np.empty((len(files), N_EPOCH), np.int8)
    for i, f in enumerate(files):
        d = np.load(f)
        hr[i], y[i] = d["high_res"], d["y"]
    return ids, hr, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("xtcn", "hybrid"), required=True)
    ap.add_argument("cache", type=Path)
    ap.add_argument("features", type=Path)
    ap.add_argument("split", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument(
        "--noise", type=float, default=0.1, help="Gaussian noise on scaled features (train)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-only", action="store_true", help="skip training; score OUT/best.pkl")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ids, hr, y = load(a.cache)
    pos = {f"{s:04d}": i for i, s in enumerate(ids)}
    split = json.load(open(a.split))
    tr, va, te = (np.array([pos[f"{s:04d}"] for s in split[k]]) for k in ("train", "val", "test"))

    df = pd.read_parquet(a.features)
    fcols = [c for c in df.columns if c not in META]
    trmask = df.subject.isin({f"{s:04d}" for s in split["train"]}).to_numpy()
    scaler = FeatureScaler.fit(df.loc[trmask, fcols].to_numpy(np.float64))
    feats = np.zeros((len(ids), N_EPOCH, len(fcols)), np.float32)
    present = np.zeros((len(ids), N_EPOCH), bool)
    for sid, g in df.groupby("subject", sort=False):
        i, n = pos[sid], len(g)
        feats[i, :n] = scaler.transform(g[fcols].to_numpy(np.float64))
        present[i, :n] = True
    use_enc = a.arch == "hybrid"
    if not use_enc:
        hr = np.zeros((len(ids), 1, HIGH_RES_CHANNELS), np.float16)
    print(
        f"{a.arch}: {len(fcols)} features, train {len(tr)} val {len(va)} test {len(te)}", flush=True
    )

    model = HybridTCN(TCNConfig(d_model=a.d_model, n_out=4), use_enc)
    key = jax.random.PRNGKey(a.seed)
    hr0 = (
        jnp.zeros((1, N_EPOCH * SAMPLES_PER_EPOCH, HIGH_RES_CHANNELS))
        if use_enc
        else jnp.zeros((1, 1, 3))
    )
    v = model.init(key, hr0, jnp.zeros((1, N_EPOCH, len(fcols))), jnp.ones((1, N_EPOCH), bool))
    params, bstats = v["params"], v.get("batch_stats", {})
    print("params", sum(x.size for x in jax.tree_util.tree_leaves(params)), flush=True)
    spe = len(tr) // a.batch
    total = spe * a.epochs
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, min(300, total // 10), total, a.lr * 0.01)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=a.wd))
    opt = tx.init(params)

    def fwd(p, bs, h, f, pr, train, rng=None):
        vars_ = {"params": p, "batch_stats": bs}
        kw = {"rngs": {"dropout": rng}} if train else {}
        if use_enc and train:
            out, upd = model.apply(
                vars_, h.astype(jnp.float32), f, pr, train=True, mutable=["batch_stats"], **kw
            )
            return out, upd["batch_stats"]
        return model.apply(vars_, h.astype(jnp.float32), f, pr, train=train, **kw), bs

    @jax.jit
    def step(p, bs, opt, h, f, pr, yb, rng):
        rng, nk = jax.random.split(rng)
        f = f + a.noise * jax.random.normal(nk, f.shape) * pr[..., None]

        def loss_fn(p):
            logits, nbs = fwd(p, bs, h, f, pr, True, rng)
            m = yb >= 0
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, jnp.maximum(yb, 0))
            return (ce * m).sum() / jnp.maximum(m.sum(), 1), nbs

        (loss, nbs), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
        u, opt = tx.update(g, opt, p)
        return optax.apply_updates(p, u), nbs, opt, loss

    @jax.jit
    def infer_prob(p, bs, h, f, pr):
        return jax.nn.softmax(fwd(p, bs, h, f, pr, False)[0], -1)

    def hb(j):
        return jnp.asarray(hr[j]) if use_enc else jnp.zeros((len(j), 1, 3))

    def predict_prob(idx, p, bs):
        out = []
        for i in range(0, len(idx), 4):
            j = idx[i : i + 4]
            out.append(
                np.asarray(infer_prob(p, bs, hb(j), jnp.asarray(feats[j]), jnp.asarray(present[j])))
            )
        return np.concatenate(out)

    rng = np.random.default_rng(a.seed)
    best, log, t0 = -1.0, [], time.time()
    for ep in range(1, 0 if a.eval_only else a.epochs + 1):
        order = rng.permutation(tr)
        losses = []
        for s in range(spe):
            j = np.sort(order[s * a.batch : (s + 1) * a.batch])
            key, sk = jax.random.split(key)
            params, bstats, opt, loss = step(
                params,
                bstats,
                opt,
                hb(j),
                jnp.asarray(feats[j]),
                jnp.asarray(present[j]),
                jnp.asarray(y[j]),
                sk,
            )
            losses.append(loss)
        row = {
            "epoch": ep,
            "loss": float(np.mean(jax.device_get(losses))),
            "min": (time.time() - t0) / 60,
        }
        if ep % a.eval_every == 0 or ep == a.epochs:
            mv = metrics(predict_prob(va, params, bstats).argmax(-1), y[va])
            row.update(val_acc=mv["accuracy"], val_kappa=mv["kappa"])
            if mv["kappa"] > best:
                best = mv["kappa"]
                pickle.dump(
                    {"params": jax.device_get(params), "batch_stats": jax.device_get(bstats)},
                    open(a.out / "best.pkl", "wb"),
                )
                row["best"] = True
        log.append(row)
        print(json.dumps(row), flush=True)

    ck = pickle.load(open(a.out / "best.pkl", "rb"))
    pv = predict_prob(va, ck["params"], ck["batch_stats"])
    pt = predict_prob(te, ck["params"], ck["batch_stats"])
    np.savez_compressed(a.out / "probs.npz", val=pv, test=pt)
    if a.eval_only and (a.out / "results.json").exists():
        log = json.load(open(a.out / "results.json"))["log"]
    res = {
        "args": {k: str(v) for k, v in vars(a).items()},
        "features": fcols,
        "val": metrics(pv.argmax(-1), y[va]),
        "test": metrics(pt.argmax(-1), y[te]),
        "log": log,
    }
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    t = res["test"]
    print(
        f"TEST  acc {t['accuracy']:.3f}  kappa {t['kappa']:.3f}  recall {t['recall']}", flush=True
    )


if __name__ == "__main__":
    main()
