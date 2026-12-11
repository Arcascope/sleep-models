"""A chain of small BiDozes trained by gradient boosting in logit space, or the same members trained alone.

``boost``: member m is fitted with the windowed balanced loss on F + f_m, where F is the frozen sum
nu * (f_0 + ... + f_{m-1}) of the earlier members' scoring-time logits, and is then added as nu * f_m.
``independent``: every member is fitted alone (F = 0); the members are combined by averaging probabilities.

Each member draws its windows from a random share of the fit recordings, starts with a zero output layer and
early-stops on the eval share's class-averaged cross-entropy of F + nu * f_m. After fitting, a member scores every fit, eval and
test recording whole: 8 h windows every 120 epochs, logits blended with the Hann taper, as the v0.3.0 scoring does.
The fit and eval scores are added to F; the test scores are saved per member, so a chain of any length is scored
from the saved files without retraining.

Usage: boost.py --setup <v0.3.0 setup/config> --cache <cache dir> --out <dir> --fold K|final --arm boost|independent
       --d-model D --layers L --heads H [--nu 0.5] [--budget 6591000] [--seed 0] [--subsample 0.7]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import log_softmax
from flax import serialization
from flax.core import unfreeze

from arcasleep.data.batching import pad_pooled, recording_input
from arcasleep.data.bundle import CacheBundle
from arcasleep.data.cache import discover_cached_subjects
from arcasleep.data.constants import GAP_LABEL
from arcasleep.data.weak_labels import label_recording
from arcasleep.evaluation.staging_metrics import cohen_kappa_from_confusion
from arcasleep.models import get_family
from arcasleep.predict import window_starts, window_taper
from arcasleep.training.balanced import Patience, Plateau, selection_confusion, weighted_balanced_cross_entropy
from arcasleep.training.config import RunConfig
from arcasleep.training.folds import build_dataset_index, build_folds
from arcasleep.training.windows import WindowMix, WindowRecording, WindowSampler
from arcasleep_bidoze.model.definition import grouped_logits, sleep_wake_stage_map
from arcasleep_bidoze.training import fit_eval_split, recording_weights
from member import BoostMember, MemberConfig, parameter_breakdown

STEP = 120
SCORE_BATCH = 8
LR_DROP_FACTOR = 10.0 ** 0.5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--setup", type=Path, required=True, help="directory with inputs/model/cv-fK/training-s0-fK json")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fold", required=True,
                   help="0-4: a CV fold (cv-fK.json, training-s0-fK.json); final: all training sets (cv-final.json, "
                        "training-final-s0.json)")
    p.add_argument("--arm", choices=("boost", "independent"), required=True)
    p.add_argument("--d-model", type=int, required=True)
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--heads", type=int, required=True)
    p.add_argument("--d-ff", type=int, default=0, help="feed-forward width (default 2 * d_model)")
    p.add_argument("--conv-width", type=int, default=0, help="conv bank width (default d_model)")
    p.add_argument("--conv-kernels", type=int, nargs="+", default=[3, 7, 31, 63])
    p.add_argument("--input-proj", type=int, default=0, help="project the input features to this many first")
    p.add_argument("--chain-input", action="store_true", help="members read the chain's stage log-probabilities")
    p.add_argument("--nu", type=float, default=0.5)
    p.add_argument("--budget", type=int, default=6_591_000, help="stop once the members' total parameters reach this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--subsample", type=float, default=0.7)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-member", type=float, default=1e-3, help="learning rate of members after the first")
    p.add_argument("--warm-start", action="store_true",
                   help="start each member after the first from the previous member's weights, output layer zeroed")
    p.add_argument("--lr-drop-steps", type=int, default=350)
    p.add_argument("--stop-steps", type=int, default=700)
    p.add_argument("--smoothing-steps", type=int, default=350)
    p.add_argument("--max-steps", type=int, default=6000)
    p.add_argument("--kind", choices=("bidoze", "unet"), default="bidoze")
    p.add_argument("--unet-c", type=int, default=8, help="U-Net base filters (C_U)")
    p.add_argument("--unet-blocks", type=int, default=6, help="U-Net encoder blocks; 2**blocks must divide the window")
    p.add_argument("--unet-kernel-t", type=int, default=16)
    p.add_argument("--unet-kernel-f", type=int, default=3)
    p.add_argument("--unet-head", type=int, default=32)
    p.add_argument("--contexts", type=int, nargs="+", default=[0],
                   help="member m sees at most contexts[m %% len] epochs at once (0: the whole window)")
    p.add_argument("--base", type=Path, default=None,
                   help="a BiDoze .pisces model whose log-probabilities start the chain (F_0)")
    p.add_argument("--member-data", choices=("fit", "eval"), default="fit",
                   help="eval: members train on --eval-train-share of the eval share and stop on the rest")
    p.add_argument("--eval-train-share", type=float, default=0.6)
    p.add_argument("--conv-only", action="store_true", help="members have no transformer and no fusion")
    p.add_argument("--feature-share", type=float, default=1.0,
                   help="each member reads a random share of the input feature rows (1: all)")
    p.add_argument("--correct-every", type=int, default=0,
                   help="after every k-th member (from the second), fine-tune all members together (0: never)")
    p.add_argument("--correct-lr", type=float, default=3e-4)
    p.add_argument("--correct-max-steps", type=int, default=3000)
    return p.parse_args()


def member_config(args) -> MemberConfig:
    return MemberConfig(
        d_model=args.d_model, layers=args.layers, heads=args.heads, d_ff=args.d_ff or 2 * args.d_model,
        conv_kernels=tuple(args.conv_kernels), conv_width=args.conv_width, input_proj=args.input_proj,
        chain_input=args.chain_input, conv_only=args.conv_only, kind=args.kind, unet_c=args.unet_c,
        unet_blocks=args.unet_blocks, unet_kernel_t=args.unet_kernel_t, unet_kernel_f=args.unet_kernel_f,
        unet_head=args.unet_head,
    )


def load_recordings(refs, paths, training) -> tuple[list[WindowRecording], list]:
    """Pooled input and PSG-only targets of each ref, one cache file at a time."""
    recordings, kept = [], []
    for ref in refs:
        bundle = CacheBundle.from_npz(paths[ref])
        y = bundle.y_for_n_classes(4)[0]
        targets = label_recording(y, None, [], training.weak_label_weights)
        x = recording_input(bundle.X[0], y.shape[0], 1).astype(np.float32)
        if ((targets.labels >= 0) & (targets.weights > 0)).any():
            recordings.append(WindowRecording(x, targets))
            kept.append(ref)
    return recordings, kept


class Scorer:
    """Whole-recording, taper-blended logits of one member, as the v0.3.0 scoring computes them."""

    def __init__(self, module, window: int):
        self.window = window
        self.taper = window_taper(window)
        self.apply = jax.jit(lambda params, xb, cb: module.apply({"params": params}, xb, cb, train=False))

    def __call__(self, params, x: np.ndarray, chain: np.ndarray) -> np.ndarray:
        """``(n, 4)`` blended stage logits; 0 on absent epochs. ``chain`` ``(n, 4)`` is the chain's logits."""
        n, L = x.shape[0], self.window
        starts = np.array(sorted(set(window_starts(n, L, STEP))))
        total = np.zeros((n, 4))
        weight = np.zeros(n)
        for i in range(0, len(starts), SCORE_BATCH):
            ss = starts[i : i + SCORE_BATCH]
            xb = np.stack([pad_pooled(x[s : s + L], L) for s in ss])
            cb = offset_windows([chain], np.zeros(len(ss), int), ss, L)[..., :4]
            if len(ss) < SCORE_BATCH:  # one compiled shape
                xb = np.concatenate([xb, np.repeat(xb[-1:], SCORE_BATCH - len(ss), axis=0)])
                cb = np.concatenate([cb, np.repeat(cb[-1:], SCORE_BATCH - len(ss), axis=0)])
            lg = np.asarray(self.apply(params, jnp.asarray(xb), jnp.asarray(cb)))[: len(ss), :, :4]
            for s, w in zip(ss, lg):
                v = min(n - s, L)
                total[s : s + v] += w[:v] * self.taper[:v, None]
                weight[s : s + v] += self.taper[:v]
        out = total / weight[:, None]
        out[x[:, -1, 0] >= 1.0] = 0.0
        return out.astype(np.float32)


class BaseScorer:
    """Log of a BiDoze model's taper-weighted probability average over 8 h windows every 120 epochs (the v0.3.0
    scoring); 0 on absent epochs."""

    def __init__(self, path: Path, window: int):
        from arcasleep_bidoze.model import BiDozeNetModel
        from scipy.special import softmax

        self.softmax = softmax
        self.model = BiDozeNetModel.loadz(path)
        module = self.model.module
        self.apply = jax.jit(lambda p, xb: module.apply({"params": p}, xb, jnp.ones(xb.shape[:2], jnp.float32),
                                                       train=False))
        self.window = window
        self.taper = window_taper(window)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n, L = x.shape[0], self.window
        starts = np.array(sorted(set(window_starts(n, L, STEP))))
        total = np.zeros((n, 5))
        weight = np.zeros(n)
        for i in range(0, len(starts), 2):
            ss = starts[i : i + 2]
            xb = np.stack([pad_pooled(x[s : s + L], L) for s in ss])
            lg = np.asarray(self.apply(self.model.params, jnp.asarray(xb)))
            for s, w in zip(ss, lg):
                v = min(n - s, L)
                total[s : s + v] += self.softmax(w[:v].astype(np.float64), axis=1) * self.taper[:v, None]
                weight[s : s + v] += self.taper[:v]
        out = np.log(np.maximum(total[:, :4] / weight[:, None], 1e-8))
        out[x[:, -1, 0] >= 1.0] = 0.0
        return out.astype(np.float32)


def chain_sum(scorers: list, members: list, nu: float, x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """``base + nu * (f_0 + ... + f_m)`` on one recording, member i scored by ``scorers[i]``."""
    zero = np.zeros((len(x), 4), np.float32)
    return base + sum(nu * sc(p, x, zero) for sc, p in zip(scorers, members))


def offset_windows(cache: list[np.ndarray], recordings: np.ndarray, starts: np.ndarray, window: int) -> np.ndarray:
    """``(B, window, 5)`` slices of the per-recording offsets; 0 in the gap column and past a recording's end."""
    out = np.zeros((len(starts), window, 5), np.float32)
    for i, (r, s) in enumerate(zip(recordings, starts)):
        part = cache[int(r)][s : s + window]
        out[i, : len(part), :4] = part
    return out


def zero_output_layer(params):
    params = unfreeze(params)
    params["head_logits"]["kernel"] = jnp.zeros_like(params["head_logits"]["kernel"])
    params["head_logits"]["bias"] = jnp.zeros_like(params["head_logits"]["bias"])
    return params


def fit_member(module, cfg, args, training, sampler, eval_batch, eval_offsets, member_seed: int, member_index: int,
               log, start_params=None) -> tuple:
    """One member: windowed balanced loss on offset + f, early-stopped on the eval loss of offset + nu f."""
    nu = args.nu if args.arm == "boost" else 1.0
    rng = np.random.default_rng(member_seed)
    key = jax.random.PRNGKey(member_seed)
    key, init_key, drop_key = jax.random.split(key, 3)
    x0 = jnp.zeros((1, *sampler.input_shape), jnp.float32)
    c0 = jnp.zeros((*x0.shape[:2], 4), jnp.float32)
    params = module.init({"params": init_key, "dropout": drop_key}, x0, c0, train=False)["params"]
    if start_params is not None:
        params = start_params
    params = zero_output_layer(params)
    n_params = sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(params))

    tx = optax.inject_hyperparams(optax.adamw)(learning_rate=args.lr, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0)
    opt_state = tx.init(params)
    groups = sleep_wake_stage_map(4)
    beta = training.balance_beta

    @jax.jit
    def step(params, opt_state, xb, ob, yb, wb, sb, k):
        def loss_fn(p):
            logits = module.apply({"params": p}, xb, ob[..., :4], train=True, rngs={"dropout": k}) + ob
            log_probs = grouped_logits(jax.nn.log_softmax(logits, axis=-1), groups)
            return weighted_balanced_cross_entropy(logits, yb, wb, sb, log_probs, 5, beta)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def eval_logits(params, xb, cb):
        return module.apply({"params": params}, xb, cb, train=False)

    def evaluate(params) -> tuple[float, float]:
        """Eval share's class-averaged cross-entropy and 4-stage kappa of offset + nu f."""
        cm = np.zeros((4, 5), dtype=np.int64)
        ce_sum, ce_n = np.zeros(4), np.zeros(4)
        for i in range(0, eval_batch.x.shape[0], 4):
            sl = slice(i, i + 4)
            lg = nu * np.asarray(eval_logits(params, jnp.asarray(eval_batch.x[sl]),
                                             jnp.asarray(eval_offsets[sl][..., :4]))) + eval_offsets[sl]
            y = eval_batch.labels[sl]
            cm += selection_confusion(y, lg.argmax(-1), 4)
            scored = (y >= 0) & (y < 4)
            logp = log_softmax(lg[scored][:, :4].astype(np.float64), axis=-1)
            ys = y[scored]
            np.add.at(ce_sum, ys, -logp[np.arange(len(ys)), ys])
            np.add.at(ce_n, ys, 1)
        return float(np.mean(ce_sum / np.maximum(ce_n, 1))), cohen_kappa_from_confusion(cm)

    batch = training.batch_size
    steps_per_epoch = max(1, -(-sampler.windows_per_epoch // batch))
    patience = Patience(lr_drop=args.lr_drop_steps, early_stop=args.stop_steps, unit="steps",
                        smoothing_steps=args.smoothing_steps)
    plateau = Plateau(patience, steps_per_epoch)
    lr = args.lr if member_index == 0 else args.lr_member
    opt_state.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float32)
    start_loss, start_kappa = evaluate(params)  # zero output layer: the chain unchanged
    best = (start_loss, start_kappa, 0, params)
    steps = 0
    epoch = 0
    while steps < args.max_steps:
        epoch += 1
        drawn = sampler.sample(rng, steps_per_epoch * batch)
        offsets = offset_windows(sampler_offsets, drawn.recordings, drawn.starts, sampler.window_epochs)
        targets = np.where(drawn.labels <= GAP_LABEL, -1, drawn.labels)
        losses = []
        for s in range(steps_per_epoch):
            sl = slice(s * batch, (s + 1) * batch)
            key, k = jax.random.split(key)
            params, opt_state, loss = step(params, opt_state, jnp.asarray(drawn.x[sl]), jnp.asarray(offsets[sl]),
                                           jnp.asarray(targets[sl]), jnp.asarray(drawn.weights[sl]),
                                           jnp.asarray(drawn.sleep_wake[sl]), k)
            losses.append(float(loss))
        steps += steps_per_epoch
        eval_loss, kappa = evaluate(params)
        decision = plateau.update(-eval_loss)  # Plateau looks for a rise
        if np.isfinite(eval_loss) and eval_loss < best[0]:
            best = (eval_loss, kappa, epoch, params)
        log(f"      epoch {epoch:3d} step {steps:5d} loss {np.mean(losses):.3e} eval_loss {eval_loss:.4f} "
            f"smoothed {-decision.smoothed_kappa:.4f} kappa {kappa:.4f} best {best[0]:.4f}@{best[2]} lr {lr:.2e}")
        if decision.stop:
            break
        if decision.drop_lr:
            lr /= LR_DROP_FACTOR
            opt_state.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float32)
    return best[3], dict(n_params=n_params, steps=steps, best_epoch=best[2], eval_loss=float(best[0]),
                         eval_kappa=float(best[1]), start_loss=float(start_loss), start_kappa=float(start_kappa))


def correct_chain(modules: list, args, training, sampler, eval_batch, members: list, seed: int, log,
                  fit_offsets: list[np.ndarray], eval_offsets: np.ndarray) -> tuple[list, dict]:
    """Fine-tune all members together on the balanced loss of base + nu * (f_0 + ... + f_m), every member live.

    ``modules[i]`` applies ``members[i]``. ``fit_offsets`` (one per sampler recording) and ``eval_offsets``
    (``eval_batch``'s windows) hold the base model's log-probabilities, fixed during the fine-tune; zeros
    without a base.

    Early-stopped on the eval share's class-averaged cross-entropy of the chain; the start (members unchanged)
    is a candidate, so the chain cannot get worse on the eval share.
    """
    nu = args.nu
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    tx = optax.inject_hyperparams(optax.adamw)(learning_rate=args.correct_lr, b1=0.9, b2=0.999, eps=1e-8,
                                               weight_decay=0.0)
    opt_state = tx.init(members)
    groups = sleep_wake_stage_map(4)
    beta = training.balance_beta

    def chain_logits(ps, xb, ob, train, k=None):
        zero = jnp.zeros((*xb.shape[:2], 4), jnp.float32)
        outs = []
        for i, p in enumerate(ps):
            rngs = {"dropout": jax.random.fold_in(k, i)} if train else None
            outs.append(modules[i].apply({"params": p}, xb, zero, train=train, rngs=rngs))
        stages = ob[..., :4] + nu * sum(o[..., :4] for o in outs)
        return jnp.concatenate([stages, outs[0][..., 4:]], axis=-1)

    @jax.jit
    def step(ps, opt_state, xb, ob, yb, wb, sb, k):
        def loss_fn(q):
            logits = chain_logits(q, xb, ob, True, k)
            log_probs = grouped_logits(jax.nn.log_softmax(logits, axis=-1), groups)
            return weighted_balanced_cross_entropy(logits, yb, wb, sb, log_probs, 5, beta)

        loss, grads = jax.value_and_grad(loss_fn)(ps)
        updates, opt_state = tx.update(grads, opt_state, ps)
        return optax.apply_updates(ps, updates), opt_state, loss

    eval_apply = jax.jit(lambda ps, xb, ob: chain_logits(ps, xb, ob, False))

    def evaluate(ps) -> float:
        ce_sum, ce_n = np.zeros(4), np.zeros(4)
        for i in range(0, eval_batch.x.shape[0], 4):
            sl = slice(i, i + 4)
            lg = np.asarray(eval_apply(ps, jnp.asarray(eval_batch.x[sl]), jnp.asarray(eval_offsets[sl])))
            y = eval_batch.labels[sl]
            scored = (y >= 0) & (y < 4)
            logp = log_softmax(lg[scored][:, :4].astype(np.float64), axis=-1)
            ys = y[scored]
            np.add.at(ce_sum, ys, -logp[np.arange(len(ys)), ys])
            np.add.at(ce_n, ys, 1)
        return float(np.mean(ce_sum / np.maximum(ce_n, 1)))

    batch = training.batch_size
    steps_per_epoch = max(1, -(-sampler.windows_per_epoch // batch))
    patience = Patience(lr_drop=args.lr_drop_steps, early_stop=args.stop_steps, unit="steps",
                        smoothing_steps=args.smoothing_steps)
    plateau = Plateau(patience, steps_per_epoch)
    lr = args.correct_lr
    start = evaluate(members)
    best = (start, 0, members)
    ps, steps, epoch = members, 0, 0
    while steps < args.correct_max_steps:
        epoch += 1
        drawn = sampler.sample(rng, steps_per_epoch * batch)
        offsets = offset_windows(fit_offsets, drawn.recordings, drawn.starts, sampler.window_epochs)
        targets = np.where(drawn.labels <= GAP_LABEL, -1, drawn.labels)
        losses = []
        for s in range(steps_per_epoch):
            sl = slice(s * batch, (s + 1) * batch)
            key, k = jax.random.split(key)
            ps, opt_state, loss = step(ps, opt_state, jnp.asarray(drawn.x[sl]), jnp.asarray(offsets[sl]),
                                       jnp.asarray(targets[sl]),
                                       jnp.asarray(drawn.weights[sl]), jnp.asarray(drawn.sleep_wake[sl]), k)
            losses.append(float(loss))
        steps += steps_per_epoch
        eval_loss = evaluate(ps)
        decision = plateau.update(-eval_loss)
        if np.isfinite(eval_loss) and eval_loss < best[0]:
            best = (eval_loss, epoch, ps)
        log(f"      correct epoch {epoch:3d} step {steps:5d} loss {np.mean(losses):.3e} eval_loss {eval_loss:.4f} "
            f"best {best[0]:.4f}@{best[1]} lr {lr:.2e}")
        if decision.stop:
            break
        if decision.drop_lr:
            lr /= LR_DROP_FACTOR
            opt_state.hyperparams["learning_rate"] = jnp.asarray(lr, dtype=jnp.float32)
    return best[2], dict(correct_start_loss=start, correct_loss=float(best[0]), correct_best_epoch=best[1],
                         correct_steps=steps)


sampler_offsets: list[np.ndarray] = []


def main() -> None:
    global sampler_offsets
    args = parse_args()
    out = args.out
    (out / "members").mkdir(parents=True, exist_ok=True)
    (out / "test_logits").mkdir(exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    k = args.fold
    config = RunConfig.from_paths(
        family=get_family("bidoze"), inputs=args.setup / "inputs.json", model=args.setup / "model.json",
        cv=args.setup / (f"cv-{k}.json" if k == "final" else f"cv-f{k}.json"),
        training=args.setup / (f"training-{k}-s0.json" if k == "final" else f"training-s0-f{k}.json"),
        metrics=args.setup / "metrics.json",
    )
    training = config.training
    cache_dir = args.cache
    cached = discover_cached_subjects(config.cv.all_sets, cache_dir)
    paths = {s.ref: s.path for subjects in cached.values() for s in subjects}
    folds, _ = build_folds(config.cv, build_dataset_index(cached), split_seed=args.split_seed)
    (fold,) = folds
    fit_refs, eval_refs = fit_eval_split(config, fold, args.split_seed)
    t0 = time.time()
    fit, fit_kept = load_recordings(fit_refs, paths, training)
    evaluation, eval_kept = load_recordings(eval_refs, paths, training)
    if args.member_data == "eval":
        order = np.random.default_rng(args.split_seed + 1).permutation(len(evaluation))
        n_tr = int(round(args.eval_train_share * len(evaluation)))
        tr, ev = np.sort(order[:n_tr]), np.sort(order[n_tr:])
        fit, fit_kept = [evaluation[i] for i in tr], [eval_kept[i] for i in tr]
        evaluation, eval_kept = [evaluation[i] for i in ev], [eval_kept[i] for i in ev]
    test = {}
    for ref in sorted(fold.test_subjects):
        bundle = CacheBundle.from_npz(paths[ref])
        test[f"{ref.dataset_name}_{ref.subject_id}"] = recording_input(
            bundle.X[0], bundle.y.shape[1], 1).astype(np.float32)
    log(f"fold {k} arm {args.arm} d_model {args.d_model} layers {args.layers} heads {args.heads} nu {args.nu} "
        f"subsample {args.subsample} seed {args.seed}: {len(fit)} fit, {len(evaluation)} eval, {len(test)} test "
        f"recordings, loaded in {time.time() - t0:.0f}s")
    (out / "recordings.json").write_text(json.dumps({
        "fit": [f"{r.dataset_name}_{r.subject_id}" for r in fit_kept],
        "eval": [f"{r.dataset_name}_{r.subject_id}" for r in eval_kept],
        "test": sorted(test),
    }, indent=1))
    (out / "args.json").write_text(json.dumps({k_: str(v) for k_, v in vars(args).items()}, indent=1))

    cfg = member_config(args)
    correcting = args.arm == "boost" and args.correct_every > 0
    if correcting and (args.chain_input or (out / "members.jsonl").exists()):
        raise SystemExit("--correct-every needs members without chain input, and a fresh output directory")
    module = BoostMember(cfg)
    x0 = jnp.zeros((1, training.window_epochs, *fit[0].x.shape[1:]), jnp.float32)
    shape_params = module.init({"params": jax.random.PRNGKey(0)}, x0, jnp.zeros((*x0.shape[:2], 4)))["params"]
    log(f"member {cfg}: parameters {parameter_breakdown(shape_params)}")
    window = training.window_epochs
    scorer = Scorer(module, window)
    mix = training.window_sampling_mix
    weights_all = recording_weights(fit_kept, training.weight_groups)
    eval_batch = WindowSampler(evaluation, window).centered()

    fit_F = [np.zeros((r.epochs, 4), np.float32) for r in fit]
    eval_F = [np.zeros((r.epochs, 4), np.float32) for r in evaluation]
    test_F = {name: np.zeros((len(x), 4), np.float32) for name, x in test.items()}
    if args.base is not None:
        t1 = time.time()
        base = BaseScorer(args.base, window)
        fit_F = [base(r.x) for r in fit]
        eval_F = [base(r.x) for r in evaluation]
        test_F = {name: base(x) for name, x in test.items()}
        np.savez_compressed(out / "test_logits" / "base.npz", **test_F)
        log(f"base {args.base.name}: scored in {time.time() - t1:.0f}s")
    # the base alone, kept to rebuild the chain after a joint fine-tune
    base_fit = [v.copy() for v in fit_F]
    base_eval = [v.copy() for v in eval_F]
    base_test = {name: v.copy() for name, v in test_F.items()}
    nu = args.nu
    total_params = 0
    m = 0
    summary_path = out / "members.jsonl"
    previous = None
    chain_members: list = []
    chain_modules: list = []
    chain_scorers: list = []
    while total_params < args.budget:
        member_seed = args.seed * 100_000 + m
        member_file = out / "members" / f"m{m:03d}.msgpack"
        if len(args.contexts) > 1 or args.contexts[0]:
            module = BoostMember(dataclasses.replace(cfg, context=args.contexts[m % len(args.contexts)]))
            scorer = Scorer(module, window)
            log(f"member {m}: context {module.cfg.context or window} epochs")
        if args.feature_share < 1.0:
            n_rows = fit[0].x.shape[1] - 1
            rows = np.sort(np.random.default_rng(member_seed + 70_000).choice(
                n_rows, size=max(1, int(round(args.feature_share * n_rows))), replace=False))
            module = BoostMember(dataclasses.replace(cfg, feature_rows=tuple(int(r) for r in rows)))
            scorer = Scorer(module, window)
        started = time.time()
        if member_file.exists():
            x0 = jnp.zeros((1, window, *fit[0].x.shape[1:]), jnp.float32)
            template = module.init({"params": jax.random.PRNGKey(0)}, x0, jnp.zeros((*x0.shape[:2], 4)), train=False)["params"]
            params = serialization.from_bytes(template, member_file.read_bytes())
            n_params = sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(params))
            info = None
            log(f"member {m}: loaded {member_file.name}")
        else:
            rs = np.random.default_rng(member_seed)
            chosen = np.sort(rs.choice(len(fit), size=max(1, int(round(args.subsample * len(fit)))), replace=False))
            sub_weights = recording_weights([fit_kept[i] for i in chosen], training.weight_groups)
            sampler = WindowSampler([fit[i] for i in chosen], window, mix, windows_per_recording=1,
                                    recording_weights=sub_weights)
            if args.arm == "boost":
                sampler_offsets = [fit_F[i] for i in chosen]
                eval_offsets = offset_windows(eval_F, eval_batch.recordings, eval_batch.starts, window)
            else:
                sampler_offsets = [np.zeros_like(fit_F[i]) for i in chosen]
                eval_offsets = np.zeros((*eval_batch.labels.shape, 5), np.float32)
            log(f"member {m}: {len(chosen)} of {len(fit)} fit recordings")
            if args.feature_share < 1.0:
                log(f"member {m}: feature rows {list(module.cfg.feature_rows)}")
            params, info = fit_member(module, cfg, args, training, sampler, eval_batch, eval_offsets, member_seed, m, log,
                                     start_params=previous if args.warm_start else None)
            n_params = info["n_params"]
        fit_seconds = time.time() - started
        t1 = time.time()
        chain_members.append(params)
        chain_modules.append(module)
        chain_scorers.append(scorer)
        if correcting and m >= 1 and m % args.correct_every == 0:
            rc = np.random.default_rng(member_seed + 50_000)
            chosen = np.sort(rc.choice(len(fit), size=max(1, int(round(args.subsample * len(fit)))), replace=False))
            sampler = WindowSampler([fit[i] for i in chosen], window, mix, windows_per_recording=1,
                                    recording_weights=recording_weights([fit_kept[i] for i in chosen],
                                                                        training.weight_groups))
            log(f"member {m}: fine-tuning all {len(chain_members)} members together")
            t2 = time.time()
            chain_members, cinfo = correct_chain(
                chain_modules, args, training, sampler, eval_batch, chain_members, member_seed + 50_000, log,
                fit_offsets=[base_fit[i] for i in chosen],
                eval_offsets=offset_windows(base_eval, eval_batch.recordings, eval_batch.starts, window))
            params = chain_members[-1]
            info.update(cinfo, correct_seconds=round(time.time() - t2, 1))
            log(f"member {m}: joint fine-tune eval loss {cinfo['correct_start_loss']:.4f} -> "
                f"{cinfo['correct_loss']:.4f} in {cinfo['correct_steps']} steps")
            new_test = {name: chain_sum(chain_scorers, chain_members, nu, x, base_test[name])
                        for name, x in test.items()}
            # saved logits are the chain's change over the previous length, divided by nu: summing m+1 files
            # gives the chain as it stood after member m
            test_logits = {name: (new_test[name] - test_F[name]) / nu for name in test}
            test_F = new_test
            fit_F = [chain_sum(chain_scorers, chain_members, nu, r.x, base_fit[i]) for i, r in enumerate(fit)]
            eval_F = [chain_sum(chain_scorers, chain_members, nu, r.x, base_eval[i])
                      for i, r in enumerate(evaluation)]
            for i, p in enumerate(chain_members):
                (out / "members" / f"m{i:03d}.msgpack").write_bytes(serialization.to_bytes(p))
        else:
            test_logits = {name: scorer(params, x, test_F[name]) for name, x in test.items()}
        np.savez_compressed(out / "test_logits" / f"m{m:03d}.npz",
                            **{name: v.astype(np.float16) for name, v in test_logits.items()})
        previous = params
        if args.arm == "boost" and not (correcting and m >= 1 and m % args.correct_every == 0):
            fit_new = [scorer(params, r.x, fit_F[i]) for i, r in enumerate(fit)]
            eval_new = [scorer(params, r.x, eval_F[i]) for i, r in enumerate(evaluation)]
            for i, v in enumerate(fit_new):
                fit_F[i] += nu * v
            for i, v in enumerate(eval_new):
                eval_F[i] += nu * v
            for name, v in test_logits.items():
                test_F[name] += nu * v
        score_seconds = time.time() - t1
        if info is not None:
            member_file.write_bytes(serialization.to_bytes(params))
            total_params += n_params
            info.update(member=m, total_params=total_params, fit_seconds=round(fit_seconds, 1),
                        score_seconds=round(score_seconds, 1))
            with open(summary_path, "a") as f:
                f.write(json.dumps(info) + "\n")
            log(f"member {m}: eval loss {info['start_loss']:.4f} -> {info['eval_loss']:.4f}, kappa "
                f"{info['start_kappa']:.4f} -> {info['eval_kappa']:.4f} at epoch {info['best_epoch']} of {info['steps']} "
                f"steps; {n_params} params, total {total_params}; fit {fit_seconds:.0f}s score {score_seconds:.0f}s")
        else:
            total_params += n_params
        m += 1
    (out / "DONE").write_text(f"{m} members, {total_params} parameters\n")
    log(f"DONE {m} members, {total_params} parameters")


if __name__ == "__main__":
    main()
