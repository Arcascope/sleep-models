import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from arcasleep_tree import features, importance, release, tree

CARDS = Path(__file__).resolve().parents[1] / "cards"


@pytest.fixture(scope="module")
def fitted():
    """A 10-round booster and its tree model on random features whose stage follows two of them."""
    rng = np.random.default_rng(0)
    names = features.feature_names()
    x = rng.normal(size=(3000, len(names))).astype(np.float32)
    y = (x[:, 0] > 0).astype(int) + 2 * (x[:, 20] > 0.5)
    booster = lgb.train(tree.DEFINITION["params"], lgb.Dataset(x, y, feature_name=names, params={"max_bin": 15}), 10)
    return booster, tree.from_booster(booster, features.INPUTS, 10), names


def _summaries():
    metric = {"nights": 30, "k_sw": 0.6, "k4": 0.4, "sens": 0.95, "spec": 0.7, "f1": 0.95, "k_sw_minus_human": -0.01}
    bounds = {f"{m}_{b}": v for m, v in metric.items() if m != "nights" for b in ("lo", "hi")}
    wplus = pd.DataFrame(
        [{"arm": "tree", "pad": p, "ref": r, **metric, **bounds} for p in ("unpadded", "padded") for r in ("s1", "s2")]
        + [{"arm": "human", "pad": "unpadded", "ref": "s1", **metric, **bounds}])
    sleepaccel = pd.DataFrame([{"arm": "tree", "pad": p, **metric, **bounds} for p in ("unpadded", "padded")])
    return wplus, sleepaccel


@pytest.mark.parametrize("card", ["tree-adult-accel.toml", "tree-adult-heartrate.toml"])
def test_write_bundle_builds(fitted, tmp_path, card):
    booster, model, names = fitted
    wplus, sleepaccel = _summaries()
    out = release.write_bundle(
        model, tmp_path / "bundle", card=CARDS / card, version="v0.0.1", stage_offsets=[0, 0.1, -0.2, 0.3],
        wplus=wplus, sleepaccel=sleepaccel, nodes=importance.split_nodes(booster, 10, names), commit="abc1234")
    for line in (out / "checksums.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert tree.load(out / "arcasleep_tree.safetensors")["n_trees"] == model["n_trees"]


def test_family_of_every_release_input_is_named():
    from arcasleep_tree import enhanced_actigraphy

    for hr in (False, True):
        for name in features.feature_names(enhanced_actigraphy.release_inputs(hr)):
            assert importance.family(name) != importance.OTHER, name
