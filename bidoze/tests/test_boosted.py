import json
from pathlib import Path

import numpy as np
import pytest

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _bundle(directory: Path) -> Path:
    import jax
    import jax.numpy as jnp

    from arcasleep_bidoze.model.boosted import (
        BoostedConfig,
        BoostedMember,
        BoostedMemberConfig,
        BoostedModel,
    )

    cfg = BoostedConfig(chains=2, members=2, nu=0.25, input_shape=(64, 61, 2),
                        member=BoostedMemberConfig(d_model=16, layers=1, heads=2, d_ff=32, conv_kernels=(3, 7),
                                                   conv_width=8, input_proj=8))
    module = BoostedMember(cfg.member)
    x = jnp.zeros((1, 64, 61, 2))
    members = [[module.init(jax.random.PRNGKey(10 * c + m), x)["params"] for m in range(2)] for c in range(2)]
    directory.mkdir(parents=True)
    BoostedModel.from_members(cfg, members).save_weights_safetensors(directory / "model.safetensors")
    config = {"model_type": "bidoze", "boosted": cfg.to_dict(), "num_classes": 4, "score_gap": True,
              "window_step": 16, "stage_divisor": {"light": 0.3, "deep": 0.2, "rem": 0.25}}
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "preprocessing.json").write_text((CONFIG_DIR / "inputs.json").read_text())
    return directory


def _recording(minutes: int = 47) -> np.ndarray:
    fs = 25.0
    t = np.arange(int(fs * 60 * minutes)) / fs
    xyz = np.random.default_rng(5).normal(scale=0.05, size=(t.size, 3)) + [0.0, 0.0, 1.0]
    return np.column_stack([t, xyz])


def test_a_boosted_bundle_loads_and_scores_a_recording(tmp_path: Path) -> None:
    pytest.importorskip("senpy")
    pytest.importorskip("safetensors")
    from arcasleep.predict import Predictor

    result = Predictor(_bundle(tmp_path / "boosted")).predict(_recording(), ggir_sleep_filter=False)
    assert result.probabilities.shape[1] == 4
