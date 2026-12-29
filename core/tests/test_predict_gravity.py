"""``--g``: acceleration recorded in m/s² or milli-g, scaled to g before the magnitude check."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pisces_lite")

from arcasleep import cli  # noqa: E402
from arcasleep.predict import read_accelerometer  # noqa: E402
from arcasleep.processing import FeatureExtractionError, clean_accelerometer_rows  # noqa: E402

#: A still wrist, tilted: |(0.1, 0.2, 0.97)| is 0.995 g.
_XYZ_G = np.array([0.1, 0.2, 0.97])


def _write(tmp_path, scale: float):
    """A 40 s, 25 Hz recording at ``_XYZ_G`` with the axes multiplied by ``scale``."""
    t = np.arange(1000) * 0.04
    rows = np.column_stack([t, np.tile(_XYZ_G * scale, (t.size, 1))])
    path = tmp_path / f"night_{scale:g}.csv"
    np.savetxt(path, rows, delimiter=",", header="t,x,y,z", comments="")
    return path


@pytest.mark.parametrize(("scale", "g"), [(1.0, 1.0), (9.81, 9.81), (1000.0, 1000.0)])
def test_g_scales_the_axes_to_g_and_passes_the_magnitude_check(tmp_path, scale, g) -> None:
    accel = read_accelerometer(_write(tmp_path, scale), g=g)

    np.testing.assert_allclose(accel[:, 1:], np.tile(_XYZ_G, (1000, 1)), rtol=1e-12)
    np.testing.assert_allclose(accel, read_accelerometer(_write(tmp_path, 1.0)), rtol=1e-12)
    assert clean_accelerometer_rows(accel).shape == (1000, 4)


@pytest.mark.parametrize(("scale", "g"), [(9.81, 1.0), (1000.0, 1.0), (1.0, 1000.0), (1.0, 9.81)])
def test_a_wrong_or_missing_g_still_fails_the_magnitude_check(tmp_path, scale, g) -> None:
    accel = read_accelerometer(_write(tmp_path, scale), g=g)

    with pytest.raises(FeatureExtractionError, match="--g"):
        clean_accelerometer_rows(accel)


@pytest.mark.parametrize("g", [0.0, -9.81, float("nan"), float("inf"), float("-inf")])
def test_read_accelerometer_rejects_a_g_that_is_not_finite_and_positive(tmp_path, g) -> None:
    with pytest.raises(ValueError, match="g must be finite and > 0"):
        read_accelerometer(_write(tmp_path, 1.0), g=g)


_COMMANDS = [
    ["bidoze", "predict", "bundle", "night.csv", "-o", "out"],
    ["unet", "predict", "bundle", "night.csv", "-o", "out"],
    ["tree", "predict", "model.json", "night.csv", "--recording", "-o", "out.csv"],
    ["xylem", "predict", "bundle", "night.csv", "--recording", "-o", "out.csv"],
]


@pytest.mark.parametrize("command", _COMMANDS, ids=lambda c: c[0])
@pytest.mark.parametrize(("flag", "g"), [([], 1.0), (["--g", "9.81"], 9.81), (["--g=1000"], 1000.0)])
def test_predict_commands_take_g(command, flag, g) -> None:
    assert cli.build_parser().parse_args(command + flag).g == g


@pytest.mark.parametrize("command", _COMMANDS, ids=lambda c: c[0])
@pytest.mark.parametrize("value", ["0", "-9.81", "nan", "inf", "-inf", "milli-g"])
def test_predict_commands_reject_a_g_that_is_not_finite_and_positive(command, value, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(command + [f"--g={value}"])

    assert exc.value.code == 2
    assert "argument --g: must be a finite number > 0" in capsys.readouterr().err


def test_family_predict_passes_g_to_predict_files(tmp_path, monkeypatch) -> None:
    seen = {}

    def fake_predict_files(bundle_dir, inputs, output_dir, origin, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr("arcasleep.artifacts.publish.bundle_family", lambda _: "bidoze")
    monkeypatch.setattr("arcasleep.predict.predict_files", fake_predict_files)
    args = cli.build_parser().parse_args(
        ["bidoze", "predict", str(tmp_path), str(_write(tmp_path, 9.81)), "-o", str(tmp_path), "--g", "9.81"]
    )

    assert args.handler(args) == 0
    assert seen["g"] == 9.81
