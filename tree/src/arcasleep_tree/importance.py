"""Which inputs a forest uses: split counts and split gain by input family.

:func:`split_nodes` lists every split of a LightGBM booster's first ``rounds`` rounds with its gain. In a multiclass
forest tree ``i`` scores stage ``i % 4``, so each split also has the stage of its tree. :func:`shares` turns the splits
into percentage tables by family, and :func:`draw` draws them as stacked 100% bars.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

STAGES = ["Wake", "Light", "Deep", "REM"]

#: Base signal -> input family.
FAMILIES = {
    "jerk": "Wrist jerk",
    "gpre_bp025_e": "Band energy, before magnitude",
    "gpost_bp025_e": "Band energy, after magnitude",
    "gpre_bp025_tat": "Time above 10 mg",
    "gpost_bp025_tat": "Time above 10 mg",
    "gpre_bp025_zc": "Other accelerometer",
    "gpre_bp025_still": "Other accelerometer",
    "gratio_bp025": "Other accelerometer",
    "hr": "Heart rate",
    "hr_base": "Heart rate",
    "hr_n": "Heart rate",
    "hr_missing": "Heart rate",
    "hr_valid": "Heart rate",
    "hr_rel": "Relative heart rate",
    "hr_std": "Heart-rate variability",
}
OTHER = "Other inputs"
#: Family order and colour; every card uses the same colour for a family.
GROUPS = [
    ("Wrist jerk", "#257de0"),
    ("Band energy, before magnitude", "#f47230"),
    ("Band energy, after magnitude", "#00b894"),
    ("Time above 10 mg", "#f2a600"),
    ("Other accelerometer", "#ee7fac"),
    ("Heart rate", "#008a17"),
    ("Relative heart rate", "#6a4ce2"),
    ("Heart-rate variability", "#ec4647"),
    (OTHER, "#9ca3af"),
]
#: Aggregate -> colour: the window before in blue steps, the window after in orange steps, the epoch itself grey.
AGGREGATES = [
    ("This epoch", "#9ca3af"),
    ("mean, before", "#1757ac"),
    ("max, before", "#519ced"),
    ("SD, before", "#b6d5f8"),
    ("mean, after", "#b8501c"),
    ("max, after", "#f47230"),
    ("SD, after", "#f9c3a6"),
]
_AGGREGATE_LABEL = {
    "This epoch": "the epoch itself",
    "mean, before": "mean, window before",
    "max, before": "max, window before",
    "SD, before": "SD, window before",
    "mean, after": "mean, window after",
    "max, after": "max, window after",
    "SD, after": "SD, window after",
}
_SHORT = {
    "Band energy, before magnitude": "Band energy,\nbefore\nmagnitude",
    "Band energy, after magnitude": "Band energy,\nafter\nmagnitude",
    "Time above 10 mg": "Time above\n10 mg",
    "Other accelerometer": "Other\naccelerometer",
    "Relative heart rate": "Relative\nheart rate",
    "Heart-rate variability": "Heart-rate\nvariability",
}
_DARK = {"#1757ac", "#257de0", "#008a17", "#6a4ce2", "#b8501c", "#ec4647"}
_INK, _MUTED, _RULE = "#1f2328", "#59636e", "#d1d9e0"
_WINDOW = re.compile(r"^(?P<base>.+)_(?P<stat>mean|max|std)_(?P<dir>[bf])(?P<span>\d+)$")


def aggregate(feature: str) -> tuple[str, str, int | None]:
    """(base signal, aggregate, window span in minutes or None) of an input name."""
    m = _WINDOW.match(feature)
    if not m:
        return feature, "This epoch", None
    stat = {"mean": "mean", "max": "max", "std": "SD"}[m["stat"]]
    return m["base"], f"{stat}, {'before' if m['dir'] == 'b' else 'after'}", int(m["span"])


def family(feature: str) -> str:
    """Input family of an input name. The SD of heart rate over a window is heart-rate variability."""
    base, agg, _ = aggregate(feature)
    if agg.startswith("SD") and FAMILIES.get(base, "").lower().startswith("heart"):
        return "Heart-rate variability"
    return FAMILIES.get(base, OTHER)


def split_nodes(booster, rounds: int, feature_names: list[str]) -> pd.DataFrame:
    """One row per split of the first ``rounds`` rounds: ``tree``, ``stage`` (0-3), ``feature``, ``gain``."""
    rows = []
    for info in booster.dump_model(num_iteration=rounds)["tree_info"]:
        stack = [info["tree_structure"]]
        while stack:
            node = stack.pop()
            if "split_feature" in node:
                rows.append((info["tree_index"], info["tree_index"] % 4, feature_names[node["split_feature"]], node["split_gain"]))
                stack += [node["left_child"], node["right_child"]]
    return pd.DataFrame(rows, columns=["tree", "stage", "feature", "gain"])


def shares(nodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(families, aggregates) in percent.

    ``families``: one row per set of trees (``All trees``, ``Wake trees``, ...) and family, with ``splits_pct`` and
    ``gain_pct``. ``aggregates``: the gain of each of the four highest-gain families divided between aggregates
    (index: family; columns: the aggregates of :data:`AGGREGATES`).
    """
    n = nodes.assign(family=nodes.feature.map(family), kind=nodes.feature.map(lambda f: aggregate(f)[1]))
    names = [g for g, _ in GROUPS if g in set(n.family)]
    rows = []
    for label, subset in [("All trees", n)] + [(f"{s} trees", n[n.stage == i]) for i, s in enumerate(STAGES)]:
        splits = subset.family.value_counts().reindex(names, fill_value=0)
        gain = subset.groupby("family").gain.sum().reindex(names, fill_value=0)
        for g in names:
            rows.append({"trees": label, "family": g, "splits_pct": 100 * splits[g] / splits.sum(),
                         "gain_pct": 100 * gain[g] / gain.sum()})
    top = n.groupby("family").gain.sum().sort_values(ascending=False).index[:4].tolist()
    agg = n[n.family.isin(top)].groupby(["family", "kind"]).gain.sum().unstack(fill_value=0)
    agg = (100 * agg.div(agg.sum(axis=1), axis=0)).reindex(index=top, columns=[k for k, _ in AGGREGATES], fill_value=0)
    return pd.DataFrame(rows), agg


def _stacked(ax, x, values, colours, width):
    bottom = 0.0
    for value, colour in zip(values, colours):
        if value <= 0:
            continue
        ax.bar(x, value, width, bottom=bottom, color=colour, edgecolor="white", linewidth=1.5)
        if value >= 6:
            ax.text(x, bottom + value / 2, f"{value:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if colour in _DARK else _INK)
        bottom += value


def draw(families: pd.DataFrame, aggregates: pd.DataFrame, path: Path | str) -> None:
    """Two panels: (a) splits and gain by family per set of trees; (b) gain of the top families by aggregate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = dict(GROUPS)
    names = list(dict.fromkeys(families.family))
    with plt.rc_context({"font.family": ["Lato", "Liberation Sans", "DejaVu Sans"], "font.size": 10,
                         "axes.edgecolor": _RULE, "xtick.color": _INK, "ytick.color": _MUTED}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.55, 1]})
        sets = list(dict.fromkeys(families.trees))
        for i, label in enumerate(sets):
            part = families[families.trees == label].set_index("family").loc[names]
            x = i + (0.25 if i else 0)
            for dx, col, name in ((-0.2, "splits_pct", "splits"), (0.2, "gain_pct", "gain")):
                _stacked(a, x + dx, part[col].to_numpy(), [colour[g] for g in names], 0.36)
                a.text(x + dx, -4, name, ha="center", va="top", fontsize=8, color=_MUTED)
            a.text(x, -10, label, ha="center", va="top", fontsize=10, color=_INK, fontweight="bold" if i == 0 else "normal")
        a.axvline(0.62, color=_RULE, linewidth=1)
        a.set_xlim(-0.5, len(sets) - 0.25)
        a.set_title("a   Share of splits and of split gain, by input family", loc="left", fontsize=12,
                    fontweight="bold", color=_INK, pad=12)
        a.legend([plt.Rectangle((0, 0), 1, 1, color=colour[g]) for g in reversed(names)], list(reversed(names)),
                 loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)

        for i, g in enumerate(aggregates.index):
            _stacked(b, i, aggregates.loc[g].to_numpy(), [c for _, c in AGGREGATES], 0.6)
            b.text(i, -4, _SHORT.get(g, g), ha="center", va="top", fontsize=8.5, color=_INK)
        b.set_xlim(-0.5, len(aggregates) - 0.5)
        b.set_title(f"b   Gain within the {['', 'one', 'two', 'three', 'four'][len(aggregates)]} highest-gain families", loc="left", fontsize=12,
                    fontweight="bold", color=_INK, pad=12)
        used = [(k, c) for k, c in AGGREGATES if aggregates[k].sum() > 0]
        b.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in reversed(used)],
                 [_AGGREGATE_LABEL[k] for k, _ in reversed(used)], loc="upper left", bbox_to_anchor=(1.0, 1.0),
                 frameon=False, fontsize=9)
        for ax in (a, b):
            ax.set_ylim(0, 100)
            ax.set_xticks([])
            ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
            ax.spines[["top", "right", "bottom"]].set_visible(False)
        fig.subplots_adjust(left=0.05, right=0.86, bottom=0.22, top=0.9, wspace=0.75)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor="white")
        plt.close(fig)
