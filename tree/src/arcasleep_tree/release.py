"""Release bundle of one tree: ``arcasleep_tree.safetensors``, ``README.md``, ``assets/feature_importance.png`` and
``checksums.sha256``.

The card is the template named by a card TOML (``tree/cards/*.toml``), filled with the TOML's text and the release's
numbers. :func:`write_bundle` takes the numbers as tables, so the card cannot drift from them:

``wplus``       Wearanize+ rows of models trained without Wearanize+, one per ``pad`` (``unpadded``, ``padded``) and
                ``ref`` (``s1``, ``s2``), plus the second scorer's row (``arm == "human"``, ``pad == "unpadded"``,
                ``ref == "s1"``). Columns ``nights``, ``k_sw``, ``k4``, ``sens``, ``spec``, ``f1`` (sleep F1), each with ``_lo`` / ``_hi``
                bounds where an interval is shown, and ``k_sw_minus_human`` with its bounds.
``sleepaccel``  SleepAccel rows of models trained without SleepAccel, one per ``pad``; the same columns, no ``ref``.
``nodes``       :func:`arcasleep_tree.importance.split_nodes` of the released booster.
"""
from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import pandas as pd

from arcasleep_tree import importance, tree

FILES = ["arcasleep_tree.safetensors", "README.md", "assets/feature_importance.png"]
_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}
_PADS = (("unpadded", "Starts at lights out"), ("padded", "Continuous (wake around the night)"))


def _k(v: float) -> str:
    return f"{v:.3f}".replace("-", "−")


def _d(v: float) -> str:
    return ("+" if v >= 0 else "−") + f"{abs(v):.3f}"


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _ci(row, m: str, f=_k) -> str:
    return f"{f(row[m])} [{f(row[m + '_lo'])}, {f(row[m + '_hi'])}]"


def _wrow(wplus: pd.DataFrame, pad: str, ref: str, human: bool = False):
    sel = (wplus.arm == "human") if human else (wplus.arm != "human")
    return wplus[sel & (wplus.pad == pad) & (wplus.ref == ref)].iloc[0]


def _performance(wplus: pd.DataFrame, sleepaccel: pd.DataFrame) -> tuple[str, str]:
    h = _wrow(wplus, "unpadded", "s1", human=True)
    lines = [
        "| Recording | Compared with | Sleep/wake κ | Model − second scorer | 4-stage κ | Sleep sensitivity | Wake specificity | Sleep F1 |",
        "|:---|:---|--:|--:|--:|--:|--:|--:|",
    ]
    for pad, label in _PADS:
        for ref, who in (("s1", "scorer 1"), ("s2", "scorer 2")):
            r = _wrow(wplus, pad, ref)
            gap = f"{_d(r.k_sw_minus_human)} [{_d(r.k_sw_minus_human_lo)}, {_d(r.k_sw_minus_human_hi)}]"
            lines.append(f"| {label} | {who} | {_ci(r, 'k_sw')} | {gap} | {_k(r.k4)} | {_pct(r.sens)} | {_pct(r.spec)} | {_pct(r.f1)} |")
    lines.append(f"| Second scorer | scorer 1 | {_ci(h, 'k_sw')} | | {_k(h.k4)} | {_pct(h.sens)} | {_pct(h.spec)} | {_pct(h.f1)} |")
    sa = ["| Recording | Sleep/wake κ | 4-stage κ | Sleep sensitivity | Wake specificity | Sleep F1 |", "|:---|--:|--:|--:|--:|--:|"]
    for pad, label in _PADS:
        r = sleepaccel[sleepaccel.pad == pad].iloc[0]
        sa.append(f"| {label} | {_ci(r, 'k_sw')} | {_ci(r, 'k4')} | {_pct(r.sens)} | {_pct(r.spec)} | {_pct(r.f1)} |")
    return "\n".join(lines), "\n".join(sa)


def _stage(name: str) -> str:
    return name if name == "REM" else name.lower()


def _importance_text(families: pd.DataFrame, aggregates: pd.DataFrame) -> tuple[str, str]:
    allg = families[families.trees == "All trees"].set_index("family").gain_pct.sort_values(ascending=False)
    lines = [f"- **Over all trees, {allg.index[0].lower()} ({allg.iloc[0]:.0f}% of gain) and {allg.index[1].lower()} "
             f"({allg.iloc[1]:.0f}%) carry the most gain.**"]
    hr = [g for g in allg.index if g.lower().startswith(("heart", "relative heart"))]
    if hr:
        per = ", ".join(
            f"{families[(families.trees == s + ' trees') & families.family.isin(hr)].gain_pct.sum():.0f}% in the {_stage(s)} trees"
            for s in importance.STAGES)
        lines.append(f"- **Heart-rate inputs together:** {allg[hr].sum():.0f}% of gain over all trees, {per}.")
    top = []
    for s in importance.STAGES:
        g = families[families.trees == s + " trees"].set_index("family").gain_pct.sort_values(ascending=False)
        top.append(f"{_stage(s)}: {g.index[0].lower()} {g.iloc[0]:.0f}%")
    lines.append("- **Highest-gain family in each stage's trees:** " + "; ".join(top) + ".")
    before = aggregates[[c for c in aggregates.columns if c.endswith("before")]].sum(axis=1)
    after = aggregates[[c for c in aggregates.columns if c.endswith("after")]].sum(axis=1)
    lines.append(
        f"- **Within the {_WORDS.get(len(aggregates), len(aggregates))} highest-gain families (b), gain divides between the windows before and after "
        "the epoch and the epoch itself:** "
        + "; ".join(f"{g.lower()} {before[g]:.0f}% before, {after[g]:.0f}% after, {aggregates.loc[g, 'This epoch']:.0f}% "
                    "the epoch itself" for g in aggregates.index) + ".")
    sets = list(dict.fromkeys(families.trees))
    table = ["| Family | " + " | ".join(f"{s}: splits / gain" for s in sets) + " |", "|:---|" + "--:|" * len(sets)]
    for g in dict.fromkeys(families.family):
        cells = [families[(families.trees == s) & (families.family == g)].iloc[0] for s in sets]
        table.append(f"| {g} | " + " | ".join(f"{r.splits_pct:.1f} / {r.gain_pct:.1f}" for r in cells) + " |")
    return "\n".join(lines), "\n".join(table)


def write_bundle(
    model: dict,
    out_dir: Path | str,
    *,
    card: Path | str,
    version: str,
    stage_offsets: list[float],
    wplus: pd.DataFrame,
    sleepaccel: pd.DataFrame,
    nodes: pd.DataFrame,
    commit: str,
    release: dict | None = None,
) -> Path:
    """Write the bundle of ``model`` with its stage offsets (wake, light, deep, REM) to ``out_dir``; returns it.

    ``card`` is the card TOML. ``release`` adds fields to the model's ``release`` record (e.g. ``seed``, ``split``).
    """
    card = Path(card)
    text = tomllib.loads(card.read_text())
    template = (card.parent / text.pop("card")).read_text()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = dict(model, stage_offsets=[float(v) for v in stage_offsets])
    model["release"] = {"repo": f"Arcascope/{text['repo']}", "version": version, **(release or {})}
    tree.save(model, out / "arcasleep_tree.safetensors")

    families, aggregates = importance.shares(nodes)
    importance.draw(families, aggregates, out / "assets" / "feature_importance.png")
    imp, imp_table = _importance_text(families, aggregates)
    perf_w, perf_s = _performance(wplus, sleepaccel)
    w1, w2 = _wrow(wplus, "unpadded", "s1"), _wrow(wplus, "unpadded", "s2")
    h = _wrow(wplus, "unpadded", "s1", human=True)
    s1 = sleepaccel[sleepaccel.pad == "unpadded"].iloc[0]
    readme = template.format(
        **text,
        version=version.lstrip("v"),
        commit=commit,
        n_features=len(model["features"]),
        n_trees=model["n_trees"],
        rounds=model["rounds"],
        size_kb=round((out / "arcasleep_tree.safetensors").stat().st_size / 1024),
        glance_w=(f"Sleep/wake κ **{_k(w1.k_sw)}** vs scorer 1, **{_k(w2.k_sw)}** vs scorer 2 (scorer 2 vs scorer 1: "
                  f"{_k(h.k_sw)}); 4-stage κ {_k(w1.k4)} vs scorer 1, {_k(w2.k4)} vs scorer 2 (scorer 2 vs scorer 1: "
                  f"{_k(h.k4)}). {int(w1.nights)} nights; models trained without Wearanize+"),
        glance_s=f"Sleep/wake κ **{_k(s1.k_sw)}**; 4-stage κ {_k(s1.k4)}. {int(s1.nights)} nights; models trained without SleepAccel",
        wplus=perf_w,
        sleepaccel=perf_s,
        w_spec1=_pct(w1.spec),
        offsets=", ".join(f"{n} {v:+.3f}".replace("-", "−") for n, v in zip(("light", "deep", "REM"), model["stage_offsets"][1:])),
        importance=imp,
        importance_table=imp_table,
    )
    (out / "README.md").write_text(readme)
    (out / "checksums.sha256").write_text(
        "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in FILES))
    return out
