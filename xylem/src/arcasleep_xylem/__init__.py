"""Xylem: wake-gated multi-device sleep staging (M_sw LightGBM -> 3-class TCN -> 3-class HMM).
"""
from __future__ import annotations

FAMILY_NAME = "xylem"
STAGES = ("wake", "light", "deep", "rem")
STAGES_5 = ("wake", "n1", "n2", "n3", "rem")
SLEEP_STAGES = ("light", "deep", "rem")

__all__ = ["FAMILY_NAME", "STAGES", "STAGES_5", "SLEEP_STAGES"]
