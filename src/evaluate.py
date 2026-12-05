"""Shared evaluation helpers."""

from pathlib import Path

import numpy as np
import yaml

from env import BUDGET, DISTRICTS, StudyArea

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
FIGURES = ROOT / CFG["paths"]["figures"]
EV = CFG["evaluation"]
GRID = np.arange(0.0, BUDGET + 1.0)                 # hours 0 to 100
GORKHA = "GORKHA"
KRIGING = ["Kriging + Random", "Kriging + Min total variance", "Kriging + Max variance", "Kriging + Nearby clusters"]
CAMPAIGNS = [GORKHA] + KRIGING
_AREA = None


def get_area() -> StudyArea:
    global _AREA
    if _AREA is None:
        _AREA = StudyArea()
    return _AREA




# ---------------------------------------------------------------------------
# Kriging campaigns
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------













# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# GORKHA campaign (TNP and learned router)
# ---------------------------------------------------------------------------









