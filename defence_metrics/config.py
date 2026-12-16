"""Where the data and the fitted model files live.

The SkillCorner data is not part of this repository. Clone SkillCorner's open data (see README) and either put it at
`./opendata` next to this package, or set the environment variable SKILLCORNER_DATA to its `data` folder.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SKILLCORNER_DATA", REPO / "opendata" / "data")).resolve()
MODELS = REPO / "models"                     # fitted model settings (small JSON files, written by fitting.py)
CACHE = Path(os.environ.get("DM_CACHE", REPO / "cache")).resolve()   # results the notebook computes (not committed)
CACHE.mkdir(parents=True, exist_ok=True)

TEST_MATCHES = ["1925299", "1959846", "2006229", "2010085", "2006363"]   # held out from every fit


def all_matches():
    if not (DATA / "matches").exists():
        raise FileNotFoundError(f"SkillCorner data not found at {DATA}. Clone it (see README) or set SKILLCORNER_DATA.")
    return sorted(p.name for p in (DATA / "matches").iterdir() if p.is_dir())


def train_matches():
    return [m for m in all_matches() if m not in TEST_MATCHES]
