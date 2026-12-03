"""Copy the result files behind "Supplementary Analyses Under a Modified Training Protocol"
from the EEGNet-anatomy project into results/p3/, so the appendix and the public repository
hold what r2_numbers.p3_* reads.

    python revision/sync_p3.py

per_fold.json files are copied without the `train_subjects` / `val_subjects` lists (not needed
for any reported value; TUAB subject identifiers must not be redistributed), and the copy is
refused if any TUAB identifier is still present.
"""
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(os.environ.get("P3_RESULTS", ROOT.parent / "EEGNet_anatomy" / "results"))
DST = ROOT / "results" / "p3"
FILES = ["stats_paper3.json", "stats_h6.json"]
DIRS = ["dyn", "dyn_v2", "dyn_h6", "linear_v2", "linear_r2"]
DROP = ("train_subjects", "val_subjects")

if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True)
for f in FILES:
    shutil.copy2(SRC / f, DST / f)
n = 0
for d in DIRS:
    for p in sorted((SRC / d).glob("*/per_fold.json")):
        runs = [{k: v for k, v in r.items() if k not in DROP} for r in json.load(open(p))]
        out = DST / d / p.parent.name / "per_fold.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(runs, open(out, "w"))
        n += 1
ids = {str(x) for x in np.load(ROOT / "prep_cache" / "tuab" / "subjects.npy", allow_pickle=True)}
hits = 0
for p in DST.rglob("*.json"):
    hits += len(ids & set(re.findall(r"[A-Za-z0-9_]+", p.read_text())))
assert hits == 0, f"{hits} TUAB subject identifiers in {DST}"
print(f"copied {len(FILES)} statistics files and {n} per_fold.json to {DST}; TUAB identifiers: 0")
