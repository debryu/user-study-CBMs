"""Data for the concept-edits figure (SM) -> data/{study}.csv (trials) and data/{study}_flips.csv.

flips: one row per IC trial x concept.
  Flip         the concept ends flipped (odd number of clicks), i.e. the participant changed it
  Wrong        the model's concept value disagrees with the annotation (Detected >= 0 vs GT)
  Against      flipping this concept would move the score away from the ORIGINAL label (the label
               shown before any edit), i.e. towards changing the prediction; otherwise flipping it
               would reinforce the original label. Fixed before the participant acts, so it does
               not depend on the answer they gave.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES, load  # noqa: E402
from common.export import TRIAL_COLS  # noqa: E402

out = HERE / "data"
out.mkdir(exist_ok=True)
for study, cfg in STUDIES.items():
    L = load(study)
    L[TRIAL_COLS].to_csv(out / f"{study}.csv", index=False)
    ic = L[L.arm == "IC"].reset_index(drop=True)
    det = ic[[f"Feature{i}_Detected" for i in range(1, 7)]].to_numpy(float)
    gt = ic[[f"Feature{i}_GT" for i in range(1, 7)]].to_numpy(int)
    clk = ic[[f"Feature{i}_Clicks" for i in range(1, 7)]].fillna(0).to_numpy()
    delta = cfg["beta"] * (np.where(det > 0, -1.0, 1.0) - det)        # score change if flipped
    to1 = delta > 0 if cfg["positive_gt0"] else delta < 0              # flip pushes towards label 1
    orig1 = (ic.ModelAnswer.to_numpy() == 1)[:, None]
    rows = pd.DataFrame({
        "ID": np.repeat(ic.ID.to_numpy(), 6), "StimID": np.repeat(ic.StimID.to_numpy(), 6),
        "Concept": np.tile(np.arange(1, 7), len(ic)),
        "Flip": (clk % 2 == 1).astype(int).ravel(),
        "Wrong": ((det >= 0).astype(int) != gt).astype(int).ravel(),
        "Against": (to1 != orig1).astype(int).ravel()})
    rows.to_csv(out / f"{study}_flips.csv", index=False)
    print(f"{study}: {len(L)} trials, {len(rows)} IC trial x concept rows", file=sys.stderr)
