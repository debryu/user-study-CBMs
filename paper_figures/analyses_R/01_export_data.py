"""Write the data files Analyses.R (by Alessandro Bogani, github.com/aleBogani) reads, from the published Hub datasets.

  dataEmail_Long.csv, dataImage_Long.csv                    clean_long configs, unchanged
  dataEmail_Wide.csv, dataImage_Wide.csv                    clean_wide configs, unchanged
  dataEmail_Interventions.csv, dataImage_Interventions.csv  one row per IC trial x concept,
      built from the long data exactly as in the collaborators' files (same rows, order and
      columns; emails StimID is the email's rank among the 30 email IDs sorted as text)

The long files equal the collaborators' final dataEmail_Long.csv / dataImage_Long.csv cell by
cell, in the same row order (checked 2026-11-30). demographics*.csv are not published, so the
demographics block of Analyses.R is skipped by run.R when they are missing.

Run from the repo root:  uv run python paper_figures/analyses_R/01_export_data.py
The CSVs are written next to Analyses.R (gitignored: participant-level rows).
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import hub  # noqa: E402

NAME = {"emails": "Email", "birds": "Image"}


def interventions(L, study):
    ic = L[L.ExperimentalCondition == "InteractiveConcepts"].reset_index(drop=True)
    if study == "emails":
        rank = {s: i + 1 for i, s in enumerate(sorted(L.StimID.astype(str).unique()))}
        stim = ic.StimID.astype(str).map(rank)
    else:
        stim = ic.StimID
    parts = []
    for c in range(1, 7):
        det = ic[f"Feature{c}_Detected"]
        gt = ic[f"Feature{c}_GT"].astype(int)
        clicks = ic[f"Feature{c}_Clicks"].fillna(0).astype(int)
        parts.append(pd.DataFrame({
            "_row": ic.index, "ID": ic.ID, "StimID": stim, "Concept": c, "GT": gt, "Detected": det,
            "Clicks": clicks, "Clicks_Binary": (clicks > 0).astype(int),
            "Detected_Binary": (det >= 0).astype(int),
            "ModelConceptDetectionCorrect": ((det >= 0).astype(int) == gt).astype(int)}))
    out = pd.concat(parts).sort_values(["_row", "Concept"], kind="stable").drop(columns="_row")
    cols = (["ID", "StimID", "Concept", "GT", "Detected", "Clicks", "Clicks_Binary", "Detected_Binary"]
            if study == "emails" else
            ["ID", "StimID", "Concept", "GT", "Detected", "Clicks", "Detected_Binary", "Clicks_Binary"])
    return out[cols + ["ModelConceptDetectionCorrect"]]


for study, name in NAME.items():
    L = hub(study, "clean_long")
    L.to_csv(HERE / f"data{name}_Long.csv", index=False)
    hub(study, "clean_wide").to_csv(HERE / f"data{name}_Wide.csv", index=False)
    I = interventions(L, study)
    I.to_csv(HERE / f"data{name}_Interventions.csv", index=False)
    print(f"{study}: {len(L)} trials, {len(I)} IC trial x concept rows", file=sys.stderr)
