"""Write the data the R scripts read, with the column names of the collaborators' R code.

trials:   one row per trial (dataEmail_Long / dataImage_Long). ModelAnswer(Correct) is the label
          shown before edits (email 751 fixed, see data.py), ModelAnswer(Correct)_Revised the label
          after edits, Interactions = clicked any concept.
concepts: one row per IC trial x concept (dataEmail_Interventions / dataImage_Interventions):
          Clicks_Binary = concept clicked at least once; ModelConceptDetectionCorrect = the model's
          concept (Detected >= 0 means present) equals the annotation (GT).
Files go to <figure>/data/ (gitignored: participant-level rows).
"""
import sys

import pandas as pd

from .data import STUDIES, load

TRIAL_COLS = ["ID", "StimID", "ExperimentalCondition", "PresentationOrder", "Interactions",
              "CorrectAnswer", "ModelAnswer", "ModelAnswerCorrect", "ModelAnswer_Revised",
              "ModelAnswerCorrect_Revised", "ParticipantAnswer", "ParticipantAnswerCorrect"]


def concepts(L):
    ic = L[L.arm == "IC"]
    parts = []
    for i in range(1, 7):
        d = ic[["ID", "StimID"]].copy()
        d["Concept"] = i
        d["Clicks"] = ic[f"Feature{i}_Clicks"].fillna(0).astype(int)
        d["Clicks_Binary"] = (d.Clicks > 0).astype(int)
        d["Detected"] = ic[f"Feature{i}_Detected"]
        d["GT"] = ic[f"Feature{i}_GT"].astype(int)
        d["ModelConceptDetectionCorrect"] = (d.GT == (d.Detected >= 0).astype(int)).astype(int)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def export(out_dir, kinds=("trials",)):
    out_dir.mkdir(exist_ok=True)
    for study in STUDIES:
        L = load(study)
        if "trials" in kinds:
            L[TRIAL_COLS].to_csv(out_dir / f"{study}.csv", index=False)
        if "concepts" in kinds:
            concepts(L).to_csv(out_dir / f"{study}_concepts.csv", index=False)
        print(f"{study}: {len(L)} trials, {L.ID.nunique()} participants", file=sys.stderr)
