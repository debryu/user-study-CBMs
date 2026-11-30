"""Study 2 (birds) trials of ALL participants who completed the study, kept and excluded, for the
exclusion sensitivity analysis (SM) -> data/birds_completers.csv, data/birds_exclusions.csv.

Source: the Hub's "full" config of NWeak/CBM-user-study-cub (every participant, public condition
names; kept = in its clean_wide config), or with PAPER_DATA=drive the raw export
cub/temp/dataComplete.csv (internal condition names, mapped to the public ones; kept = in
dataWideClean.csv). Exclusion reasons as in the paper:
failing at least one attention check, or leaving the experiment tab more than three times.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from common.data import SOURCE, hub  # noqa: E402
RAW = ROOT / "cub" / "temp"
COND = {"NoSupport": "NoSupport", "BlackBox": "LabelOnly", "FixedCBM": "NonInteractiveConcepts",
        "InteractiveCBM": "InteractiveConcepts"}
COND.update({v: v for v in COND.values()})   # the Hub already uses the public names

if SOURCE == "hub":
    R = hub("birds", "full").astype(object).where(lambda d: d.notna(), "")   # as keep_default_na=False
    kept = set(hub("birds", "clean_wide").ID.astype(str))
else:
    R = pd.read_csv(RAW / "dataComplete.csv", keep_default_na=False)
    kept = set(pd.read_csv(RAW / "dataWideClean.csv").ID.astype(str))
R = R[R.Finished == "complete"].copy()
R["Kept"] = R.ID.astype(str).isin(kept).astype(int)
R["ExperimentalCondition"] = R.ExperimentalCondition.map(COND)
assert R.ExperimentalCondition.notna().all()
ac = [(R[f"AttentionCheck{k}_ParticipantAnswer"] == R[f"AttentionCheck{k}_CorrectAnswer"]) &
      (pd.to_numeric(R[f"AttentionCheck{k}_Confidence"], errors="coerce") == (1 if k == 1 else 13))
      for k in (1, 2)]
tabs = sum(pd.to_numeric(R[c], errors="coerce").fillna(0) for c in R.columns if c.endswith("TimeTabWasLeft"))
R["FailedAttentionCheck"] = (~(ac[0] & ac[1])).astype(int)
R["TabLeftOver3"] = (tabs > 3).astype(int)
rows = []
for i in range(1, 11):
    rows.append(pd.DataFrame({
        "ID": R.ID, "Kept": R.Kept, "ExperimentalCondition": R.ExperimentalCondition,
        "StimID": R[f"Stim{i}_StimID"],
        "ParticipantAnswerCorrect": (R[f"Stim{i}_ParticipantAnswer"] == R[f"Stim{i}_CorrectAnswer"]).astype(int),
        "ModelAnswerCorrect": (R[f"Stim{i}_ModelAnswer"] == R[f"Stim{i}_CorrectAnswer"]).astype(int)}))
L = pd.concat(rows, ignore_index=True)
(HERE / "data").mkdir(exist_ok=True)
L.to_csv(HERE / "data" / "birds_completers.csv", index=False)
E = R.groupby("ExperimentalCondition").agg(Completed=("ID", "size"), Kept=("Kept", "sum"),
                                           FailedAttentionCheck=("FailedAttentionCheck", "sum"),
                                           TabLeftOver3=("TabLeftOver3", "sum")).reset_index()
E["Excluded"] = E.Completed - E.Kept
E.to_csv(HERE / "data" / "birds_exclusions.csv", index=False)
print(E.to_string(index=False), file=sys.stderr)
# the reasons must explain the exclusions exactly
expl = (R.FailedAttentionCheck | R.TabLeftOver3).astype(bool)
print("excluded but no reason:", int((~expl & (R.Kept == 0)).sum()), " kept despite a reason:",
      int((expl & (R.Kept == 1)).sum()), file=sys.stderr)
