"""Values of the skill radar (SM) -> results/radar.csv.

Axes: the six concepts and the task, all in % correct, as means of per-participant rates
(participant-level, like the paper's figures). Concept correct: the concept's value, as it stands,
has the sign of the annotation (value >= 0 <-> GT = 1, as in fig_concept_edits).

Groups, per study:
  NS, LO, NIC   participants' answers (task only: these participants judged no concepts)
  IC            participants' answers, and the concepts as they submitted them (after their edits)
  model         the CBM alone on the IC trials: original concepts and label
  model_edits   the CBM with the IC participants' edits: concepts and label after the edits
  model_perfect the CBM with a perfect user (paper, Results): every wrong concept set to the
                annotation, right ones left; concepts are then all right by construction
  model_precision  perfect-precision user: the participants' edits that corrected a wrong concept
                are kept, those that made a right concept wrong are undone (no harmful edit)
  model_recall  perfect-recall user: the participants' edits are kept, and every wrong concept they
                left unedited is corrected too (no missed correction)
  perfect = precision + recall.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES, load  # noqa: E402

rows = []
for study, cfg in STUDIES.items():
    L = load(study)

    def label(v):
        s = v @ cfg["beta"]
        return (s > 0).astype(int) if cfg["positive_gt0"] else (s <= 0).astype(int)

    def pp(df, cols):          # mean over participants of the per-participant rates, and n
        g = df.groupby("ID")[cols].mean()
        return list(100 * g.mean()), g.shape[0], len(df)

    for arm in ("NS", "LO", "NIC"):
        A = L[L.arm == arm].assign(task=lambda d: d.ParticipantAnswerCorrect)
        v, n, t = pp(A, ["task"])
        rows.append(dict(Study=study, Group=arm, **{f"c{i}": np.nan for i in range(1, 7)},
                         task=v[0], Participants=n, Trials=t))
    ic = L[L.arm == "IC"].reset_index(drop=True)
    det = ic[[f"Feature{i}_Detected" for i in range(1, 7)]].to_numpy(float)
    gt = ic[[f"Feature{i}_GT" for i in range(1, 7)]].to_numpy(int)
    clk = ic[[f"Feature{i}_Clicks" for i in range(1, 7)]].fillna(0).to_numpy()
    edited = np.where(clk % 2 == 1, np.where(det > 0, -1.0, 1.0), det)
    wrong = (det >= 0).astype(int) != gt
    perfect = np.where(wrong, np.where(gt == 1, 1.0, -1.0), det)
    flip = clk % 2 == 1
    precision = np.where(flip & wrong, edited, det)            # only the helpful edits
    recall = np.where(wrong & ~flip, perfect, edited)           # edits + every missed correction
    y = ic.CorrectAnswer.to_numpy()
    for grp, conc, task in [
        ("IC", edited, ic.ParticipantAnswerCorrect.to_numpy()),
        ("model", det, ic.ModelAnswerCorrect.to_numpy()),
        ("model_edits", edited, ic.ModelAnswerCorrect_Revised.to_numpy()),
        ("model_perfect", perfect, (label(perfect) == y).astype(int)),
        ("model_precision", precision, (label(precision) == y).astype(int)),
        ("model_recall", recall, (label(recall) == y).astype(int)),
    ]:
        ok = ((conc >= 0).astype(int) == gt).astype(float)
        D = pd.DataFrame(ok, columns=[f"c{i}" for i in range(1, 7)]).assign(task=task, ID=ic.ID)
        v, n, t = pp(D, [f"c{i}" for i in range(1, 7)] + ["task"])
        rows.append(dict(Study=study, Group=grp, **{f"c{i}": v[i - 1] for i in range(1, 7)},
                         task=v[6], Participants=n, Trials=t))
    # model with the edits must reproduce the stored revised label
    assert (label(edited) == ic.ModelAnswer_Revised.to_numpy())[(clk % 2 == 1).any(1)].all()

R = pd.DataFrame(rows)
(HERE / "results").mkdir(exist_ok=True)
R.to_csv(HERE / "results" / "radar.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(1).to_string(index=False))
