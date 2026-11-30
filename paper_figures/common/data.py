"""Trial-level data of both studies, as every paper figure uses it.

One row per trial (participant x stimulus). Two sources, chosen with PAPER_DATA:

  hub (default)  the published clean_long configs on the Hugging Face Hub,
                 NWeak/CBM-user-study-emails and NWeak/CBM-user-study-cub. They equal, cell by
                 cell, the files of the collaborators' final analysis (dataEmail_Long.csv,
                 dataImage_Long.csv): email 751 and email 268 already handled as below, CUB concept
                 ground truth already species-level. Needs no local data.
  drive          the official cleaned Drive exports, emails/temp/User Study/dataLongClean.csv and
                 cub/temp/dataLongClean.csv (see CLAUDE.md "Populating local data"), to which the
                 corrections below are applied here. Gives the same results.

Definitions shared by all figures:

* Label after edits (IC only), ModelAnswer_Revised: each click on a concept flips it, so a concept
  with an odd click count is set to -1 if its activation was positive and +1 otherwise; even
  counts (zero included) keep the original activation. The label is recomputed with the model's
  weights (BETA). Same rule as finalConcepts() in the collaborators' Analyses_Final.R.
* Edited trial, Interactions == 1: the participant clicked any concept, including trials where
  every concept ended back at its original value. Equals the raw Interactions flag.
* Email 751: the stored ModelAnswer is wrong, but the label its concept activations give is right.
  SoSci computed the NIC / IC label from the activations, so those participants saw the right
  label; LO displayed the stored, wrong one. The model's own answer (also for NS) is therefore the
  activation-based one, except in LO. It is the only item where the two disagree; the loader
  asserts this. Confirmed by the co-authors. The LO trials of 751 showed a wrong label by mistake
  and are dropped, as stated in the paper (footnote on human errors, Results); the NS, NIC and IC
  trials of 751 are kept with the model answer recoded as correct.
* Email 268: its concept activations were wrong, so its NIC and IC trials are excluded (paper,
  SM "Errors in items preparation"). Its NS and LO trials are kept, since those participants saw no
  concepts and the label was right. dataLongClean.csv drops 268 in all four arms, so the NS and LO
  trials are taken back from the raw export dataComplete.csv (kept participants only).
* Concept ground truth, Study 2: CUB's own species-level annotation, as in the paper (Methods) and
  the co-authors' analysis files: Le Conte's sparrow has the first three concepts and not the last
  three, Savannah sparrow the reverse. cub/temp/dataLongClean.csv instead carries the per-image
  annotations of our own check (CheckGroundTruth), which the paper does not use, so the loader
  overwrites Feature1..6_GT. With these values the "perfect user" reaches 100% in Study 2.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARM = {"NoSupport": "NS", "LabelOnly": "LO", "NonInteractiveConcepts": "NIC",
       "InteractiveConcepts": "IC"}
STUDIES = {
    # weights of the label predictor over Feature1..6; emails: 1 = fraudulent when score <= 0,
    # birds: 1 = Savannah sparrow when score > 0
    "emails": dict(path=ROOT / "emails" / "temp" / "User Study", prefix="E_", positive_gt0=False,
                   beta=np.array([-1.469, -1.318, -1.652, 0.429, 0.605, 0.400]),
                   title="Study 1: Emails"),
    "birds": dict(path=ROOT / "cub" / "temp", prefix="C_", positive_gt0=True,
                  beta=np.array([-0.70998989] * 3 + [0.70998989] * 3),
                  title="Study 2: Bird images"),
}
HUB = {"emails": "NWeak/CBM-user-study-emails", "birds": "NWeak/CBM-user-study-cub"}
SOURCE = os.environ.get("PAPER_DATA", "hub")
assert SOURCE in ("hub", "drive"), SOURCE
STIM_751 = 751
STIM_268 = 268
RAW_ARM = {"None": "NoSupport", "BlackBox": "LabelOnly"}
EMAIL_CODE = {"legitimate": 0, "fraudulent": 1}


def load(study):
    """Long data of one study with the derived columns described in the module docstring."""
    cfg = STUDIES[study]
    L = hub(study, "clean_long") if SOURCE == "hub" else pd.read_csv(cfg["path"] / "dataLongClean.csv")
    assert L.ExperimentalCondition.isin(ARM).all()
    L.insert(0, "Study", study)
    L["arm"] = L.ExperimentalCondition.map(ARM)
    if study == "birds":
        for i in range(1, 7):  # CorrectAnswer: 0 = Le Conte's, 1 = Savannah
            L[f"Feature{i}_GT"] = 1 - L.CorrectAnswer if i <= 3 else L.CorrectAnswer

    det = L[[f"Feature{i}_Detected" for i in range(1, 7)]].to_numpy(float)
    clk = L[[f"Feature{i}_Clicks" for i in range(1, 7)]].fillna(0).to_numpy()
    odd = clk % 2 == 1

    def label(v):
        score = v @ cfg["beta"]
        return (score > 0).astype(int) if cfg["positive_gt0"] else (score <= 0).astype(int)

    # the stored model answer must equal the activation-based one, except email 751 (see above)
    assert (L.ModelAnswerCorrect == (L.ModelAnswer == L.CorrectAnswer)).all()
    assert (L.ParticipantAnswerCorrect == (L.ParticipantAnswer == L.CorrectAnswer)).all()
    recon = label(det)
    bad = recon != L.ModelAnswer
    if SOURCE == "drive":
        expected_bad = (L.StimID == STIM_751) if study == "emails" else False
    else:   # on the Hub 751 is already recoded and its LO trials dropped
        expected_bad = False
        assert not ((L.StimID == STIM_751) & (L.arm == "LO")).any()
    assert (bad == expected_bad).all(), sorted(L.StimID[bad].unique())
    L["ModelAnswer_recorded"] = L.ModelAnswer
    fix = bad & (L.arm != "LO")
    L.loc[fix, "ModelAnswer"] = recon[fix]
    L["ModelAnswerCorrect"] = (L.ModelAnswer == L.CorrectAnswer).astype(int)
    keep = ~(bad & (L.arm == "LO")).to_numpy()
    L, det, clk, odd = L[keep].reset_index(drop=True), det[keep], clk[keep], odd[keep]

    ic = (L.arm == "IC").to_numpy()
    final = np.where(odd, np.where(det > 0, -1.0, 1.0), det)
    L["ModelAnswer_Revised"] = np.where(ic & odd.any(axis=1), label(final), L.ModelAnswer)
    L["ModelAnswerCorrect_Revised"] = (L.ModelAnswer_Revised == L.CorrectAnswer).astype(int)
    edited = ic & (clk > 0).any(axis=1)
    assert (edited == ((L.Interactions > 0) & ic)).all()
    L["Interactions"] = edited.astype(int)
    if study == "emails" and SOURCE == "drive":
        L = pd.concat([L, _email_268_ns_lo(cfg["path"], L.columns)], ignore_index=True)
    if study == "emails":   # 268: NS and LO trials only
        assert set(L.arm[L.StimID == STIM_268]) == {"NS", "LO"}
    return L


def hub(study, config):
    """One config of the study's participant dataset on the Hub (split "test"), as a DataFrame."""
    from datasets import load_dataset
    return load_dataset(HUB[study], config, split="test").to_pandas()


def _email_268_ns_lo(path, columns):
    """NS and LO trials of email 268 of the kept participants, from the raw export (see above)."""
    R = pd.read_csv(path / "dataComplete.csv", keep_default_na=False)
    kept = set(pd.read_csv(path / "dataWideClean.csv").ID.astype(str))
    R = R[R.ID.astype(str).isin(kept) & R.ExperimentalCondition.isin(RAW_ARM)]
    rows = []
    for i in range(1, 11):
        x = R[R[f"Stim{i}_StimID"].astype(str) == str(STIM_268)]
        if x.empty:
            continue
        d = pd.DataFrame({"Study": "emails", "ID": x.ID.astype(int).to_numpy(),
                          "ExperimentalCondition": x.ExperimentalCondition.map(RAW_ARM).to_numpy(),
                          "PresentationOrder": i, "StimID": STIM_268})
        for c in ("CorrectAnswer", "ModelAnswer", "ParticipantAnswer"):
            d[c] = x[f"Stim{i}_{c}"].map(EMAIL_CODE).to_numpy()
        rows.append(d)
    E = pd.concat(rows, ignore_index=True)
    assert E[["CorrectAnswer", "ModelAnswer", "ParticipantAnswer"]].notna().all().all()
    E["arm"] = E.ExperimentalCondition.map(ARM)
    E["ModelAnswer_recorded"] = E.ModelAnswer
    E["ModelAnswerCorrect"] = (E.ModelAnswer == E.CorrectAnswer).astype(int)
    E["ParticipantAnswerCorrect"] = (E.ParticipantAnswer == E.CorrectAnswer).astype(int)
    E["ModelAnswer_Revised"] = E.ModelAnswer
    E["ModelAnswerCorrect_Revised"] = E.ModelAnswerCorrect
    E["Interactions"] = 0
    return E.reindex(columns=columns)
