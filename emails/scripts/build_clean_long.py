"""Build the `clean_long` participant data of the emails study as analysed in the paper.

Starts from the official long export (dataLongClean.csv, 3,539 rows) and applies the two item
corrections described in the paper (SM, "Errors in items preparation"):

* Email 268: its concept activations were wrong. Its NIC and IC trials stay excluded, but its NS and
  LO trials are kept, because those participants saw no concepts and the label was right.
  dataLongClean.csv dropped 268 in all four arms, so the NS and LO trials (24 + 22) are rebuilt
  from the raw export (dataComplete_CorrectLabelsCondition.csv), with the same derived columns.
* Email 751: the stored ModelAnswer is wrong; the label computed from its concept activations is
  right, and that is what NS/NIC/IC participants' sessions used (NIC and IC saw it). LO displayed
  the stored, wrong label, so its 751 trials (33) are dropped; in NS, NIC and IC, ModelAnswer and
  ModelAnswerCorrect are corrected.

Result: 3,552 rows (3,630 observations minus 78 excluded), the Study 1 data of the paper.
The rebuild is checked by regenerating every non-268 row from the raw export and comparing it with
dataLongClean.csv cell by cell.

  cd emails && uv run scripts/build_clean_long.py            # writes temp/User Study/dataLongPaper.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CODE = {"legitimate": 0, "fraudulent": 1}
STIM_268, STIM_751 = 268, 751


def long_from_wide(F, ids):
    """Rebuild dataLongClean-style rows from the raw wide export for the given participants."""
    F = F[F.ID.isin(ids)]
    out = []
    for i in range(1, 11):
        p = f"Stim{i}_"
        d = pd.DataFrame({"ID": F.ID.astype(int), "ExperimentalCondition": F.ExperimentalCondition,
                          "PresentationOrder": i, "StimID": F[p + "StimID"]})
        for c in ("CorrectAnswer", "ModelAnswer"):
            d[c] = F[p + c].map(CODE)
        d["TimeTabWasLeft"] = F[p + "TimeTabWasLeft"]
        d["TimeSpent"] = F[p + "TimeSpent"] / 60000
        d["TimesAnswerChanged"] = F[p + "TimesAnswerChanged"]
        d["ParticipantAnswer"] = F[p + "ParticipantAnswer"].map(CODE)
        d["Confidence"] = F[p + "Confidence"]
        for k in range(1, 7):
            for c in ("GT", "Detected", "Clicks"):
                d[f"Feature{k}_{c}"] = F[f"{p}Feature{k}_{c}"]
        clicks = d[[f"Feature{k}_Clicks" for k in range(1, 7)]].fillna(0)
        d["Interactions"] = (clicks > 0).any(axis=1).astype(int)
        d["ParticipantAnswerCorrect"] = (d.ParticipantAnswer == d.CorrectAnswer).astype(int)
        d["ModelAnswerCorrect"] = (d.ModelAnswer == d.CorrectAnswer).astype(int)
        d["Confidence_Adjusted"] = (d.Confidence - 7).abs()
        out.append(d)
    return pd.concat(out, ignore_index=True)


def build(data_dir):
    L = pd.read_csv(data_dir / "dataLongClean.csv")
    F = pd.read_csv(data_dir / "dataComplete_CorrectLabelsCondition.csv")
    R = long_from_wide(F, set(L.ID))
    R = R[R.StimID.notna()].astype({"StimID": int})
    # check: the rebuild equals the official long file on every row it contains
    key = ["ID", "PresentationOrder"]
    chk = R[R.StimID != STIM_268].merge(L, on=key, suffixes=("", "_official"))
    assert len(chk) == len(L), (len(chk), len(L))
    for c in L.columns:
        if c in key:
            continue
        a, b = chk[c], chk[c + "_official"]
        same = (a == b) | (a.isna() & b.isna())
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            same |= np.isclose(pd.to_numeric(a), pd.to_numeric(b), equal_nan=True)
        assert same.all(), (c, int((~same).sum()))
    # 268: NS and LO trials back in
    add = R[(R.StimID == STIM_268) & R.ExperimentalCondition.isin(["NoSupport", "LabelOnly"])]
    out = pd.concat([L, add[L.columns].astype(L.dtypes.to_dict())], ignore_index=True)
    # 751: drop LO, correct the model answer elsewhere
    m751 = out.StimID == STIM_751
    assert (out.loc[m751, "ModelAnswer"] != out.loc[m751, "CorrectAnswer"]).all()
    out = out[~(m751 & (out.ExperimentalCondition == "LabelOnly"))].copy()
    m751 = out.StimID == STIM_751
    out.loc[m751, "ModelAnswer"] = out.loc[m751, "CorrectAnswer"]
    out.loc[m751, "ModelAnswerCorrect"] = 1
    out = out.sort_values(key).reset_index(drop=True)
    assert len(out) == 3552 and out.ID.nunique() == 363
    return out, len(add)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="temp/User Study")
    a = ap.parse_args()
    d = Path(a.data_dir)
    out, n268 = build(d)
    out.to_csv(d / "dataLongPaper.csv", index=False)
    print(f"{len(out)} rows ({n268} NS/LO trials of 268 added, LO trials of 751 dropped) -> {d / 'dataLongPaper.csv'}")
    print(out.groupby("ExperimentalCondition").size().to_dict())
