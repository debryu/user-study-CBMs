"""Build the `clean_wide` participant data of the emails study, consistent with `clean_long`.

Starts from the official wide export (dataWideClean.csv, 363 participants), which blanks email 268
in every slot, and applies the two item corrections of the paper (SM, "Errors in items
preparation"), exactly as build_clean_long.py does for the long data:

* Email 268: its slots are restored from the raw export (dataComplete_CorrectLabelsCondition.csv,
  answers coded 0 = legitimate, 1 = fraudulent as in dataWideClean) for NoSupport and LabelOnly
  participants, who saw no concepts and the right label; they stay blank for NonInteractiveConcepts
  and InteractiveConcepts participants.
* Email 751: in LabelOnly, which displayed the wrong stored label, its slot is blanked; in the other
  conditions Stim{i}_ModelAnswer is corrected to the label computed from its concept activations
  (fraudulent, 1), the one the study used.

The participant-level summaries (TotalTimesTabLeft, TotalFraudulentAnswers, AverageAccuracy,
TotalInteractions, TrustIndex) are left as recorded: they are computed over all ten slots as
presented. The result is checked against clean_long: every non-blank slot is one clean_long row,
with the same values, and vice versa.

  cd emails && uv run scripts/build_clean_wide.py      # writes temp/User Study/dataWidePaper.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_clean_long import build as build_clean_long

CODE = {"legitimate": 0, "fraudulent": 1}
STIM_268, STIM_751 = 268, 751
ANSWERS = ("CorrectAnswer", "ModelAnswer", "ParticipantAnswer")


def slot_cols(W, i):
    return [c for c in W.columns if c.startswith(f"Stim{i}_")]


def build(data_dir):
    W = pd.read_csv(data_dir / "dataWideClean.csv")
    F = pd.read_csv(data_dir / "dataComplete_CorrectLabelsCondition.csv").set_index("ID")
    n268 = n751_lo = n751 = 0
    for i in range(1, 11):
        cols = slot_cols(W, i)
        rcols = [c for c in cols if c in F.columns]           # Stim{i}_Interactions is derived
        raw = F.loc[W.ID, rcols].reset_index(drop=True)
        for c in ANSWERS:
            raw[f"Stim{i}_{c}"] = raw[f"Stim{i}_{c}"].map(CODE)
        is268 = (raw[f"Stim{i}_StimID"] == STIM_268).to_numpy()
        assert W.loc[is268, f"Stim{i}_StimID"].isna().all()          # blanked in dataWideClean
        restore = is268 & W.ExperimentalCondition.isin(["NoSupport", "LabelOnly"]).to_numpy()
        W.loc[restore, rcols] = raw.loc[restore, rcols].to_numpy()
        clicks = W.loc[restore, [f"Stim{i}_Feature{k}_Clicks" for k in range(1, 7)]].fillna(0)
        W.loc[restore, f"Stim{i}_Interactions"] = (clicks > 0).any(axis=1).astype(int)
        n268 += restore.sum()
        is751 = (W[f"Stim{i}_StimID"] == STIM_751).to_numpy()
        lo = is751 & (W.ExperimentalCondition == "LabelOnly").to_numpy()
        W.loc[lo, cols] = np.nan
        n751_lo += lo.sum()
        fix = is751 & ~lo
        assert (W.loc[fix, f"Stim{i}_CorrectAnswer"] == 1).all()
        W.loc[fix, f"Stim{i}_ModelAnswer"] = 1
        n751 += fix.sum()
    return W, dict(restored_268=int(n268), blanked_751_LO=int(n751_lo), recoded_751=int(n751))


def check(W, L):
    """Every non-blank slot of W is one row of L with the same values, and vice versa."""
    rows = []
    for i in range(1, 11):
        p = f"Stim{i}_"
        d = pd.DataFrame({"ID": W.ID, "PresentationOrder": i, "StimID": W[p + "StimID"]})
        for c in ANSWERS + ("Confidence", "TimeTabWasLeft", "TimesAnswerChanged", "Interactions"):
            d[c] = W[p + c]
        d["TimeSpent"] = W[p + "TimeSpent"] / 60000
        for k in range(1, 7):
            for c in ("GT", "Detected", "Clicks"):
                d[f"Feature{k}_{c}"] = W[f"{p}Feature{k}_{c}"]
        rows.append(d[d.StimID.notna()])
    M = pd.concat(rows).merge(L, on=["ID", "PresentationOrder"], how="outer", suffixes=("_w", "_l"),
                              indicator=True)
    assert (M._merge == "both").all(), M._merge.value_counts()
    for c in [c[:-2] for c in M.columns if c.endswith("_w")]:
        a, b = pd.to_numeric(M[c + "_w"]), pd.to_numeric(M[c + "_l"])
        assert np.isclose(a, b, equal_nan=True).all(), c
    return len(M)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="temp/User Study")
    data_dir = Path(ap.parse_args().data_dir)
    W, counts = build(data_dir)
    L, _ = build_clean_long(data_dir)
    n = check(W, L)
    print(counts, f"; {n} slots match clean_long")
    W.to_csv(data_dir / "dataWidePaper.csv", index=False)


if __name__ == "__main__":
    main()
