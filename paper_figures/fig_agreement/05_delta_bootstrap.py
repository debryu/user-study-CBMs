"""Item-matched IC - NIC accuracy difference per trial type, with two bootstraps:
results/ic_nic_delta.csv (read by 06_plot_delta.py).

Trial types are those of 03_stimtypes_glmm.R (original label right / wrong x not edited / edited,
label unchanged / edited, label changed), from common/data.py.

Delta (percentage points) = mean over the IC trials of a type of (IC trial correct - NIC accuracy
on that trial's item). This compares IC and NIC on the same items, weighted by how often each item
appears among the IC trials of the type.

95% percentile intervals and two-sided P from 20,000 resamples, Bonferroni x6 (as the GLMM):
  items+participants  resample the study's items, the IC participants and the NIC participants
                      (generalises to new items);
  participants        items fixed; resample IC and NIC participants (conditional on these items).
P = 2 x min(share of resampled Deltas <= 0, share >= 0), using (k + 1) / (B + 1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import load  # noqa: E402

B, CHUNK, SEED, N_TYPES = 20_000, 1_000, 0, 6
TYPES = ["Correct_Intervention_Changed", "Incorrect_Intervention_Unchanged",
         "Incorrect_NoIntervention", "Incorrect_Intervention_Changed",
         "Correct_Intervention_Unchanged", "Correct_NoIntervention"]


def stim_type(L):
    orig = np.where(L.ModelAnswerCorrect == 1, "Correct", "Incorrect")
    act = np.where(L.Interactions == 0, "NoIntervention",
                   np.where(L.ModelAnswer_Revised != L.ModelAnswer, "Intervention_Changed",
                            "Intervention_Unchanged"))
    return pd.Series(orig, index=L.index) + "_" + act


def onehot(codes, n):
    M = np.zeros((len(codes), n))
    M[np.arange(len(codes)), codes] = 1
    return M


def study_deltas(study, rng):
    L = load(study)
    L = L[L.arm.isin(["IC", "NIC"])].copy()
    L["type"] = stim_type(L)
    items = np.sort(L.StimID.unique())
    item_ix = {s: k for k, s in enumerate(items)}
    N, I = L[L.arm == "NIC"], L[L.arm == "IC"]
    pN, pI = np.sort(N.ID.unique()), np.sort(I.ID.unique())
    n_it = len(items)
    N_item = onehot(N.StimID.map(item_ix).to_numpy(), n_it)                # NIC trials x items
    N_pid = np.searchsorted(pN, N.ID.to_numpy())
    yN = N.ParticipantAnswerCorrect.to_numpy(float)

    def nic_acc(vN):
        """per-item NIC accuracy for each row of participant weights vN (b x NIC participants)."""
        W = vN[:, N_pid]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W * yN) @ N_item / (W @ N_item)

    out = []
    for t in TYPES:
        T = I[I.type == t]
        if T.empty:
            continue
        it = T.StimID.map(item_ix).to_numpy()
        pid = np.searchsorted(pI, T.ID.to_numpy())
        y = T.ParticipantAnswerCorrect.to_numpy(float)
        acc0 = nic_acc(np.ones((1, len(pN))))[0]
        delta = 100 * np.mean(y - acc0[it])
        row = dict(Study=study, StimType=t, Delta=delta, IC_trials=len(T),
                   IC_participants=T.ID.nunique(), Items=T.StimID.nunique(),
                   IC_accuracy=100 * y.mean(), NIC_matched_accuracy=100 * acc0[it].mean())
        for scheme in ("items+participants", "participants"):
            r = np.random.default_rng([SEED, TYPES.index(t), scheme == "participants"])
            bs = []
            for _ in range(B // CHUNK):
                vI = r.multinomial(len(pI), np.full(len(pI), 1 / len(pI)), CHUNK)
                vN = r.multinomial(len(pN), np.full(len(pN), 1 / len(pN)), CHUNK)
                wI = (r.multinomial(n_it, np.full(n_it, 1 / n_it), CHUNK)
                      if scheme == "items+participants" else np.ones((CHUNK, n_it)))
                acc = nic_acc(vN)[:, it]                                       # b x trials
                w = wI[:, it] * vI[:, pid]
                ok = ~np.isnan(acc)
                w = np.where(ok, w, 0)
                diff = np.where(ok, y - acc, 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bs.append(100 * (w * diff).sum(1) / w.sum(1))
            bs = np.concatenate(bs)
            bs = bs[~np.isnan(bs)]     # resamples that drew none of the type's trials
            k = min((bs <= 0).sum(), (bs >= 0).sum())
            p = min(1.0, 2 * (k + 1) / (len(bs) + 1))
            key = "ip" if scheme == "items+participants" else "p"
            row.update({f"lo_{key}": np.percentile(bs, 2.5), f"hi_{key}": np.percentile(bs, 97.5),
                        f"p_raw_{key}": p, f"p_Bonferroni_{key}": min(1.0, N_TYPES * p),
                        f"valid_resamples_{key}": len(bs)})
        out.append(row)
    return out


def main():
    rng = np.random.default_rng(SEED)
    R = pd.DataFrame(study_deltas("emails", rng) + study_deltas("birds", rng))
    (HERE / "results").mkdir(exist_ok=True)
    R.to_csv(HERE / "results" / "ic_nic_delta.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(R[["Study", "StimType", "IC_trials", "Delta", "lo_ip", "hi_ip", "p_Bonferroni_ip",
                 "lo_p", "hi_p", "p_Bonferroni_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
