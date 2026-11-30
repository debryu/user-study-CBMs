"""Recompute in Python every non-GLMM number in the figures' R results and compare.

Run after the figures' run.sh:   uv run python paper_figures/check_python_vs_r.py
Checked: descriptives (means, SDs, SEs, counts) and the paired t tests of participants vs model. GLMM estimates and P values (lme4 / emmeans) have no faithful
Python equivalent and are listed as R-only. Exit code 1 if anything differs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common.data import STUDIES, load  # noqa: E402
from common.export import concepts  # noqa: E402

RES = {f: HERE / f / "results" for f in ("fig_agreement", "fig_accuracy", "fig_interventions")}
DATA = {s: load(s) for s in STUDIES}
SHORT = {"NoSupport": "NS", "LabelOnly": "LO", "NonInteractiveConcepts": "NIC", "InteractiveConcepts": "IC"}
fails, n_checked = [], 0


def same(where, got, want, tol=1e-6):
    global n_checked
    n_checked += 1
    if isinstance(want, (bool, np.bool_)) or isinstance(got, str):
        ok = got == want
    else:
        ok = np.isclose(float(got), float(want), rtol=tol, atol=tol)
    if not ok:
        fails.append(f"{where}: python {got} vs R {want}")


# ---------------------------------------------------------------- agreement a-d
S = pd.read_csv(RES["fig_agreement"] / "agreement_summary.csv")
Pp = pd.read_csv(RES["fig_agreement"] / "agreement_pairs.csv")
for (study, L), (dfn, lab, ok) in [(x, y) for x in DATA.items() for y in (
        ("original", "ModelAnswer", "ModelAnswerCorrect"), ("final", "ModelAnswer_Revised", "ModelAnswerCorrect_Revised"))]:
    d = L[L.arm.isin(["LO", "NIC", "IC"])].assign(agree=lambda x: x.ParticipantAnswer == x[lab])
    P = d.groupby(["arm", "ID"]).apply(lambda g: pd.Series({
        "overall": g.agree.mean(),
        "appropriate": g.agree[g[ok] == 1].mean(),
        "inappropriate": g.agree[g[ok] == 0].mean()}), include_groups=False).reset_index()
    for m in ("overall", "appropriate", "inappropriate"):
        G = {a: P[(P.arm == a)][m].dropna().values for a in ("LO", "NIC", "IC")}
        for a, y in G.items():
            r = S[(S.Study == study) & (S.Definition == dfn) & (S.Measure == m) & (S.Condition == a)].iloc[0]
            same(f"agreement {study} {dfn} {m} {a} mean", 100 * y.mean(), r.Mean)
            same(f"agreement {study} {dfn} {m} {a} SE", 100 * y.std(ddof=1) / np.sqrt(len(y)), r.SE)
            same(f"agreement {study} {dfn} {m} {a} SD", 100 * y.std(ddof=1), r.SD)
            same(f"agreement {study} {dfn} {m} {a} N", len(y), r.N)

# ---------------------------------------------------------------- agreement e,f (descriptives)
ST = pd.read_csv(RES["fig_agreement"] / "stimtypes_results.csv")
for study, L in DATA.items():
    mc, rc, it = L.ModelAnswerCorrect, L.ModelAnswerCorrect_Revised, L.Interactions
    L = L.assign(StimType=np.select(
        [(mc == 0) & (it == 0), (mc == 0) & (it == 1) & (rc == 0), (mc == 0) & (it == 1) & (rc == 1),
         (mc == 1) & (it == 0), (mc == 1) & (it == 1) & (rc == 1), (mc == 1) & (it == 1) & (rc == 0)],
        ["Incorrect_NoIntervention", "Incorrect_Intervention_Unchanged", "Incorrect_Intervention_Changed",
         "Correct_NoIntervention", "Correct_Intervention_Unchanged", "Correct_Intervention_Changed"], "NA"))
    for t, g in ST[ST.Study == study].groupby("StimType"):
        ic = L[(L.arm == "IC") & (L.StimType == t)]
        nic = L[(L.arm == "NIC") & L.StimID.isin(ic.StimID)]
        for cond, x in (("IC", ic), ("NIC", nic)):
            r = g[g.Condition == cond].iloc[0]
            y = x.ParticipantAnswerCorrect.values
            same(f"stimtypes {study} {t} {cond} accuracy", 100 * y.mean(), r.Accuracy)
            same(f"stimtypes {study} {t} {cond} SE", 100 * y.std(ddof=1) / np.sqrt(len(y)), r.SE)
            same(f"stimtypes {study} {t} {cond} trials", len(y), r.Trials)
            same(f"stimtypes {study} {t} {cond} participants", x.ID.nunique(), r.Participants)
        same(f"stimtypes {study} {t} items", ic.StimID.nunique(), g.Items.iloc[0])

# ---------------------------------------------------------------- accuracy
AS = pd.read_csv(RES["fig_accuracy"] / "accuracy_summary.csv")
AV = pd.read_csv(RES["fig_accuracy"] / "accuracy_vs_model.csv")
for study, L in DATA.items():
    P = L.groupby(["ExperimentalCondition", "ID"]).agg(
        Model=("ModelAnswerCorrect", "mean"), Participant=("ParticipantAnswerCorrect", "mean")).reset_index()
    praw = {}
    for cond, g in P.groupby("ExperimentalCondition"):
        a = SHORT[cond]
        r = AS[(AS.Study == study) & (AS.Condition == a)].iloc[0]
        y, mo = g.Participant.values, g.Model.values
        same(f"accuracy {study} {a} mean", 100 * y.mean(), r.Mean)
        same(f"accuracy {study} {a} SD", 100 * y.std(ddof=1), r.SD)
        same(f"accuracy {study} {a} SE", 100 * y.std(ddof=1) / np.sqrt(len(y)), r.SE)
        same(f"accuracy {study} {a} model", 100 * mo.mean(), r.Model)
        same(f"accuracy {study} {a} model SE", 100 * mo.std(ddof=1) / np.sqrt(len(mo)), r.ModelSE)
        same(f"accuracy {study} {a} N", len(y), r.N)
        t = stats.ttest_rel(mo, y)
        dd = mo - y
        v = AV[(AV.Study == study) & (AV.Condition == a)].iloc[0]
        same(f"accuracy {study} {a} human vs model t", t.statistic, v.t)
        same(f"accuracy {study} {a} human vs model p", t.pvalue, v.p_raw)
        same(f"accuracy {study} {a} Cohen's d", dd.mean() / dd.std(ddof=1), v.d_paired)
        praw[a] = t.pvalue
    for a, p in praw.items():
        same(f"accuracy {study} {a} human vs model p_bonf", min(1, 4 * p),
             AV[(AV.Study == study) & (AV.Condition == a)].p_Bonferroni.iloc[0])

# ---------------------------------------------------------------- interventions
IS = pd.read_csv(RES["fig_interventions"] / "interventions_summary.csv", dtype={"Concept": str})
for study, L in DATA.items():
    C = concepts(L)
    for (conc, k), g in list(C.groupby(["Concept", "ModelConceptDetectionCorrect"])) + \
            [(("All", k), g) for k, g in C.groupby("ModelConceptDetectionCorrect")]:
        r = IS[(IS.Study == study) & (IS.Concept == str(conc)) & (IS.ModelConceptDetectionCorrect == k)].iloc[0]
        p = g.Clicks_Binary.mean()
        same(f"interventions {study} concept {conc} k={k} cells", len(g), r.Cells)
        same(f"interventions {study} concept {conc} k={k} clicked", g.Clicks_Binary.sum(), r.Clicked)
        same(f"interventions {study} concept {conc} k={k} pct", 100 * p, r.Pct)
        same(f"interventions {study} concept {conc} k={k} SE", 100 * np.sqrt(p * (1 - p) / len(g)), r.SE)

print(f"{n_checked} numbers compared, {len(fails)} differ")
for f in fails:
    print("  DIFF", f)
print("R only (GLMMs, not recomputed): agreement_pairs, stimtypes_results OR/z/p, accuracy_omnibus, "
      "accuracy_pairs, interventions_glmm")
sys.exit(1 if fails else 0)
