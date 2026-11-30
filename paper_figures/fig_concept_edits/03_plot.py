"""Draw the concept-edits figure (SM) from the R results: fig_concept_edits.{pdf,png}.

a,b  agreement with a wrong label (mean of per-participant rates, +- 1 SE). IC twice: against the
     original label (what LO and NIC participants also saw) and against the label after the
     participant's own edits. Brackets: GLMM pairwise ORs (Bonferroni x3) where P < .05, and the
     paired t test of IC original vs after edits.
c,d  share of concepts flipped by IC participants, by whether the model's concept was wrong
     (annotation) and by whether flipping it would change or reinforce the original label
     (+- 1 SE, binomial). Brackets: GLMM wrong vs right within each direction, Bonferroni x2.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import (ARM_COL, ARM_NAME, CONCEPT_COL, CONCEPT_TXT, GREY_DARK, RC, ST, WIDTH_IN,  # noqa: E402
                          brackets, fmt_p, n_above, panel_letter, save)

RES = HERE / "results"
SUMM = pd.read_csv(RES / "inappropriate_summary.csv")
TESTS = pd.read_csv(RES / "inappropriate_tests.csv")
FLIPS = pd.read_csv(RES / "flips_summary.csv")
FG = pd.read_csv(RES / "flips_glmm.csv")
BIG_VAL = 9
HATCH = "////"
BARS = [("LO", "LO"), ("NIC", "NIC"), ("IC_original", "IC\noriginal label"),
        ("IC_edited", "IC\nlabel after own edits")]
CODE = {"LO": "LO", "NIC": "NIC", "IC": "IC_original"}


W = 0.26                                    # bar step, as in Fig. 5
XPOS = {"LO": -W, "NIC": 0, "IC_original": W, "IC_edited": 1}
HATCH_COL = "#6F93CF"                       # hatch lines on the IC fill: original label, before edits


def agreement_panel(ax, study):
    S = SUMM[SUMM.Study == study].set_index("Bar")
    for k, _ in BARS:
        m, se = S.loc[k, "Mean"], S.loc[k, "SE"]
        col = ARM_COL[k.split("_")[0]]
        hatched = k == "IC_original"   # solid IC = final label, as in Fig. 5
        ax.bar(XPOS[k], m, W * 0.92, color=col, edgecolor=HATCH_COL if hatched else "black",
               hatch=HATCH if hatched else None, linewidth=0 if hatched else ST["edge_lw"], zorder=2)
        ax.bar(XPOS[k], m, W * 0.92, fill=False, edgecolor="black", linewidth=ST["edge_lw"], zorder=2.1)
        ax.errorbar(XPOS[k], m, yerr=se, color="black", capsize=ST["cap"], lw=ST["err_lw"],
                    capthick=ST["err_lw"], zorder=3)
        box = dict(fc=col, ec="none", pad=0.6) if hatched else None
        ax.text(XPOS[k], 4, f"{m:.0f}", ha="center", va="bottom", color="white",
                fontsize=BIG_VAL, fontweight="bold", zorder=4, bbox=box)
        n_above(ax, XPOS[k], 4, S.loc[k, "Trials"], "white", BIG_VAL + 2.5,
                bbox=dict(fc=col, ec="none", pad=0.4) if hatched else None)
    T = TESTS[(TESTS.Study == study) & (TESTS.p < .05)]
    sig = [(CODE.get(a, a), CODE.get(b, b), p) for a, b, p in zip(T.A, T.B, T.p)]
    top = max(S.Mean + S.SE)
    brackets(ax, XPOS, sig, base=top + 6, step=11)
    ax.set_xticks([0, 1], ["Original model label", "Final label, after IC\nparticipants' own edits"])
    ax.set_xlim(-0.55, 1.4)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Agreement with the model (%)")
    ax.tick_params(axis="x", length=0)


def flips_panel(ax, study, width=0.36):
    F = FLIPS[FLIPS.Study == study]
    G = FG[FG.Study == study]
    for g, against in enumerate((1, 0)):
        for w, dx in ((1, -width / 2), (0, width / 2)):
            r = F[(F.Against == against) & (F.Wrong == w)].iloc[0]
            col = CONCEPT_COL[1 - w]
            ax.bar(g + dx, r.Pct, width * 0.92, color=col, edgecolor="black", linewidth=ST["edge_lw"], zorder=2)
            ax.errorbar(g + dx, r.Pct, yerr=r.SE, color="black", capsize=ST["cap"], lw=ST["err_lw"],
                        capthick=ST["err_lw"], zorder=3)
            inside = r.Pct >= 7
            vy = 1 if inside else r.Pct + r.SE + 1
            ax.text(g + dx, vy, f"{r.Pct:.0f}", ha="center", va="bottom",
                    color=CONCEPT_TXT[1 - w] if inside else GREY_DARK, fontsize=BIG_VAL, fontweight="bold", zorder=4)
            n_above(ax, g + dx, vy, r.Cells, CONCEPT_TXT[1 - w] if inside else GREY_DARK, BIG_VAL + 2.5)
        p = G[G.Against == against].p_Bonferroni.iloc[0]
        top = F[F.Against == against].eval("Pct + SE").max()
        brackets(ax, {"w": g - width / 2, "r": g + width / 2}, [("w", "r", p)], base=top + 4, tick=1.5)
    ax.set_xticks([0, 1], ["Editing it would overturn\nthe original label",
                           "Editing it would reinforce\nthe original label"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 50)
    ax.set_yticks(range(0, 51, 10))
    ax.set_ylabel("Concepts edited (% of IC trials)")
    ax.tick_params(axis="x", length=0)


def main():
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(WIDTH_IN, 4.7))
        top = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.895, bottom=0.625, wspace=0.25)
        bot = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.425, bottom=0.165, wspace=0.25)
        cols = [(0.085, 0.51), (0.56, 0.985)]
        for c, study in enumerate(("emails", "birds")):
            x0, x1 = cols[c]
            fig.text((x0 + x1) / 2, 0.985, STUDIES[study]["title"], ha="center", va="top",
                     fontsize=7.5, fontweight="bold")
            ax = fig.add_subplot(top[0, c])
            agreement_panel(ax, study)
            ax.set_title("Inappropriate agreement, with the original and the final label", loc="left")
            panel_letter(fig, ax, "ab"[c], x=x0 - 0.075)
            ax = fig.add_subplot(bot[0, c])
            flips_panel(ax, study)
            ax.set_title("Concepts edited in IC, by the model's concept and the label", loc="left")
            panel_letter(fig, ax, "cd"[c], x=x0 - 0.075)
        h = [Patch(facecolor=ARM_COL[a], edgecolor="black", linewidth=0.4) for a in ("LO", "NIC", "IC")]
        h.append(Patch(facecolor=ARM_COL["IC"], edgecolor=HATCH_COL, hatch=HATCH, linewidth=0))
        h += [Patch(facecolor=CONCEPT_COL[k], edgecolor="black", linewidth=0.4) for k in (0, 1)]
        lab = [ARM_NAME[a] for a in ("LO", "NIC", "IC")] + ["IC, original model label (before edits)",
                                                             "Model's concept wrong", "Model's concept right"]
        fig.legend(h[:4], lab[:4], loc="center", ncol=4, bbox_to_anchor=(0.5, 0.515), handlelength=1.2,
                   handleheight=0.8, handletextpad=0.4, columnspacing=1.5)
        fig.legend(h[4:], lab[4:], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handlelength=1.2,
                   handleheight=0.8, handletextpad=0.4, columnspacing=1.5)
        save(fig, HERE / "fig_concept_edits")
    print("wrote", HERE / "fig_concept_edits.pdf")


if __name__ == "__main__":
    main()
