"""Draw the interventions figure from the R results: fig_interventions.{pdf,png}.

a,b  share of concepts the IC participants clicked, per concept and over all concepts, split by
     whether the model's detection of that concept was wrong or right (trial x concept cells;
     +- 1 SE over cells). Bracket on "All": P of the GLMM comparing clicks on wrongly vs rightly
     detected concepts, with random intercepts for participant, item and concept.
     n (above the panel, model-wrong row on top, model-right below): trial x concept cells behind
     each bar.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import (CONCEPT_COL, CONCEPT_NAMES, CONCEPT_TXT, GREY_MID, NEUTRAL, RC, ST,  # noqa: E402
                          WIDTH_IN, fmt_p, panel_letter, save)

SUMM = pd.read_csv(HERE / "results" / "interventions_summary.csv", dtype={"Concept": str})
TEST = pd.read_csv(HERE / "results" / "interventions_glmm.csv").set_index("Study")
YMAX = 50
N_FS = 5.5                      # counts above the bars, same size as the bar values
N_ROW_PT = {0: 9.0, 1: 2.0}     # row offsets above the axes (pt): model wrong on top, right below
N_COL = {0: CONCEPT_COL[0], 1: "#2E7D32"}   # bar colours; darker green so the text reads on white


def concept_bars(ax, study, width=0.36):
    S = SUMM[SUMM.Study == study]
    groups = [str(i) for i in range(1, 7)] + ["All"]
    xs = list(range(6)) + [6.6]          # small gap before the overall group
    for x, g in zip(xs, groups):
        for k, dx in ((0, -width / 2), (1, width / 2)):
            r = S[(S.Concept == g) & (S.ModelConceptDetectionCorrect == k)].iloc[0]
            ax.bar(x + dx, r.Pct, width * 0.92, color=CONCEPT_COL[k], edgecolor="black",
                   linewidth=ST["edge_lw"], zorder=2)
            ax.errorbar(x + dx, r.Pct, yerr=r.SE, color="black", capsize=ST["cap"] * 0.8,
                        lw=ST["err_lw"], capthick=ST["err_lw"], zorder=3)
            # counts in two rows above the panel (wrong on top, right below), horizontal
            ax.text(x + dx, YMAX, f"{r.Cells:,.0f}", ha="center", va="bottom", color=N_COL[k],
                    fontsize=N_FS, clip_on=False,
                    transform=ax.transData + ScaledTranslation(0, N_ROW_PT[k] / 72, ax.figure.dpi_scale_trans))
            if r.Pct >= 7:   # value inside the bar, at its base
                ax.text(x + dx, 0.8, f"{r.Pct:.0f}", ha="center", va="bottom", color=CONCEPT_TXT[k],
                        fontsize=ST["barval"] - 0.5, fontweight="bold", zorder=4)
            else:            # short bar: value above the error bar
                ax.text(x + dx, r.Pct + r.SE + 0.6, f"{r.Pct:.0f}", ha="center", va="bottom",
                        color="#4D4D4D", fontsize=ST["barval"] - 0.5, fontweight="bold", zorder=4)
    t = TEST.loc[study]
    a = S[S.Concept == "All"].set_index("ModelConceptDetectionCorrect")
    top = max(a.Pct + a.SE) + 4
    x0, x1 = 6.6 - width / 2, 6.6 + width / 2
    ax.plot([x0, x0, x1, x1], [top - 1.2, top, top, top - 1.2], c="black", lw=ST["br_lw"])
    ax.text(6.6, top + 0.5, fmt_p(t.p, small="$P$ < .001"), ha="center", va="bottom",
            fontsize=ST["p"])
    ax.text(-0.75, YMAX, "$n$ (pairs)", ha="right", va="bottom", color=GREY_MID, fontsize=N_FS,
            clip_on=False,
            transform=ax.transData + ScaledTranslation(0, 5.5 / 72, ax.figure.dpi_scale_trans))
    ax.axvline(5.8, c=NEUTRAL, lw=ST["sep_lw"], zorder=1)
    ax.set_xticks(xs, CONCEPT_NAMES[study] + ["All\nconcepts"])
    for t in ax.get_xticklabels():
        t.set_fontsize(5.5)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(-0.6, 7.15)
    ax.set_ylim(0, YMAX)
    ax.set_yticks(range(0, YMAX + 1, 10))
    ax.set_ylabel("Concepts edited (% of IC trials)")
    ax.tick_params(axis="x", length=0)


def main():
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.7))
        fig.subplots_adjust(left=0.065, right=0.99, top=0.82, bottom=0.27, wspace=0.17)
        for c, (study, ax) in enumerate(zip(("emails", "birds"), axes)):
            concept_bars(ax, study)
            ax.set_title(STUDIES[study]["title"], fontsize=7.5, fontweight="bold", pad=20)
            panel_letter(fig, ax, "ab"[c], x=ax.get_position().x0 - 0.055, dy_pt=20)
        h = [Patch(facecolor=CONCEPT_COL[k], edgecolor="black", linewidth=0.4) for k in (0, 1)]
        fig.legend(h, ["Model's concept wrong", "Model's concept right"], loc="lower center", ncol=2,
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.2, handleheight=0.8, handletextpad=0.4,
                   columnspacing=1.5)
        save(fig, HERE / "fig_interventions")
    print("wrote", HERE / "fig_interventions.pdf")


if __name__ == "__main__":
    main()
