"""Draw the accuracy figure from the R results: fig_accuracy.{pdf,png}.

a,b  participants' classification accuracy in the four support conditions (mean of per-participant
     accuracy +- 1 SE). The black line on each bar is the model's accuracy on the same trials.
     Brackets: pairwise GLMM odds ratios between arms, Bonferroni x6, shown where P < .05.
     n: trials behind each bar.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import (ARM_COL, ARM_NAME, ARMS4, RC, ST, WIDTH_IN, brackets,  # noqa: E402
                          n_above, panel_letter, save)

SUMM = pd.read_csv(HERE / "results" / "accuracy_summary.csv")
PAIRS = pd.read_csv(HERE / "results" / "accuracy_pairs.csv")


def accuracy_bars(ax, study, width=0.7):
    S = SUMM[SUMM.Study == study].set_index("Condition")
    xpos = {a: i for i, a in enumerate(ARMS4)}
    for a in ARMS4:
        m, se, mod = S.loc[a, "Mean"], S.loc[a, "SE"], S.loc[a, "Model"]
        ax.bar(xpos[a], m, width, color=ARM_COL[a], edgecolor="black", linewidth=ST["edge_lw"], zorder=2)
        ax.errorbar(xpos[a], m, yerr=se, color="black", capsize=ST["cap"], lw=ST["err_lw"],
                    capthick=ST["err_lw"], zorder=3)
        xx = [xpos[a] - width / 2, xpos[a] + width / 2]
        ax.plot(xx, [mod, mod], c="white", lw=2.0, zorder=3.9, solid_capstyle="butt")  # halo
        ax.plot(xx, [mod, mod], c="black", lw=1.0, ls=(0, (3, 1.5)), zorder=4)
        ax.text(xpos[a], 4, f"{m:.0f}", ha="center", va="bottom", color="white",
                fontsize=9.5, fontweight="bold", zorder=4)
        n_above(ax, xpos[a], 4, S.loc[a, "Trials"], "white", 9.5 + 2.5)
    P = PAIRS[(PAIRS.Study == study) & (PAIRS.p_Bonferroni < .05)]
    top = max((S.Mean + S.SE).max(), S.Model.max())
    brackets(ax, xpos, list(zip(P.A, P.B, P.p_Bonferroni)), base=top + 5, step=8)
    ax.set_xticks(range(len(ARMS4)), ARMS4)
    ax.set_xlim(-0.6, len(ARMS4) - 0.4)
    ax.set_ylim(0, 122)   # same in both panels; room for up to three brackets
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Participants' accuracy (%)")
    ax.tick_params(axis="x", length=0)


def main():
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.5))
        fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.2, wspace=0.3)
        for c, (study, ax) in enumerate(zip(("emails", "birds"), axes)):
            accuracy_bars(ax, study)
            ax.set_title(STUDIES[study]["title"], fontsize=7.5, fontweight="bold", pad=4)
            panel_letter(fig, ax, "ab"[c], x=ax.get_position().x0 - 0.07, dy_pt=4)
        h = [Patch(facecolor=ARM_COL[a], edgecolor="black", linewidth=0.4) for a in ARMS4]
        h.append(Line2D([], [], c="black", lw=1.0, ls=(0, (3, 1.5))))
        fig.legend(h, [ARM_NAME[a] for a in ARMS4] + ["Model alone, same trials"], loc="lower center",
                   ncol=5, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, handleheight=0.8,
                   handletextpad=0.4, columnspacing=1.2)
        save(fig, HERE / "fig_accuracy")
    print("wrote", HERE / "fig_accuracy.pdf")


if __name__ == "__main__":
    main()
