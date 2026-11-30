"""Draw the synergy figure (SM) from the R results: fig_synergy.{pdf,png}.

a,b  IC condition: accuracy of the model with the original concepts, of the model with the concepts
     after the participants' edits, and of the participants, on the same trials (mean of
     per-participant accuracy +- 1 SE). Brackets: paired t tests, Bonferroni x3, shown where P < .05.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import ARM_COL, RC, ST, WIDTH_IN, brackets, n_above, panel_letter, save  # noqa: E402

SUMM = pd.read_csv(HERE / "results" / "synergy_summary.csv")
TESTS = pd.read_csv(HERE / "results" / "synergy_tests.csv")
BARS = [("Original", "Model,\noriginal concepts", "#B9B9B9", "#1E1E1E"),
        ("Edited", "Model,\nconcepts after edits", "#5A5A5A", "white"),
        ("Participants", "IC participants", ARM_COL["IC"], "white")]


def panel(ax, study, width=0.68):
    S = SUMM[SUMM.Study == study].set_index("Bar")
    xpos = {k: i for i, (k, *_) in enumerate(BARS)}
    for k, _, col, txt in BARS:
        m, se = S.loc[k, "Mean"], S.loc[k, "SE"]
        ax.bar(xpos[k], m, width, color=col, edgecolor="black", linewidth=ST["edge_lw"], zorder=2)
        ax.errorbar(xpos[k], m, yerr=se, color="black", capsize=ST["cap"], lw=ST["err_lw"],
                    capthick=ST["err_lw"], zorder=3)
        ax.text(xpos[k], 4, f"{m:.0f}", ha="center", va="bottom", color=txt, fontsize=9.5,
                fontweight="bold", zorder=4)
        n_above(ax, xpos[k], 4, S.loc[k, "Trials"], txt, 9.5 + 2.5)
    T = TESTS[(TESTS.Study == study) & (TESTS.p_Bonferroni < .05)]
    brackets(ax, xpos, list(zip(T.A, T.B, T.p_Bonferroni)), base=max(S.Mean + S.SE) + 5, step=9)
    ax.set_xticks(range(len(BARS)), [lab for _, lab, *_ in BARS])
    ax.set_xlim(-0.6, len(BARS) - 0.4)
    ax.set_ylim(0, 122)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Accuracy on the same trials (%)")
    ax.tick_params(axis="x", length=0)


def main():
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.5))
        fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.17, wspace=0.3)
        for c, (study, ax) in enumerate(zip(("emails", "birds"), axes)):
            panel(ax, study)
            ax.set_title(STUDIES[study]["title"], fontsize=7.5, fontweight="bold", pad=4)
            panel_letter(fig, ax, "ab"[c], x=ax.get_position().x0 - 0.07, dy_pt=4)
        save(fig, HERE / "fig_synergy")
    print("wrote", HERE / "fig_synergy.pdf")


if __name__ == "__main__":
    main()
