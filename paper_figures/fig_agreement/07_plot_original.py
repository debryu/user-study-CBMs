"""SM figure: agreement with the model's ORIGINAL prediction (before any edit) in all three arms:
fig_agreement_original.{pdf,png}.

Same panels and drawing code as Fig. 5a-d (04_plot.py), but read from the "original" definition
of results/agreement_summary.csv and agreement_pairs.csv (02_agreement_glmm.R). With this
definition the trials with a correct / incorrect prediction are fixed by the design and identical
across LO, NIC and IC, so the comparison between arms is the randomized one.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import ARM_COL, ARM_NAME, ARMS, RC, WIDTH_IN, panel_letter, save  # noqa: E402

spec = importlib.util.spec_from_file_location("plot04", HERE / "04_plot.py")
P04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P04)
P04.SUMM = pd.read_csv(HERE / "results" / "agreement_summary.csv").query("Definition == 'original'")
P04.PAIRS = pd.read_csv(HERE / "results" / "agreement_pairs.csv").query("Definition == 'original'")


def main():
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(WIDTH_IN, 4.6))
        mid = GridSpec(1, 2, figure=fig, left=0.085, right=0.985, top=0.5, bottom=0.17, wspace=0.25)
        cols = [(0.085, 0.51), (0.56, 0.985)]
        for c, study in enumerate(("emails", "birds")):
            x0, x1 = cols[c]
            fig.text((x0 + x1) / 2, 0.985, STUDIES[study]["title"], ha="center", va="top",
                     fontsize=7.5, fontweight="bold")
            top = GridSpec(1, 3, figure=fig, left=x0, right=x1, top=0.89, bottom=0.66,
                           width_ratios=[0.3, 1, 0.3])
            ax = fig.add_subplot(top[0, 1])
            P04.agreement_bars(ax, study, [("All trials", "overall")])
            ax.set_title("Overall agreement", loc="left")
            panel_letter(fig, ax, "ab"[c], x=x0 - 0.075)

            ax = fig.add_subplot(mid[0, c])
            P04.agreement_bars(ax, study, [
                ("Original label correct\n(appropriate agreement)", "appropriate"),
                ("Original label incorrect\n(inappropriate agreement)", "inappropriate")])
            ax.set_title("Appropriate and inappropriate agreement", loc="left")
            panel_letter(fig, ax, "cd"[c], x=x0 - 0.075)
        fig.legend([Patch(facecolor=ARM_COL[a], edgecolor="black", linewidth=0.4) for a in ARMS],
                   [ARM_NAME[a] for a in ARMS], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.2, handleheight=0.8, handletextpad=0.4, columnspacing=1.5)
        save(fig, HERE / "fig_agreement_original")
    print("wrote", HERE / "fig_agreement_original.pdf")


if __name__ == "__main__":
    main()
