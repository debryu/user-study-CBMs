"""Draw the agreement figure from the R results (results/*.csv): fig_agreement.{pdf,png}.

a,b  overall agreement with the model's label, by arm; in IC the label after any edits (final)
c,d  appropriate (label right) and inappropriate (label wrong) agreement, same definition
e,f  participants' accuracy in IC vs NIC on the same items, by trial type (plotStimTypes style)
Error bars: +-1 SE. P values: Bonferroni-corrected, shown where < .05. n = trials behind each value.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import (ARM_COL, ARM_NAME, ARMS, GREY_MID, NEUTRAL, RC, ST, WIDTH_IN,  # noqa: E402
                          brackets, fmt_p, n_above, panel_letter, row_groups, save)

RES = HERE / "results"
DEF = "final"      # a-d: in IC, agreement with the label after any edits (see 02_agreement_glmm.R)
SUMM = pd.read_csv(RES / "agreement_summary.csv").query("Definition == @DEF")
PAIRS = pd.read_csv(RES / "agreement_pairs.csv").query("Definition == @DEF")
STIM = pd.read_csv(RES / "stimtypes_results.csv")

# e,f rows, top to bottom (labels as in plotStimTypes)
STIM_ROWS = [("Correct_Intervention_Changed", "Edited: correct label\nbecame wrong"),
             ("Incorrect_Intervention_Unchanged", "Edited: incorrect label\nremained wrong"),
             ("Incorrect_NoIntervention", "Not edited:\nincorrect label"),
             ("Incorrect_Intervention_Changed", "Edited: incorrect label\nbecame correct"),
             ("Correct_Intervention_Unchanged", "Edited: correct label\nremained correct"),
             ("Correct_NoIntervention", "Not edited:\ncorrect label")]
STIM_Y = [0, 1, 2, 3.75, 4.75, 5.75]
BIG_VAL = 9    # bar values in a-d (wide bars, room to read them); e,f keep ST["barval"]
N_EF = 5       # trial counts in e,f (a-d use style.N_SIZE)
GROUPS = ["Final model\nlabel is wrong"] * 3 + ["Final model\nlabel is right"] * 3


def agreement_bars(ax, study, groups, width=0.26):
    """groups: [(x tick label, measure)]; bars LO, NIC, IC within each group."""
    for g, (_, m) in enumerate(groups):
        S = SUMM[(SUMM.Study == study) & (SUMM.Measure == m)].set_index("Condition")
        xpos = {a: g + (j - 1) * width for j, a in enumerate(ARMS)}
        for a in ARMS:
            mean, se = S.loc[a, "Mean"], S.loc[a, "SE"]
            ax.bar(xpos[a], mean, width * 0.92, color=ARM_COL[a], edgecolor="black",
                   linewidth=ST["edge_lw"], zorder=2)
            ax.errorbar(xpos[a], mean, yerr=se, color="black", capsize=ST["cap"], lw=ST["err_lw"],
                        capthick=ST["err_lw"], zorder=3)
            ax.text(xpos[a], 4, f"{mean:.0f}", ha="center", va="bottom", color="white",
                    fontsize=BIG_VAL, fontweight="bold", zorder=4)
            n_above(ax, xpos[a], 4, S.loc[a, "Trials"], "white", BIG_VAL + 2.5)
        P = PAIRS[(PAIRS.Study == study) & (PAIRS.Measure == m) & (PAIRS.p_Bonferroni < .05)]
        top = max(S.Mean + S.SE)
        brackets(ax, xpos, list(zip(P.A, P.B, P.p_Bonferroni)), base=top + 6)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("Agreement with the model (%)")
    ax.tick_params(axis="x", length=0)


def stimtype_bars(ax, study, h=0.36):
    D = STIM[STIM.Study == study]
    for (t, _), y in zip(STIM_ROWS, STIM_Y):
        r = D[D.StimType == t].set_index("Condition")
        if r.empty:
            continue
        for arm, dy in (("IC", -h / 2 - 0.02), ("NIC", h / 2 + 0.02)):
            acc, se = r.loc[arm, "Accuracy"], r.loc[arm, "SE"]
            col = ARM_COL[arm]
            ax.barh(y + dy, 100, h, color=to_rgba(col, 0.17), lw=0, zorder=1)
            ax.barh(y + dy, acc, h, color=col, edgecolor="black", linewidth=ST["edge_lw"], zorder=2)
            if pd.notna(se):
                ax.errorbar(acc, y + dy - 0.05, xerr=se, color="black", capsize=ST["cap"],
                            lw=ST["err_lw"], capthick=ST["err_lw"], zorder=3)
            ax.text(1.7, y + dy + 0.06, f"{acc:.0f}", ha="left", va="center", color="white",
                    fontsize=ST["barval"], fontweight="bold", zorder=4)
            ax.text(101.5, y + dy, f"n = {r.loc[arm, 'Trials']:,.0f}", ha="left", va="center",
                    color=GREY_MID, fontsize=N_EF, clip_on=False)
        p, bad = r.p_Bonferroni.iloc[0], bool(r.BadFit.iloc[0])
        if not bad and p < .05:
            y0, y1 = y - h / 2 - 0.02, y + h / 2 + 0.02
            ax.plot([116, 117.5, 117.5, 116], [y0, y0, y1, y1], c="black", lw=ST["br_lw"],
                    clip_on=False, solid_capstyle="butt")
            ax.text(119, y, fmt_p(p), ha="left", va="center", fontsize=ST["p"],
                    fontstyle="italic", clip_on=False)
    ax.axhline((STIM_Y[2] + STIM_Y[3]) / 2, c=NEUTRAL, lw=ST["sep_lw"])
    ax.axvline(50, c=GREY_MID, lw=0.4, ls=(0, (1, 1.5)), zorder=1.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(STIM_Y[-1] + 0.55, -0.55)
    ax.set_xticks(range(0, 101, 25))
    ax.set_yticks(STIM_Y, [lab for _, lab in STIM_ROWS])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Participants' accuracy (%)")


def main():
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(WIDTH_IN, 8.2))
        mid = GridSpec(1, 2, figure=fig, left=0.085, right=0.985, top=0.73, bottom=0.575, wspace=0.25)
        low = GridSpec(1, 2, figure=fig, left=0.215, right=0.855, top=0.45, bottom=0.05, wspace=0.5)
        cols = [(0.085, 0.51), (0.56, 0.985)]
        for c, study in enumerate(("emails", "birds")):
            x0, x1 = cols[c]
            fig.text((x0 + x1) / 2, 0.985, STUDIES[study]["title"], ha="center", va="top",
                     fontsize=7.5, fontweight="bold")
            top = GridSpec(1, 3, figure=fig, left=x0, right=x1, top=0.93, bottom=0.80,
                           width_ratios=[0.3, 1, 0.3])
            ax = fig.add_subplot(top[0, 1])
            agreement_bars(ax, study, [("All trials", "overall")])
            ax.set_title("Overall agreement", loc="left")
            panel_letter(fig, ax, "ab"[c], x=x0 - 0.075)

            ax = fig.add_subplot(mid[0, c])
            agreement_bars(ax, study, [("Model label correct\n(appropriate agreement)", "appropriate"),
                                       ("Model label incorrect\n(inappropriate agreement)", "inappropriate")])
            ax.set_title("Appropriate and inappropriate agreement", loc="left")
            panel_letter(fig, ax, "cd"[c], x=x0 - 0.075)

            ax = fig.add_subplot(low[0, c])
            stimtype_bars(ax, study)
            ax.set_title("Participants' accuracy on the same items, IC vs NIC", loc="left")
            if c == 0:
                row_groups(ax, STIM_Y, GROUPS)
            else:
                ax.set_yticklabels([])
            panel_letter(fig, ax, "ef"[c], x=0.01 if c == 0 else ax.get_position().x0 - 0.04)
        fig.legend([Patch(facecolor=ARM_COL[a], edgecolor="black", linewidth=0.4) for a in ARMS],
                   [ARM_NAME[a] for a in ARMS], loc="center", ncol=3, bbox_to_anchor=(0.5, 0.52),
                   handlelength=1.2, handleheight=0.8, handletextpad=0.4, columnspacing=1.5)
        save(fig, HERE / "fig_agreement")
    print("wrote", HERE / "fig_agreement.pdf")


if __name__ == "__main__":
    main()
