"""Agreement figure with e,f drawn as item-matched IC - NIC differences:
fig_agreement_delta.{pdf,png}.

a-d are drawn exactly as in 04_plot.py (same functions, same results/). e,f read
results/ic_nic_delta.csv (05_delta_bootstrap.py): per trial type the difference with two 95%
bootstrap intervals, upper and lighter = items and participants resampled, lower and darker =
participants resampled with items fixed. Colour = direction (Okabe-Ito vermillion / blue), grey
when that interval's Bonferroni P >= .05.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import (ARM_COL, ARM_NAME, ARMS, GREY_DARK, GREY_MID, NEUTRAL, RC, ST,  # noqa: E402
                          WIDTH_IN, fmt_p, panel_letter, row_groups, save)

spec = importlib.util.spec_from_file_location("plot04", HERE / "04_plot.py")
P04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P04)
STIM_ROWS, STIM_Y, GROUPS = P04.STIM_ROWS, P04.STIM_Y, P04.GROUPS
DELTA = pd.read_csv(HERE / "results" / "ic_nic_delta.csv")

# Okabe-Ito vermillion / blue, light (wide interval) and dark (narrow); greys when not significant.
# Checked with Machado 2009 CVD simulation, OKLab dE x100: neg vs pos >= 13 in every CVD type.
DELTA_COL = {("neg", "ip"): "#F2B48A", ("neg", "p"): "#D55E00",
             ("pos", "ip"): "#9CCBEA", ("pos", "p"): "#0072B2",
             ("ns", "ip"): "#E0E0E0", ("ns", "p"): "#A6A6A6"}
XMIN, XMAX, PCOL = -100, 60, 63


def minus(s):
    return s.replace("-", "−")


def delta_panel(ax, study, h=0.3):
    D = DELTA[DELTA.Study == study].set_index("StimType")
    for (t, _), y in zip(STIM_ROWS, STIM_Y):
        if t not in D.index:
            continue
        r = D.loc[t]
        d = r.Delta
        for key, dy in (("ip", -h / 2 - 0.02), ("p", h / 2 + 0.02)):
            lo, hi, p = r[f"lo_{key}"], r[f"hi_{key}"], r[f"p_Bonferroni_{key}"]
            sign = "ns" if p >= .05 else ("neg" if d < 0 else "pos")
            ax.barh(y + dy, hi - lo, h, left=lo, color=DELTA_COL[sign, key], lw=0, zorder=2)
            ax.text(PCOL, y + dy, fmt_p(p), ha="left", va="center", fontsize=ST["p"],
                    color="black" if p < .05 else GREY_MID, clip_on=False)
        ax.plot([d, d], [y - h - 0.08, y + h + 0.08], c="black", lw=1.0, zorder=3,
                solid_capstyle="butt")
        lab = "0" if round(d) == 0 else minus(f"{d:+.0f}")
        right = max(r.hi_ip, r.hi_p) + 2
        if right > PCOL - 14:                       # would run into the P column: label left
            ax.text(min(r.lo_ip, r.lo_p) - 2, y, lab, ha="right", va="center",
                    fontsize=ST["barval"], fontweight="bold", zorder=4)
        else:
            ax.text(right, y, lab, ha="left", va="center", fontsize=ST["barval"],
                    fontweight="bold", zorder=4)
    ax.axhline((STIM_Y[2] + STIM_Y[3]) / 2, c=NEUTRAL, lw=ST["sep_lw"])
    ax.axvline(0, c=GREY_DARK, lw=0.5, zorder=1)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(STIM_Y[-1] + 0.55, -0.55)
    ticks = range(-100, 51, 25)
    ax.set_xticks(ticks, [minus(f"{v:+d}") if v else "0" for v in ticks])
    ax.set_yticks(STIM_Y, [lab for _, lab in STIM_ROWS])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Accuracy difference, IC − NIC (percentage points)")


def main():
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(WIDTH_IN, 8.2))
        mid = GridSpec(1, 2, figure=fig, left=0.085, right=0.985, top=0.73, bottom=0.575, wspace=0.25)
        low = GridSpec(1, 2, figure=fig, left=0.215, right=0.905, top=0.45, bottom=0.085, wspace=0.42)
        cols = [(0.085, 0.51), (0.56, 0.985)]
        for c, study in enumerate(("emails", "birds")):
            x0, x1 = cols[c]
            fig.text((x0 + x1) / 2, 0.985, STUDIES[study]["title"], ha="center", va="top",
                     fontsize=7.5, fontweight="bold")
            top = GridSpec(1, 3, figure=fig, left=x0, right=x1, top=0.93, bottom=0.80,
                           width_ratios=[0.3, 1, 0.3])
            ax = fig.add_subplot(top[0, 1])
            P04.agreement_bars(ax, study, [("All trials", "overall")])
            ax.set_title("Overall agreement", loc="left")
            panel_letter(fig, ax, "ab"[c], x=x0 - 0.075)

            ax = fig.add_subplot(mid[0, c])
            P04.agreement_bars(ax, study, [
                ("Model label correct\n(appropriate agreement)", "appropriate"),
                ("Model label incorrect\n(inappropriate agreement)", "inappropriate")])
            ax.set_title("Appropriate and inappropriate agreement", loc="left")
            panel_letter(fig, ax, "cd"[c], x=x0 - 0.075)

            ax = fig.add_subplot(low[0, c])
            delta_panel(ax, study)
            ax.set_title("Accuracy gap between IC and NIC, item-matched", loc="left")
            if c == 0:
                row_groups(ax, STIM_Y, GROUPS)
            else:
                ax.set_yticklabels([])
            panel_letter(fig, ax, "ef"[c], x=0.01 if c == 0 else ax.get_position().x0 - 0.04)
        fig.legend([Patch(facecolor=ARM_COL[a], edgecolor="black", linewidth=0.4) for a in ARMS],
                   [ARM_NAME[a] for a in ARMS], loc="center", ncol=3, bbox_to_anchor=(0.5, 0.52),
                   handlelength=1.2, handleheight=0.8, handletextpad=0.4, columnspacing=1.5)
        fig.text(0.5, 0.494, "e,f: accuracy of IC trials minus accuracy of NIC participants on the "
                 "same items (item-matched). 0 = no difference.", ha="center", va="center",
                 fontsize=ST["desc"], color=GREY_DARK)
        sq = lambda col: Patch(facecolor=col, lw=0)  # noqa: E731
        fig.legend([(sq(DELTA_COL["neg", "ip"]), sq(DELTA_COL["neg", "p"])),
                    (sq(DELTA_COL["pos", "ip"]), sq(DELTA_COL["pos", "p"])),
                    (sq(DELTA_COL["ns", "ip"]), sq(DELTA_COL["ns", "p"])),
                    Line2D([], [], c="black", lw=1.0)],
                   ["Lower accuracy in IC", "Higher accuracy in IC", "Not significant ($P$ ≥ .05)",
                    "Difference"],
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="center", ncol=4,
                   bbox_to_anchor=(0.5, 0.03), handlelength=2.0, handleheight=0.8,
                   handletextpad=0.4, columnspacing=1.5)
        fig.text(0.5, 0.006, "95% bootstrap intervals, Bonferroni ×6. Upper, lighter band: items "
                 "and participants resampled. Lower, darker band: participants resampled, items fixed.",
                 ha="center", va="bottom", fontsize=ST["desc"], color=GREY_DARK)
        save(fig, HERE / "fig_agreement_delta")
    print("wrote", HERE / "fig_agreement_delta.pdf")


if __name__ == "__main__":
    main()
