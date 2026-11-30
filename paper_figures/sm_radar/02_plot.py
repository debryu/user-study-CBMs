"""Skill radar (SM) from results/radar.csv: fig_radar.{pdf,png}.

Columns: studies. Top: the CBM alone, with the IC participants' edits, and with a perfect user.
Bottom: the participants' edits against a perfect-precision and a perfect-recall user (see
01_compute.py), perfect user as reference. All on the IC trials. Radius from RMIN[study] to 100%.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import (ARM_COL, ARM_NAME, CONCEPT_NAMES, GREY_DARK, GREY_MID, NEUTRAL, RC,  # noqa: E402
                          WIDTH_IN, panel_letter, save)

R = pd.read_csv(HERE / "results" / "radar.csv")
C = [f"c{i}" for i in range(1, 7)]
# group -> (legend label, colour, linestyle)
STYLE = {"NS": (ARM_NAME["NS"], ARM_COL["NS"], "-"), "LO": (ARM_NAME["LO"], ARM_COL["LO"], "-"),
         "NIC": (ARM_NAME["NIC"], ARM_COL["NIC"], "-"), "IC": (ARM_NAME["IC"], ARM_COL["IC"], "-"),
         "model": ("Model alone", "#9A9A9A", "-"),
         "model_edits": ("Model with IC participants' edits", "#3C3C3C", "-"),
         "model_perfect": ("Model with a perfect user", "black", (0, (2, 1.5))),
         "model_precision": ("Perfect-user precision: only the participants' edits that corrected a concept", "#A77BCA", "-"),
         "model_recall": ("Perfect-user recall: the participants' edits plus every missed correction", "#5B2A86", "-")}
SHORT = {"NS": "NS", "LO": "LO", "NIC": "NIC", "IC": "IC", "model": "Model alone",
         "model_edits": "With edits", "model_perfect": "Perfect user",
         "model_precision": "Perfect-user precision", "model_recall": "Perfect-user recall"}
ROWS = [(["model", "model_edits"], "Model alone and with the IC participants' edits"),
        (["model_edits", "model_precision", "model_recall", "model_perfect"],
         "Participants' edits against perfect-user precision and recall")]
RMIN = {"emails": 50, "birds": 0}    # Study 1 concepts are all >= 79%: radius from 50%
ANG = np.r_[0.0, 2 * np.pi * np.arange(1, 7) / 7]         # task at the top, concepts clockwise


def base(ax, study):
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    lo = RMIN[study]
    ticks = [60, 70, 80, 90, 100] if lo else [25, 50, 75, 100]
    ax.set_ylim(lo, 100)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:.0f}" for t in ticks[:-1]] + ["100%"], fontsize=5, color=GREY_MID)
    ax.set_rlabel_position(180 / 7)
    labels = ["Task"] + CONCEPT_NAMES[study]
    ax.set_xticks(ANG, labels, fontsize=5.5)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.tick_params(axis="x", pad=7)
    ax.spines["polar"].set_color(NEUTRAL)
    ax.spines["polar"].set_linewidth(0.5)
    ax.grid(color=NEUTRAL, linewidth=0.4)


def draw(ax, g, r):
    _, col, ls = STYLE[g]
    v = np.r_[r.task, r[C].to_numpy(float)]
    if np.isnan(v[1:]).all():                      # answer only: one point on the task axis
        ax.plot([ANG[0]], [v[0]], "o", ms=4, color=col, mec="white", mew=0.6, zorder=6)
        return
    a, vv = np.r_[ANG, ANG[0]], np.r_[v, v[0]]
    ax.plot(a, vv, ls=ls, color=col, lw=1.0, zorder=4)
    ax.plot(ANG, v, "o", ms=2.6, color=col, mec="white", mew=0.4, zorder=5)
    if g in ("model", "model_edits"):
        ax.fill(a, vv, color=col, alpha=0.08, zorder=3, lw=0)


def task_box(ax, S, groups):
    """Task accuracy of every group, as text: the task points sit close together on the axis."""
    y = 0.0
    ax.text(1.02, 0.12, "Task accuracy (%)", transform=ax.transAxes, fontsize=5.5,
            fontweight="bold", color=GREY_DARK, ha="left", va="bottom")
    for g in groups:
        y -= 0.075
        ax.plot([1.04], [0.12 + y + 0.025], "o", ms=3, color=STYLE[g][1], transform=ax.transAxes,
                clip_on=False)
        ax.text(1.07, 0.12 + y, f"{SHORT[g]}  {S.loc[g, 'task']:.1f}", transform=ax.transAxes,
                fontsize=5.5, color=GREY_DARK, ha="left", va="bottom")


def main():
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(WIDTH_IN, 6.4))
        gs = fig.add_gridspec(2, 2, left=0.08, right=0.83, top=0.87, bottom=0.155, wspace=0.62,
                              hspace=0.5)
        rows = ROWS
        for j, study in enumerate(("emails", "birds")):
            S = R[R.Study == study].set_index("Group")
            for i, (groups, head) in enumerate(rows):
                ax = fig.add_subplot(gs[i, j], projection="polar")
                base(ax, study)
                for g in groups:
                    draw(ax, g, S.loc[g])
                task_box(ax, S, groups)
                x0 = ax.get_position().x0 - 0.075
                panel_letter(fig, ax, "abcd"[2 * i + j], x=x0, dy_pt=26)
                tr = blended_transform_factory(fig.transFigure, ax.transAxes) + \
                    ScaledTranslation(0, 26 / 72, fig.dpi_scale_trans)
                fig.text(x0 + 0.03, 1, head, transform=tr, va="bottom", ha="left")
                if i == 0:
                    p = ax.get_position()
                    fig.text(p.x0 + p.width * 0.75, 0.985, STUDIES[study]["title"], ha="center",
                             va="top", fontsize=7.5, fontweight="bold")
        mk = lambda g: Line2D([], [], color=STYLE[g][1], ls=STYLE[g][2], lw=1.0, marker="o", ms=3,  # noqa: E731
                              mec="white", mew=0.4, label=STYLE[g][0])
        order = ["model", "model_edits", "model_perfect", "model_precision", "model_recall"]
        fig.legend(handles=[mk(g) for g in order[:3]], loc="lower center", ncol=3,
                   bbox_to_anchor=(0.5, 0.035), handlelength=2.2, columnspacing=1.4, handletextpad=0.5)
        fig.legend(handles=[mk(g) for g in order[3:]], loc="lower center", ncol=2,
                   bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.4, handletextpad=0.5)
        save(fig, HERE / "fig_radar")
    print("wrote", HERE / "fig_radar.pdf")


if __name__ == "__main__":
    main()
