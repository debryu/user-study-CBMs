"""Label-predictor weights of the two CBMs (SM): label_predictor_weights_{emails,cub}.{pdf,png}.

Weights over the six concepts (logistic regression, no intercept), from common.data.STUDIES (the
values the participants' interface used), labelled with the annotation names used in the SM
tables next to the figures. Direction is shown by the side of zero and by two greys, not by red
and green, which in the other figures mean "model's concept wrong / right".
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.data import STUDIES  # noqa: E402
from common.style import GREY_DARK, RC, ST, WIDTH_IN, save  # noqa: E402

# annotation names of Feature1..6 (UI slot order); emails: 1-3 push towards fraudulent
NAMES = {"emails": ["Fear+Authority", "Urgency", "Open attachment", "Curiosity", "Neutral", "Reply"],
         "birds": ["buff nape", "buff breast", "solid belly", "brown crown", "white throat",
                   "striped breast"]}
SIDES = {"emails": ("towards fraudulent", "towards legitimate"),
         "birds": ("towards Le Conte's sparrow", "towards Savannah sparrow")}
OUT = {"emails": "label_predictor_weights_emails", "birds": "label_predictor_weights_cub"}
NEG_COL, POS_COL = GREY_DARK, "#A9A9A9"


def plot(study):
    w = STUDIES[study]["beta"].astype(float)
    order = np.argsort(w)[::-1]
    names = [NAMES[study][i] for i in order]
    w = w[order]
    lim = np.abs(w).max() * 1.3
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(WIDTH_IN * 0.72, 1.9))
        fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.2)
        y = np.arange(len(w))[::-1]
        ax.barh(y, w, 0.7, color=[POS_COL if v > 0 else NEG_COL for v in w], edgecolor="black",
                linewidth=ST["edge_lw"], zorder=2)
        for yi, v in zip(y, w):
            ax.text(v + (0.03 if v > 0 else -0.03) * lim, yi, f"{v:+.2f}".replace("-", "−"),
                    ha="left" if v > 0 else "right", va="center", fontsize=ST["barval"],
                    color=GREY_DARK)
        ax.axvline(0, color="black", lw=ST["sep_lw"], zorder=3)
        ax.set_yticks(y, names)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax.set_xlabel("Weight in the label predictor")
        neg, pos = SIDES[study]
        ax.text(0.0, 1.02, "← " + neg, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=ST["desc"], color=GREY_DARK)
        ax.text(1.0, 1.02, pos + " →", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=ST["desc"], color=GREY_DARK)
        save(fig, HERE / OUT[study])
    print("wrote", HERE / f"{OUT[study]}.pdf")


if __name__ == "__main__":
    for s in ("emails", "birds"):
        plot(s)
