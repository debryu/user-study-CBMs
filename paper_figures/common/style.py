"""Shared figure style: Nature Portfolio artwork rules (183 mm double column, sans-serif 5-7 pt,
8 pt bold lowercase panel letters, lines >= 0.25 pt, editable vector text), the arm palette, and
the P value format (P = .047 with three decimals and no leading zero; P < .001 below that,
never 0.001: save() refuses a figure with a leading-zero P)."""
import re
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WIDTH_IN = 183 / 25.4
ARMS = ("LO", "NIC", "IC")             # arms that saw the model
ARMS4 = ("NS", "LO", "NIC", "IC")
# warm-cool: grey (no support), orange (label only), and one blue family for the two concept arms
# (light = non-interactive, dark = interactive). Min OKLab distance x100 between any two arms:
# 17.7 normal vision, >= 15.3 under protan / deutan / tritan simulation (Machado 2009).
ARM_COL = {"NS": "#6E6E6E", "LO": "#D06A00", "NIC": "#1B8CC8", "IC": "#0B3C8C"}
ARM_NAME = {"NS": "No support (NS)", "LO": "Label only (LO)",
            "NIC": "Non-interactive concepts (NIC)", "IC": "Interactive concepts (IC)"}
# concept judged by the model: wrong (dark red, white text) vs right (light green, dark text).
# The green is much lighter than the red, so the pair also differs in lightness: min OKLab
# distance x100 = 20.4 (deutan), >= 31 under normal / protan / tritan vision; dark text 6.5:1.
CONCEPT_COL = {0: "#B64342", 1: "#7BC47F"}
CONCEPT_TXT = {0: "white", 1: "#1E1E1E"}
CONCEPT_NAMES = {
    "emails": ["Problem\nalert", "Time\npressure", "Attachment\ninteraction",
               "Update\nnotification", "Operational\ntone", "Reply\nrequest"],
    "birds": ["Warm\neyebrow", "Warm\nchest", "Plain\nsides", "Crested\nhead",
              "White\nthroat", "Striped\nchest"],
}
GREY_DARK, GREY_MID, NEUTRAL = "#4D4D4D", "#767676", "#CFCECE"

RC = {"font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif"],
      "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
      "ytick.labelsize": 6, "legend.fontsize": 6.5, "legend.frameon": False,
      "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.5,
      "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
      "ytick.major.size": 2.5, "lines.linewidth": 0.75, "axes.titlepad": 4, "axes.labelpad": 2,
      "mathtext.fontset": "custom", "mathtext.it": "sans:italic", "mathtext.rm": "sans",
      "pdf.fonttype": 42, "svg.fonttype": "none"}
# sizes in points
ST = dict(barval=5.5, p=5.5, desc=6, edge_lw=0.4, err_lw=0.5, cap=1.5, br_lw=0.5, sep_lw=0.5,
          desc_lw=0.8, bar_step=13.0, bar_tick=2.5)


N_SIZE = 4.5   # trial counts ("n = ...") printed with the bars


def n_above(ax, x, y, n, color, gap_pt, **kw):
    """'n = ...' centred at x, gap_pt points above the data point (x, y), e.g. above a bar value."""
    ax.annotate(f"n = {n:,.0f}", (x, y), xytext=(0, gap_pt), textcoords="offset points",
                ha="center", va="bottom", color=color, fontsize=N_SIZE, zorder=4, **kw)


def fmt_p(p, small="$P$ < .001"):
    """Italic P, three decimals without the leading zero; "P < .001" below that."""
    if p < 0.001:
        return small
    if p >= 0.9995:
        return "$P$ = 1"
    q = Decimal(repr(float(p))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"$P$ = {q}".replace("0.", ".", 1)


def brackets(ax, xpos, sig, base, step=None, tick=None):
    """Stacked significance brackets above vertical bars, shortest first.
    xpos: {key: x}; sig: [(key_a, key_b, P)]."""
    step = ST["bar_step"] if step is None else step
    tick = ST["bar_tick"] if tick is None else tick
    sig = sorted(sig, key=lambda t: abs(xpos[t[1]] - xpos[t[0]]))
    for k, (a, b, p) in enumerate(sig):
        x0, x1 = sorted((xpos[a], xpos[b]))
        y = base + k * step
        ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], c="black", lw=ST["br_lw"])
        ax.text((x0 + x1) / 2, y + 0.3, fmt_p(p), ha="center", va="bottom", fontsize=ST["p"])


def panel_letter(fig, ax, letter, x, dy_pt=4):
    """8 pt bold letter at the top-left of a panel; x in figure coordinates."""
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory
    tr = blended_transform_factory(fig.transFigure, ax.transAxes) + \
        ScaledTranslation(0, dy_pt / 72, fig.dpi_scale_trans)
    fig.text(x, 1, letter, transform=tr, fontsize=8, fontweight="bold", va="bottom", ha="left")


def row_groups(ax, ys, labels, half=0.45, dx=(0.2, 0.12)):
    """Bold group labels with a thin bracket, left of the y tick labels; consecutive rows with the
    same label share one. Offsets in inches from the widest tick label, so layout-independent."""
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory
    fig = ax.figure
    r = fig.canvas.get_renderer()
    w = max(t.get_window_extent(r).width for t in ax.get_yticklabels()) / fig.dpi
    base = blended_transform_factory(ax.transAxes, ax.transData)
    at = lambda d: base + ScaledTranslation(-d, 0, fig.dpi_scale_trans)  # noqa: E731
    i = 0
    while i < len(ys):
        j = i
        while j + 1 < len(ys) and labels[j + 1] == labels[i]:
            j += 1
        ax.text(0, (ys[i] + ys[j]) / 2, labels[i], transform=at(w + dx[0]), ha="right",
                va="center", fontsize=ST["desc"], fontweight="bold", color=GREY_DARK,
                clip_on=False, multialignment="right")
        ax.plot([0, 0], [ys[i] - half, ys[j] + half], transform=at(w + dx[1]), c=NEUTRAL,
                lw=ST["desc_lw"], clip_on=False, solid_capstyle="butt")
        i = j + 1


LEADING_ZERO_P = re.compile(r"\$?P\$?\s*[<=>≤≥]\s*0\.\d")


def check_p_labels(fig):
    """Stop if any text in the figure prints a P value with a leading zero (P = 0.03, P < 0.001)."""
    bad = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if LEADING_ZERO_P.search(t.get_text())]
    if bad:
        raise ValueError(f"P values with a leading zero, use fmt_p (P = .047, P < .001): {bad}")


def save(fig, path):
    """PDF (vector) and PNG (600 dpi) next to each other, after check_p_labels."""
    check_p_labels(fig)
    for ext, dpi in (("pdf", 300), ("png", 600)):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=dpi)
    plt.close(fig)
