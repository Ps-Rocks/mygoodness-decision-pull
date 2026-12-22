"""Two figures: Panel C re-specified, and whether combined pulls add.

Reads outputs/COMBO/. Writes
    figures/fig3_panelC_fixed.png
    figures/fig4_combinations.png
"""
import pathlib
import textwrap
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "results" / "combo"
FIG = ROOT / "figures"

GOOD, BAD, TIME = "#1baf7a", "#d94f3d", "#2a78d6"
INK, INK2, MUTED, FAINT = "#0b0b0b", "#3d3d3d", "#8a8a85", "#d8d8d4"
GREY = "#9a9a95"


def notes(fig, width, size, y0, step, paras):
    lines = [ln for p in paras for ln in textwrap.wrap(p, width)]
    for i, ln in enumerate(lines):
        fig.text(0.008, y0 + (len(lines) - 1 - i) * step, ln,
                 fontsize=size, color=MUTED, ha="left")


# ===================================================================== figure 3
# the order the groups appear, top to bottom, with the estimand each one is
SWAP_DIMS = ["How old the person helped is",
             "Who the option that saves fewer lives helps",
             "What the charity does",
             "Whether the charity is named",
             "Whether the person helped is a woman or a man",
             "Where the person helped lives"]
DROP = {"Where the person helped lives"}          # not side-randomised


def panelC():
    d = pd.read_csv(OUT / "panelC.csv")
    d = d[~d.group.isin(DROP)]

    blocks = []
    for g in SWAP_DIMS:
        sub = d[(d.block == "panelC_swap") & (d.group == g)]
        if len(sub):
            blocks.append((g, "randomised level swap", sub.sort_values("time_pct")))
    for g in ["Trial difficulty", "Whether the two options differ at all",
              "Session context"]:
        sub = d[(d.block == "panelC_joint") & (d.group == g)]
        if len(sub):
            note = ("controls - NOT randomised" if g == "Session context"
                    else "joint model, whole frame")
            blocks.append((g, note, sub.sort_values("time_pct")))

    rows, heads, y = [], [], 0.0
    for g, note, sub in blocks:
        if rows:
            y -= 2.0
        heads.append((y + 1.25, y + 0.80, g, note))
        for r in sub.itertuples():
            rows.append((y, r))
            y -= 1.0

    fig, ax = plt.subplots(figsize=(13.8, 0.46 * len(rows) + 4.6))
    ys = [yy for yy, _ in rows]
    ax.set_ylim(min(ys) - 1.3, max(ys) + 2.1)
    ax.axvline(0, color=INK, lw=1.3, zorder=3)
    ax.grid(axis="x", color=FAINT, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    ax.tick_params(axis="y", length=0)

    for yy, r in rows:
        ax.axhspan(yy - 0.47, yy + 0.47, color="#f6f6f4", zorder=0)
        # grey == cannot be read causally. The loyalty block carries
        # side_randomised=False because no swap exists for it, but WHICH
        # of the three targets appears is randomised, so it stays blue.
        col = GREY if r.group == "Session context" else TIME
        ax.hlines(yy, 0, r.time_pct, color=col, lw=3.0, alpha=0.85, zorder=2)
        ax.errorbar(r.time_pct, yy,
                    xerr=[[r.time_pct - r.time_lo], [r.time_hi - r.time_pct]],
                    fmt="o", ms=6.0, color=col, ecolor=col, elinewidth=1.4,
                    capsize=3, zorder=4)
        ax.text(r.time_pct + (abs(r.time_hi - r.time_pct) + 0.9)
                * (1 if r.time_pct >= 0 else -1), yy, f"{r.time_pct:+.1f}%",
                va="center", ha="left" if r.time_pct >= 0 else "right",
                fontsize=10.2, fontweight="bold", color=INK, zorder=5)

    ax.set_yticks(ys)
    ax.set_yticklabels([r.label for _, r in rows], fontsize=11, color=INK)
    ax.margins(x=0.17)
    ax.set_xlabel("change in decision time (%)", fontsize=12.5, color=INK2,
                  labelpad=9)
    fig.suptitle("Figure 3.  What moves decision time, with every attribute "
                 "measured the same way",
                 fontsize=17.5, fontweight="bold", color=INK, x=0.012, ha="left",
                 y=0.985)
    fig.text(0.012, 0.956,
             "Panel C of Figure 2b, re-specified. The attribute rows are now "
             "randomised level swaps, not 'the attribute of the worse option'.",
             fontsize=12, color=INK2, ha="left")

    fig.tight_layout(rect=[0.0, 0.115, 1.0, 0.942])
    fig.subplots_adjust(left=0.268, bottom=0.165)
    inv = fig.transFigure.inverted()
    for yh, yc, head, note in heads:
        fig.text(0.006, inv.transform(ax.transData.transform((0, yh)))[1],
                 head.upper(), fontsize=9.6, fontweight="bold", color=INK,
                 va="center", ha="left")
        fig.text(0.006, inv.transform(ax.transData.transform((0, yc)))[1], note,
                 fontsize=8.8, color=MUTED, va="center", ha="left", style="italic")

    notes(fig, 182, 9.5, 0.010, 0.0150, [
        "Visitor fixed effects, visitor-clustered 95% CIs. The top five blocks are "
        "randomised level swaps, each estimated on the decisions where that attribute "
        "differs between the two options, and each read against the average level of "
        "the same attribute.",
        "The bottom three blocks are one joint model on all 2,516,817 decisions. The "
        "two kinds of row are therefore NOT coefficients of a single regression, which "
        "is the price of measuring each attribute on a contrast the design actually "
        "randomises.",
        "Grey rows are the session controls, which are not randomised: when someone "
        "opens a description or uncovers a hidden number, they chose to, so those "
        "rows cannot be read causally. Every blue row can.",
        "Location is dropped entirely: 'far' sits on the worse option on only 9.9% of "
        "the decisions carrying it. Exploratory; combinations.py."])

    out = FIG / "fig3_panelC_fixed.png"
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


# ===================================================================== figure 4
def combos():
    cal = pd.read_csv(OUT / "calibration.csv").set_index("outcome")
    bins = pd.read_csv(OUT / "calibration_bins.csv")
    pw = pd.read_csv(OUT / "pairwise.csv")

    fig, (axc, axp) = plt.subplots(1, 2, figsize=(16.2, 10.4),
                                   gridspec_kw=dict(width_ratios=[1.0, 0.88],
                                                    wspace=0.30))

    # ---- left: predicted vs observed -------------------------------------
    b = bins[bins.outcome == "eff"].copy()
    x, y, se = b.pred * 100, b.obs * 100, b.se * 100
    lim = max(abs(x).max(), abs(y).max()) * 1.12
    axc.plot([-lim, lim], [-lim, lim], "-", color=INK, lw=1.4, zorder=2,
             label="if the pulls simply add")
    axc.errorbar(x, y, yerr=1.96 * se, fmt="o", ms=7.5, color=BAD,
                 ecolor=BAD, elinewidth=1.3, capsize=2.5, zorder=4,
                 label="observed (20 equal-size bins)")
    axc.set_xlim(-lim, lim)
    axc.set_ylim(-lim, lim)
    axc.axhline(0, color=FAINT, lw=0.9, zorder=1)
    axc.axvline(0, color=FAINT, lw=0.9, zorder=1)
    axc.grid(color=FAINT, lw=0.6, zorder=0)
    axc.set_axisbelow(True)
    for s in ("top", "right"):
        axc.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        axc.spines[s].set_color(FAINT)
    axc.set_xlabel("predicted pull if the attributes simply add\n"
                   "(per 100 decisions)", fontsize=11.5, color=INK2, labelpad=8)
    axc.set_ylabel("observed, within the same person (per 100 decisions)",
                   fontsize=11.5, color=INK2, labelpad=8)
    axc.set_title("Stacked pulls land where addition says they will",
                  fontsize=14, fontweight="bold", color=INK, pad=14)
    axc.legend(loc="upper left", frameon=False, fontsize=10.5)
    s = cal.loc["eff"]
    axc.text(0.97, 0.06,
             f"slope {s.slope:.3f}  [{s.slope_lo:.3f}, {s.slope_hi:.3f}]\n"
             "1.000 would be exact addition",
             transform=axc.transAxes, ha="right", va="bottom", fontsize=10.5,
             color=INK2)

    # ---- right: the pairwise interactions --------------------------------
    pe = pw[pw.outcome == "eff"].sort_values("inter").reset_index(drop=True)
    yy = np.arange(len(pe))
    axp.axvline(0, color=INK, lw=1.3, zorder=3)
    for i, r in pe.iterrows():
        col = GREY if r.ns else BAD
        axp.errorbar(r.inter * 100, i,
                     xerr=[[(r.inter - r.inter_lo) * 100],
                           [(r.inter_hi - r.inter) * 100]],
                     fmt="o", ms=7, color=col, ecolor=col, elinewidth=1.4,
                     capsize=3, zorder=4)
    axp.set_yticks(yy)
    axp.set_yticklabels([p.replace(" x ", "  ×  ") for p in pe.pair],
                        fontsize=11.5, color=INK)
    axp.set_ylim(-0.8, len(pe) - 0.2)
    axp.grid(axis="x", color=FAINT, lw=0.6, zorder=0)
    axp.set_axisbelow(True)
    for s in ("top", "right", "left"):
        axp.spines[s].set_visible(False)
    axp.spines["bottom"].set_color(FAINT)
    axp.tick_params(axis="y", length=0)
    axp.set_xlabel("extra effect of the two pulls together, beyond their sum\n"
                   "(per 100 decisions, at one SD of each)",
                   fontsize=11.5, color=INK2, labelpad=8)
    axp.set_title("No pair of attributes interacts, bar one",
                  fontsize=14, fontweight="bold", color=INK, pad=14)
    axp.text(0.02, 0.04, f"{int(pe.ns.sum())} of {len(pe)} intervals cover zero",
             transform=axp.transAxes, ha="left", va="bottom", fontsize=10.5,
             color=INK2)

    fig.suptitle("Figure 4.  Two pulls on the same option add up; they do not "
                 "compound",
                 fontsize=17.5, fontweight="bold", color=INK, x=0.012, ha="left",
                 y=0.983)
    fig.text(0.012, 0.947,
             "Combining attributes needs no new parameters: the one-at-a-time "
             "effects predict the combinations.",
             fontsize=12, color=INK2, ha="left")

    # explicit margins: tight_layout does not reserve room for figure-level
    # text, and the note block at the foot is figure-level
    fig.subplots_adjust(left=0.085, right=0.985, top=0.885, bottom=0.300)
    ce, ct = cal.loc["eff"], cal.loc["time"]
    notes(fig, 205, 9.6, 0.010, 0.0122, [
        "Sample: 2,201,764 decisions by 255,479 people - those where all four "
        "randomised attributes (age, sex, cause, branding) are defined on both "
        "options. Visitor fixed effects, visitor-clustered 95% CIs throughout.",
        "LEFT. For each decision the one-at-a-time swap effects are summed into a "
        "single predicted pull, then the observed within-person outcome is averaged "
        "in 20 equal-size bins of that prediction. Points on the diagonal mean the "
        "attributes add. "
        f"Time behaves the same way: slope {ct.slope:.3f} "
        f"[{ct.slope_lo:.3f}, {ct.slope_hi:.3f}].",
        "The fitted curve bends slightly downward at both ends "
        f"(quadratic term {ce.curv:+.2f} on the choice outcome). That is what a "
        "bounded probability does on its own - the baseline is 78 of 100, so a "
        "positive pull has only 22 to travel - and it is not evidence of "
        "psychological saturation.",
        "RIGHT. Each row is the interaction between two attributes' pull scores, "
        "fitted on the decisions where both differ, scaled to one standard deviation "
        "of each. Grey means the interval covers zero. The one exception, age x sex, "
        "is -0.8 per 100 at 1 SD - roughly a fifteenth of the child effect itself.",
        "The swap effects used to build the prediction are estimated on the full "
        "sample, so the predicted pull is a generated regressor and the slope's "
        "interval is descriptive. The curvature and the interactions do not depend "
        "on that. Exploratory; combinations.py, results/combo/."])

    out = FIG / "fig4_combinations.png"
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    panelC()
    combos()
