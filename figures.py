"""The two figures. Reads results/results.csv; no refit.

    python figures.py

    figures/fig_pull_ranked.png    every level, both outcomes, grouped by attribute
    figures/fig_pull_scatter.png   the same points plotted against each other

Both panels are linear rescalings of the fitted coefficients, so nothing is
reinterpreted and the intervals rescale with the point estimates:

  people per 100   a percentage point IS a person per hundred. A relabel only.
  seconds          a log10-time coefficient is multiplicative, so it becomes
                   seconds only once anchored to a decision length. Anchored to
                   the median, 14s, and the anchor is named on the axis.

Location is left out of both figures: 'far' lands on the worse option on 9.9%
of the decisions carrying it, so that swap is not randomised and the
coefficient is not a causal quantity. It stays in results.csv under
block = location_sensitivity.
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
RES = ROOT / "results" / "results.csv"
FIG = ROOT / "figures"

GOOD, BAD, TIME = "#1baf7a", "#d94f3d", "#2a78d6"
INK, INK2, MUTED, FAINT = "#0b0b0b", "#3d3d3d", "#8a8a85", "#d8d8d4"

# ---------------------------------------------------------------- the two ramps
# Each panel of the ranked figure carries its own diverging ramp, so a row's colour
# reads as the SIZE of its effect and not only the sign. Two hues per ramp with a
# neutral grey midpoint and the same number of steps per arm; lightness runs
# monotonically from each pole to the middle, which is what makes the ramp legible
# in greyscale and under colour-vision deficiency, where the two hues converge.
#
# The ramps are deliberately paired so that the pull side of BOTH panels is warm:
# a level that costs lives is red on the left and orange on the right, and one that
# saves them is green on the left and teal on the right. The headline claim of the
# figure - slower AND worse travel together - is then visible as warm-on-both-sides
# across a row, before any number is read.
#
# Colour here is redundant with bar length, which is normally a waste of the channel.
# It earns its place by carrying that cross-panel correspondence, and every bar also
# carries its printed value, so nothing depends on hue alone.
NEUTRAL = "#eeeeec"
RAMP_CHOICE = (["#8c1a0d", "#b02d1a", "#d94f3d", "#e8897c", "#f4ccc6", NEUTRAL],
               [NEUTRAL, "#c6ead9", "#86d4b6", "#3fb98e", "#15996a", "#0a7049"])
RAMP_TIME = (["#076352", "#0e9a7f", "#34b89b", "#84d2c0", "#cfe9e2", NEUTRAL],
             [NEUTRAL, "#fbdcc4", "#f8b483", "#f28a44", "#dd6a19", "#a8480a"])
CMAP_CHOICE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "choice", RAMP_CHOICE[0] + RAMP_CHOICE[1][1:])
CMAP_TIME = matplotlib.colors.LinearSegmentedColormap.from_list(
    "time", RAMP_TIME[0] + RAMP_TIME[1][1:])

# how dark a row sitting at (almost) zero still gets. Without a floor the smallest
# effects land on the neutral midpoint and the bar disappears into the row stripe.
FLOOR, GAMMA = 0.20, 0.62


def shade(v, vmax):
    """Position of a value on its panel's ramp: 0 at the negative pole, 1 at the positive.

    Symmetric about zero, so +x and -x sit equally far out, with a visibility floor
    and a mild compression (GAMMA < 1) so the middle of the range is still separable
    rather than all of it bunching near the neutral midpoint.
    """
    if vmax <= 0:
        return 0.5
    t = FLOOR + (1.0 - FLOOR) * (min(abs(v) / vmax, 1.0) ** GAMMA)
    return 0.5 + 0.5 * np.sign(v) * t

DIMCOL = {"age": "#1baf7a", "loyalty": "#d94f3d", "cause": "#c99700",
          "brand": "#9b59b6", "gender": "#2a78d6", "stakes": "#5b6ee1"}
# heading -> (short heading, the sentence that makes the rows underneath readable)
BLOCKS = [
    ("age", "WHO IS HELPED \u2014 age", ""),
    ("loyalty", "WHO IS HELPED \u2014 someone they know", "own family"),
    ("cause", "WHAT THE CHARITY DOES", ""),
    ("brand", "IS THE CHARITY NAMED?", ""),
    ("gender", "WHO IS HELPED \u2014 sex", ""),
    ("stakes", "LIVES ON THE TABLE", "per 10x"),
]
SEPARATE = {"stakes"}       # not a level swap; ruled off at the foot of the figure

# the stored labels are written to stand alone in the scatter; the ranked figure sits
# them under a heading and in a fixed-width gutter, so a few are shortened here
SHORT = {"a charity they would recognise": "a charity they recognise",
         "the better option saves 10x more lives": "the BETTER option, 10x more lives",
         "the worse option saves 10x more lives": "the WORSE option, 10x more lives"}


def fmt_ppl(v):
    # always one decimal, so the figure and the tables in the write-up carry the
    # same number; dropping it above 9.5 to save width made the two disagree
    s = f"{v:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s


def fmt_sec(v):
    s = f"{v:+.2f}s"
    return "0.00s" if s in ("+0.00s", "-0.00s") else s


def place_labels(ax, pts, fontsize=9.0):
    """Non-overlapping annotation by least-overlap candidate search.

    pts is a list of (x, y, text, colour). Work in axes-fraction space so x and y are
    comparable, approximate each label as a rectangle, and score every candidate offset
    by how much it overlaps the labels already placed plus how far it spills outside the
    axes. Lowest score wins; a score of 0 means the label fits cleanly.

    Scoring rather than first-fit matters: several levels sit within a hundredth of a
    second of each other, so for the last few labels no candidate is clean. A first-fit
    loop falls back to its default offset there and stacks them on top of one another.

    Must be called AFTER tight_layout, or get_window_extent returns the pre-layout box.
    """
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    xr, yr = x1 - x0, y1 - y0
    bb = ax.get_window_extent()
    w_in, h_in = bb.width / ax.figure.dpi, bb.height / ax.figure.dpi
    CAND = [(dx, dy) for dy in (-3, 7, -14, 16, -24, 26, -34, 36, -46, 48)
            for dx in (10, -10)]

    def overlap(a, b):
        return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))

    boxes = []
    for x, y, txt, col in sorted(pts, key=lambda p: -abs(p[1])):
        fx, fy = (x - x0) / xr, (y - y0) / yr
        wf = len(txt) * fontsize * 0.55 / 72 / w_in
        hf = fontsize * 2.0 / 72 / h_in
        best, best_box, best_score = CAND[0], None, None
        for dx, dy in CAND:
            cx, cy = fx + dx / 72 / w_in, fy + dy / 72 / h_in
            left = cx if dx > 0 else cx - wf
            box = (left, cy - hf * 0.5, left + wf, cy + hf * 0.5)
            score = sum(overlap(box, b) for b in boxes)
            score += 4.0 * (max(0.0, -box[0]) + max(0.0, box[2] - 1.0)) * hf
            score += 4.0 * (max(0.0, -box[1]) + max(0.0, box[3] - 1.0)) * wf
            if best_score is None or score < best_score - 1e-12:
                best, best_box, best_score = (dx, dy), box, score
            if best_score <= 0.0:
                break
        boxes.append(best_box)
        arrow = (dict(arrowstyle="-", color=MUTED, lw=0.7, alpha=0.6,
                      shrinkA=1.0, shrinkB=5.0) if abs(best[1]) > 18 else None)
        ax.annotate(txt, xy=(x, y), xytext=best, textcoords="offset points",
                    fontsize=fontsize, ha="left" if best[0] > 0 else "right",
                    va="center", color=col, zorder=6, arrowprops=arrow)


def notes(fig, width, size, y0, step, paras):
    """Footnotes wrapped to a character width and stacked UP from the canvas foot.

    Anchoring at the bottom rather than the top keeps the block tight against the edge
    whatever it wraps to, so adding a sentence never opens a gap under the legend.
    """
    lines = [ln for para in paras for ln in textwrap.wrap(para, width)]
    for i, ln in enumerate(lines):
        fig.text(0.008, y0 + (len(lines) - 1 - i) * step, ln,
                 fontsize=size, color=MUTED, ha="left")


def load():
    d = pd.read_csv(RES)
    base, med = float(d.base_rate.iloc[0]), float(d.median_rt_s.iloc[0])
    n_tr, n_vis = int(d.n_trials_frame.iloc[0]), int(d.n_visitors_frame.iloc[0])
    d = d[d.block.isin(["swap", "loyalty", "stakes"])].copy()
    for a, b in (("eff_pp", "ppl"), ("eff_lo", "ppl_lo"), ("eff_hi", "ppl_hi")):
        d[b] = d[a]
    for a, b in (("time_pct", "sec"), ("time_lo", "sec_lo"), ("time_hi", "sec_hi")):
        d[b] = med * d[a] / 100.0
    return d, base, med, n_tr, n_vis


# ======================================================================================
def ranked(d, base, med, n_tr, n_vis):
    """Two aligned panels: effect on the choice, and effect on the time taken."""
    ys, rows, heads, rules = [], [], [], []
    y = 0.0
    for dim, head, sub in BLOCKS:
        g = d[d.dim == dim].sort_values("ppl", ascending=False)
        if not len(g):
            continue
        if ys:
            y -= 2.00 if dim not in SEPARATE else 2.60
        if dim in SEPARATE:
            rules.append(y + 1.75)
        cap = f"{int(g.n_trials.iloc[0]):,} decisions" + (f" \u00b7 {sub}" if sub else "")
        heads.append((y + 1.25, y + 0.78, head, cap, DIMCOL[dim]))
        for r in g.itertuples():
            rows.append((y, r))
            ys.append(y)
            y -= 1.0

    fig, (axq, axt) = plt.subplots(
        1, 2, figsize=(16.4, 0.56 * len(rows) + 4.2),
        gridspec_kw=dict(width_ratios=[1.0, 0.88], wspace=0.06))

    for ax in (axq, axt):
        ax.axvline(0, color=INK, lw=1.3, zorder=3)
        ax.set_ylim(min(ys) - 1.3, max(ys) + 2.1)
        ax.grid(axis="x", color=FAINT, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(FAINT)
        ax.tick_params(axis="y", length=0)

    for yy, r in rows:
        for ax in (axq, axt):
            ax.axhspan(yy - 0.47, yy + 0.47, color="#f6f6f4", zorder=0)

    # one ramp per panel, each scaled to its own largest effect so both use their
    # full range; the strip above each axis is the key and uses this same mapping
    qmax = max(abs(r.ppl) for _, r in rows)
    tmax = max(abs(r.sec) for _, r in rows)

    for yy, r in rows:
        col = CMAP_CHOICE(shade(r.ppl, qmax))
        axq.hlines(yy, 0, r.ppl, color=col, lw=3.4, zorder=2)
        axq.errorbar(r.ppl, yy, xerr=[[r.ppl - r.ppl_lo], [r.ppl_hi - r.ppl]],
                     fmt="o", ms=7.0, color=col, ecolor=col, elinewidth=1.5,
                     capsize=3, zorder=4, markeredgecolor="white",
                     markeredgewidth=0.8)
        off = 0.42 if r.ppl >= 0 else -0.42
        axq.text(r.ppl + (abs(r.ppl_hi - r.ppl) + 0.45) * np.sign(off), yy,
                 fmt_ppl(r.ppl), va="center", ha="left" if off > 0 else "right",
                 fontsize=10.5, fontweight="bold",
                 color=INK if not r.eff_ns else MUTED, zorder=5)

        tcol = CMAP_TIME(shade(r.sec, tmax))
        axt.hlines(yy, 0, r.sec, color=tcol, lw=3.4, zorder=2)
        axt.errorbar(r.sec, yy, xerr=[[r.sec - r.sec_lo], [r.sec_hi - r.sec]],
                     fmt="o", ms=7.0, color=tcol, ecolor=tcol, elinewidth=1.5,
                     capsize=3, zorder=4, markeredgecolor="white",
                     markeredgewidth=0.8)
        axt.text(r.sec + (abs(r.sec_hi - r.sec) + 0.02) * (1 if r.sec >= 0 else -1), yy,
                 fmt_sec(r.sec), va="center", ha="left" if r.sec >= 0 else "right",
                 fontsize=10.5, fontweight="bold",
                 color=INK if not r.time_ns else MUTED, zorder=5)

    axq.set_yticks([yy for yy, _ in rows])
    axq.set_yticklabels([SHORT.get(r.label, r.label) for _, r in rows],
                        fontsize=11.5, color=INK)
    axt.set_yticks([])

    for yy in rules:
        for ax in (axq, axt):
            ax.axhline(yy, color=FAINT, lw=1.1, zorder=1)

    axq.set_title("Does it change WHAT they choose?", fontsize=15, fontweight="bold",
                  pad=42, color=INK)
    axt.set_title("Does it change HOW LONG they take?", fontsize=15, fontweight="bold",
                  pad=42, color=INK)
    axq.set_xlabel("out of 100 decisions, how many MORE pick the life-saving option\n"
                   f"(vs the average level of the same attribute; {base*100:.0f} of 100 "
                   "do overall)", fontsize=11.5, color=INK2, labelpad=9)
    axt.set_xlabel(f"seconds added to a typical {med:.0f}-second decision\n"
                   "(vs the average level of the same attribute)",
                   fontsize=11.5, color=INK2, labelpad=9)
    axq.margins(x=0.14)
    axt.margins(x=0.16)

    axq.text(0.0, 1.030, "\u2190  fewer pick it", transform=axq.transAxes,
             fontsize=11, fontweight="bold", color=RAMP_CHOICE[0][1], ha="left")
    axq.text(1.0, 1.030, "more pick it  \u2192", transform=axq.transAxes,
             fontsize=11, fontweight="bold", color=RAMP_CHOICE[1][-2], ha="right")
    axt.text(0.0, 1.030, "\u2190  faster", transform=axt.transAxes,
             fontsize=11, fontweight="bold", color=RAMP_TIME[0][1], ha="left")
    axt.text(1.0, 1.030, "slower  \u2192", transform=axt.transAxes,
             fontsize=11, fontweight="bold", color=RAMP_TIME[1][-2], ha="right")

    fig.suptitle("Put a more sympathetic recipient on the worse option and people "
                 "slow down AND choose worse",
                 fontsize=19, fontweight="bold", color=INK, x=0.012, ha="left", y=0.985)
    fig.text(0.012, 0.955,
             "Each row is one randomised swap: this level on the option that saves "
             "FEWER lives, rather than on the option that saves more.",
             fontsize=12.5, color=INK2, ha="left")

    fig.tight_layout(rect=[0.0, 0.105, 1.0, 0.942])
    # fixed margins: a gutter wide enough for the tick labels AND the block headings,
    # and room under the axis labels for the four notes
    fig.subplots_adjust(left=0.192, bottom=0.185)

    # The key for each ramp is a strip along the top of its own panel. Because colour
    # is a function of the value and the value IS the x position, a strip sampled
    # across the axis through the same mapping is an exact legend - the shade above
    # any point on the axis is the shade a bar reaching that far would carry. Drawn
    # after the layout so the axis limits are final.
    for ax, cmap, vmax in ((axq, CMAP_CHOICE, qmax), (axt, CMAP_TIME, tmax)):
        lo, hi = ax.get_xlim()
        grad = np.array([[shade(v, vmax) for v in np.linspace(lo, hi, 512)]])
        strip = ax.inset_axes([0.0, 1.004, 1.0, 0.013])
        strip.imshow(grad, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)
        strip.set_xticks([])
        strip.set_yticks([])
        for s in strip.spines.values():
            s.set_visible(False)

    # headings go in the gap above each block, in that gutter. Placed after the layout
    # is settled, because only then is transData final.
    inv = fig.transFigure.inverted()
    for yh, yc, head, sub, col in heads:
        fig.text(0.006, inv.transform(axq.transData.transform((0, yh)))[1], head,
                 fontsize=10.4, fontweight="bold", color=col, va="center", ha="left")
        fig.text(0.006, inv.transform(axq.transData.transform((0, yc)))[1], sub,
                 fontsize=9.3, color=MUTED, va="center", ha="left", style="italic")

    notes(fig, 205, 9.6, 0.010, 0.0150, [
        f"Visitor fixed effects, visitor-clustered 95% CIs (the caps on each dot). "
        f"Frame {n_tr:,} decisions by {n_vis:,} people; each attribute is estimated on "
        "the decisions where the two options carry different levels of it. Colour tracks the SIZE of the effect on each panel's own scale - the strip along the top of a panel is its key, read against the axis below it.",
        "Levels within an attribute are centred to sum to zero, so each is read against "
        "the average level of that same attribute. They are not independent of one "
        "another: in a two-level attribute each is the other's mirror.",
        "Below the rule the estimand differs. LIVES is a per-10x slope on that side, not "
        "a swap. SOMEONE THEY KNOW never appears on the better option, so those three "
        "are compared with each other, worse option held at 1 life.",
        "Location is excluded throughout: 'far' sits on the worse option on only 9.9% of "
        "the decisions carrying it, so that swap is not randomised. "
        "Exploratory. Code and full output: github.com/Ps-Rocks/mygoodness-decision-pull."])

    out = FIG / "fig_pull_ranked.png"
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


# ======================================================================================
def scatter(d, base, med, n_tr, n_vis):
    """The two outcomes against each other. Dots only; everything else is in the key.

    The plot area carries nothing but the points, the axes and the zero lines. No
    connecting lines, no labels on the dots: each point is numbered and the numbers
    are read off the key on the right. Fifteen overlapping text labels made the
    earlier version of this figure unreadable in exactly the region where the
    interesting points sit.
    """
    # The stakes rows are not levels of an attribute - they are "per 10x more lives"
    # on one side - so they do not belong on a plot whose whole claim is about which
    # level of a swap pulls hardest. They stay in the ranked figure.
    shown = [b for b in BLOCKS if b[0] != "stakes"]

    pts = []
    for dim, head, _ in shown:
        for r in d[d.dim == dim].itertuples():
            pts.append((r.sec, r.ppl, r.label, dim))
    pts.sort(key=lambda p: -p[1])          # numbered from the strongest repel down

    fig, (ax, key) = plt.subplots(
        1, 2, figsize=(15.2, 9.0),
        gridspec_kw=dict(width_ratios=[1.0, 0.62], wspace=0.05))

    ax.axhline(0, color=INK, lw=1.2, zorder=2)
    ax.axvline(0, color=INK, lw=1.2, zorder=2)
    ax.grid(color=FAINT, lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    for x, y, _, dim in pts:
        ax.scatter(x, y, s=165, color=DIMCOL[dim], zorder=5,
                   edgecolor="white", linewidth=1.4,
                   marker="o" if dim != "loyalty" else "s")

    ax.margins(x=0.10, y=0.11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)
    ax.set_xlabel(f"seconds added to a typical {med:.0f}-second decision"
                  "                \u2192  slower",
                  fontsize=12.5, color=INK2, labelpad=10)
    ax.set_ylabel("out of 100 decisions, how many MORE pick the life-saving option\n"
                  "\u2191  better", fontsize=12.5, color=INK2, labelpad=10)

    # ---- the key ------------------------------------------------------------
    # Three columns only. The attribute is carried by the dot colour, with a
    # compact colour legend at the foot, rather than a fourth text column that
    # would collide with the numbers.
    key.axis("off")
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    LBL_X, CH_X, TM_X = 0.085, 0.76, 0.99

    y = 0.975
    key.text(0.0, y, "KEY", fontsize=11, fontweight="bold", color=INK,
             va="top", ha="left")
    y -= 0.048
    key.text(0.0, y, "numbered from the level people abandon most readily",
             fontsize=9.0, color=MUTED, va="top", ha="left", style="italic")
    y -= 0.030
    key.text(0.0, y, "to the one that pulls hardest",
             fontsize=9.0, color=MUTED, va="top", ha="left", style="italic")
    y -= 0.052

    key.text(LBL_X, y, "attribute level", fontsize=9.0, color=MUTED,
             va="center", ha="left", style="italic")
    key.text(CH_X, y, "per 100", fontsize=9.0, color=MUTED,
             va="center", ha="right", style="italic")
    key.text(TM_X, y, "seconds", fontsize=9.0, color=MUTED,
             va="center", ha="right", style="italic")
    y -= 0.014
    key.plot([0.0, 1.0], [y, y], color=FAINT, lw=0.9,
             transform=key.transAxes, clip_on=False)
    y -= 0.040

    for i, (x, yy, label, dim) in enumerate(pts, start=1):
        key.scatter(0.028, y, s=215, color=DIMCOL[dim], edgecolor="white",
                    linewidth=1.3, marker="o" if dim != "loyalty" else "s",
                    transform=key.transAxes, clip_on=False, zorder=4)
        key.text(0.028, y, str(i), color="white", fontsize=8.8,
                 fontweight="bold", ha="center", va="center", zorder=5)
        key.text(LBL_X, y, label, fontsize=11.2, color=INK,
                 va="center", ha="left")
        key.text(CH_X, y, f"{yy:+.1f}", fontsize=10.8, color=INK,
                 va="center", ha="right", fontweight="bold")
        key.text(TM_X, y, f"{x:+.2f}s", fontsize=10.8, color=INK,
                 va="center", ha="right", fontweight="bold")
        y -= 0.0465

    y -= 0.018
    key.plot([0.0, 1.0], [y, y], color=FAINT, lw=0.9,
             transform=key.transAxes, clip_on=False)
    y -= 0.038
    key.text(0.0, y, "colour = which attribute", fontsize=9.0, color=MUTED,
             va="center", ha="left", style="italic")
    y -= 0.040
    for dim, head, _ in shown:
        key.scatter(0.028, y, s=120, color=DIMCOL[dim], edgecolor="white",
                    linewidth=1.1, marker="o" if dim != "loyalty" else "s",
                    transform=key.transAxes, clip_on=False, zorder=4)
        key.text(0.085, y, head.lower(), fontsize=10.0, color=INK2,
                 va="center", ha="left")
        y -= 0.037

    fig.suptitle("Hesitation and error are the same signal",
                 fontsize=19, fontweight="bold", color=INK, x=0.012, ha="left",
                 y=0.983)
    fig.text(0.012, 0.941,
             "One dot per attribute level. Whatever slows people down is what "
             "costs lives: every attribute runs bottom-right to top-left.",
             fontsize=12.5, color=INK2, ha="left")

    fig.subplots_adjust(left=0.070, right=0.975, top=0.880, bottom=0.300)
    # numerals last: several levels sit within a hundredth of a second of each
    # other, so the number is nudged aside (with a hairline when it has to move
    # far) rather than being drawn inside a dot it would be illegible in
    place_labels(ax, [(x, y, str(i), DIMCOL[dim])
                      for i, (x, y, _, dim) in enumerate(pts, start=1)],
                 fontsize=11.0)
    notes(fig, 192, 9.8, 0.010, 0.0145, [
        "The same estimates as the ranked figure. A dot in the lower right is a level "
        "people hesitate over and then give in to; one in the upper left is a level "
        "they dismiss quickly.",
        "The points are NOT independent: within an attribute the levels are centred to "
        "sum to zero, so a pooled correlation over all of them would be inflated by "
        "that mirroring. The claim is the per-attribute one. Within each attribute the "
        "correlation between the two outcomes is -1.000 (sex), -0.998 (age), -0.997 "
        "(cause), -0.996 (branding) and -0.981 (someone they know).",
        "Squares mark the one block whose sample differs: a relative, a cash payout and "
        "a named individual never appear on the better option, so those three are "
        "compared with each other inside their own family, worse option held at 1 life.",
        "Two rows from the ranked figure are not here: 'the better / worse option saves "
        "10x more lives' is a per-10x slope, not a swap between levels, so it has no "
        "place on these axes. Location is excluded everywhere: 'far' sits on the worse "
        "option on only 9.9% of the decisions that carry it.",
        f"Visitor fixed effects, visitor-clustered CIs. Frame {n_tr:,} decisions by "
        f"{n_vis:,} people, baseline {base*100:.0f} of 100. "
        "Exploratory. Code and full output: github.com/Ps-Rocks/mygoodness-decision-pull."])

    out = FIG / "fig_pull_scatter.png"
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    FIG.mkdir(exist_ok=True)
    d, base, med, n_tr, n_vis = load()
    ranked(d, base, med, n_tr, n_vis)
    scatter(d, base, med, n_tr, n_vis)


if __name__ == "__main__":
    main()
