"""Panel C, re-specified; and the first pass at combinations of features.

Writes outputs/COMBO/.

Part 1 - Panel C
----------------
Panel C of Figure 2b is a decision-time drivers chart. Its option-level rows
("a relative of theirs", "a child", "medical", ...) were built as "the attribute
of the LESS EFFICIENT option", which is not a randomised contrast on this export
- see x_features_clean.py. Those rows are replaced here by the level-swap time
effects from outputs/FEATCLEAN/, which are randomised.

The remaining rows ARE well defined and are refitted here in one joint
visitor-FE model, exactly as before:

    trial difficulty       log efficiency ratio, log lives at stake
    do the options differ  differ_on_* (a contrast, not an attribute)
    session context        controls, not randomised

The split matters and is labelled on the figure: the swap effects are each
estimated on the decisions where that attribute differs, the rest on the whole
frame. They are no longer coefficients of one joint model.

Part 2 - combinations
---------------------
The swap effects are marginal, one attribute at a time. The question is what
happens when two pulls land on the SAME option: do they add, compound, or
saturate?

For dimension D on a given decision, the main-effects model predicts a pull of

    s_D = b_{level on the worse option} - b_{level on the better option}

(zero when the two options carry the same level of D). Summing s_D over the
four randomised dimensions gives the additive prediction for that decision,
P = sum_D s_D, in the units of the outcome.

Two tests:

  pairwise    y ~ s_1 + s_2 + s_1*s_2, visitor FE, on decisions where both
              dimensions differ. A zero interaction means the two pulls add.

  calibration y ~ P, visitor FE. A slope of 1 means the additive prediction is
              exactly right on average. Adding P^2 tests for curvature: a
              negative quadratic term on the efficiency outcome would mean
              stacked pulls saturate - the second pull buys less than the first.

b is taken from the main-effects fit on the full sample, so P is a generated
regressor; the slope's interval is therefore descriptive, not a formal test of
b itself. The curvature is the quantity of interest and it does not depend on
the scale of b.
"""
import itertools
import pathlib
import time

import numpy as np
import pandas as pd

import frame
from frame import DIMS
from inference import fe_fit

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "results" / "combo"
FEATCLEAN = ROOT / "results" / "results.csv"
# the dimensions whose swap passed the balance check
DIMS4 = ["age", "gender", "cause", "brand"]

# Panel C rows that survive the audit and are refitted jointly
PANELC_JOINT = [
    ("Trial difficulty", "trial-level, randomised", [
        ("log_efficiency_ratio", "10x bigger gap in lives saved"),
        ("log_lives_at_stake", "10x more lives at stake"),
    ]),
    ("Whether the two options differ at all", "a contrast, not an attribute", [
        ("differ_on_cause", "different causes"),
        ("differ_on_brand", "different branding"),
        ("differ_on_location", "different locations"),
        ("differ_on_age", "different recipient ages"),
        ("differ_on_gender", "different recipient genders"),
    ]),
    ("Session context", "controls - these are NOT randomised", [
        ("first_trial_of_session", "their very first trial"),
        ("description_opened", "they opened the description"),
        ("uncovered_the_info", "they clicked to uncover the number"),
        ("information_hidden", "the number was hidden behind a click"),
        ("position_in_session", "later in the session (avg. per task)"),
    ]),
]
NOT_RANDOMISED = {"first_trial_of_session", "description_opened",
                  "uncovered_the_info", "position_in_session"}


def load_frame(log):
    return frame.build(log=log)


# ======================================================================= part 1
def panelC(w, log):
    """Refit the rows of Panel C that are genuinely identified."""
    terms = [t for _, _, items in PANELC_JOINT for t, _ in items]
    labels = {t: l for _, _, items in PANELC_JOINT for t, l in items}
    group = {t: g for g, _, items in PANELC_JOINT for t, _ in items}
    sub = w.dropna(subset=["logrt", "visitorId"] + terms).copy()
    log(f"joint model on {len(sub):,} decisions, "
            f"{sub.visitorId.nunique():,} people, {len(terms)} regressors")
    tab = fe_fit(sub, "logrt", terms)

    rows = []
    for t in terms:
        r = tab.loc[t]
        rec = dict(term=t, label=labels[t], group=group[t], block="panelC_joint",
                   source="refit", randomised=t not in NOT_RANDOMISED,
                   n_trials=len(sub), n_visitors=int(sub.visitorId.nunique()),
                   time_pct=(10 ** float(r.estimate) - 1) * 100,
                   time_lo=(10 ** float(r.ci_low) - 1) * 100,
                   time_hi=(10 ** float(r.ci_high) - 1) * 100)
        rows.append(rec)
        log(f"    {labels[t]:<42s} time {rec['time_pct']:+6.2f}% "
                f"[{rec['time_lo']:+.2f}, {rec['time_hi']:+.2f}]")

    # the option-level rows, taken from the swap analysis rather than refitted
    fc = pd.read_csv(FEATCLEAN)
    fc = fc[fc.block.isin(["swap", "loyalty"])]
    for r in fc.itertuples():
        rows.append(dict(
            term=r.term, label=r.label, group=r.dim_title, block="panelC_swap",
            source="level swap (FEATCLEAN)", randomised=bool(r.side_randomised),
            n_trials=int(r.n_trials), n_visitors=int(r.n_visitors),
            time_pct=r.time_pct, time_lo=r.time_lo, time_hi=r.time_hi))
    log(f"  + {len(fc)} swap rows carried in from FEATCLEAN")
    return rows


# ======================================================================= part 2
def pull_scores(w, coef, log):
    """s_D per decision, and the additive total P, for each outcome."""
    ok = pd.Series(True, index=w.index)
    for dim in DIMS4:
        _, _, levels, _ = DIMS[dim]
        ok &= w[f"{dim}_worse"].isin(levels) & w[f"{dim}_better"].isin(levels)
    sub = w[ok].copy()
    log(f"combination sample: {len(sub):,} decisions "
            f"({len(sub)/len(w):.1%} of the frame), "
            f"{sub.visitorId.nunique():,} people "
            "- every one of the four attributes defined on both options")

    for tag in ("eff", "time"):
        tot = np.zeros(len(sub))
        for dim in DIMS4:
            b = coef[tag][dim]            # level -> coefficient
            sw = sub[f"{dim}_worse"].map(b).to_numpy(float)
            bt = sub[f"{dim}_better"].map(b).to_numpy(float)
            sub[f"s_{tag}_{dim}"] = sw - bt
            tot += sw - bt
        sub[f"P_{tag}"] = tot
        log(f"  P_{tag}: mean {tot.mean():+.3f}, sd {tot.std():.3f}, "
                f"range [{tot.min():+.2f}, {tot.max():+.2f}]")
    return sub


def pairwise(sub, log):
    """Do two pulls on the same option add? One interaction per dimension pair."""
    rows = []
    for tag, ycol in (("eff", "y_efficient"), ("time", "logrt")):
        for d1, d2 in itertools.combinations(DIMS4, 2):
            g = sub[(sub[f"{d1}_worse"] != sub[f"{d1}_better"])
                    & (sub[f"{d2}_worse"] != sub[f"{d2}_better"])].copy()
            if len(g) < 5000:
                continue
            a, b = f"s_{tag}_{d1}", f"s_{tag}_{d2}"
            g["inter"] = g[a] * g[b]
            t = fe_fit(g, ycol, [a, b, "inter"])
            r = t.loc["inter"]
            # scale: the interaction is in (outcome per unit s1 per unit s2);
            # report it at one SD of each, which is the size of a typical pair
            sc = g[a].std() * g[b].std()
            rec = dict(outcome=tag, pair=f"{d1} x {d2}", n_trials=len(g),
                       n_visitors=int(g.visitorId.nunique()),
                       main1=float(t.loc[a, "estimate"]),
                       main2=float(t.loc[b, "estimate"]),
                       inter=float(r.estimate) * sc,
                       inter_lo=float(r.ci_low) * sc,
                       inter_hi=float(r.ci_high) * sc)
            rec["ns"] = rec["inter_lo"] <= 0 <= rec["inter_hi"]
            rows.append(rec)
            log(f"    {tag:4s} {d1:7s} x {d2:<7s} n={len(g):>8,}  "
                    f"interaction (per SDxSD) {rec['inter']:+.4f} "
                    f"[{rec['inter_lo']:+.4f}, {rec['inter_hi']:+.4f}]"
                    + ("  n.s." if rec["ns"] else ""))
    return rows


def calibration(sub, log):
    """Is the additive prediction right, and does it bend when pulls stack?"""
    rows, binned = [], []
    for tag, ycol in (("eff", "y_efficient"), ("time", "logrt")):
        g = sub.copy()
        P = f"P_{tag}"
        g["P2"] = g[P] ** 2
        lin = fe_fit(g, ycol, [P])
        qua = fe_fit(g, ycol, [P, "P2"])
        sl, q = lin.loc[P], qua.loc["P2"]
        rows.append(dict(
            outcome=tag, n_trials=len(g), n_visitors=int(g.visitorId.nunique()),
            slope=float(sl.estimate), slope_lo=float(sl.ci_low),
            slope_hi=float(sl.ci_high),
            curv=float(q.estimate), curv_lo=float(q.ci_low),
            curv_hi=float(q.ci_high),
            curv_ns=bool(float(q.ci_low) <= 0 <= float(q.ci_high))))
        log(f"    {tag:4s} additive slope {float(sl.estimate):+.4f} "
                f"[{float(sl.ci_low):+.4f}, {float(sl.ci_high):+.4f}]   "
                f"curvature {float(q.estimate):+.5f} "
                f"[{float(q.ci_low):+.5f}, {float(q.ci_high):+.5f}]"
                + ("  n.s." if rows[-1]["curv_ns"] else ""))

        # observed, within person, against the predicted pull in 20 bins
        g["yd"] = g[ycol] - g.groupby("visitorId")[ycol].transform("mean")
        g["Pd"] = g[P] - g.groupby("visitorId")[P].transform("mean")
        qs = pd.qcut(g[P], 20, duplicates="drop")
        agg = g.groupby(qs, observed=True).agg(
            pred=(P, "mean"), obs=("yd", "mean"), n=("yd", "size"),
            sd=("yd", "std"))
        for r in agg.itertuples():
            binned.append(dict(outcome=tag, pred=r.pred, obs=r.obs, n=int(r.n),
                               se=r.sd / np.sqrt(r.n)))
    return rows, binned


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    log(f"Panel C re-specified, and combinations of features  "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}")
    w = load_frame(log)

    log("--- part 1: Panel C, the rows that are identified ---")
    pc = panelC(w, log)
    pd.DataFrame(pc).to_csv(OUT / "panelC.csv", index=False)

    log("--- part 2: per-decision additive pull ---")
    fc = pd.read_csv(FEATCLEAN)
    fc = fc[fc.block == "swap"]
    coef = {"eff": {}, "time": {}}
    for dim in DIMS4:
        g = fc[fc.dim == dim]
        coef["eff"][dim] = dict(zip(g.level, g.eff_pp / 100.0))
        coef["time"][dim] = dict(zip(g.level, np.log10(1 + g.time_pct / 100.0)))
    sub = pull_scores(w, coef, log)

    log("--- part 2a: do two pulls on the same option add? ---")
    pw = pairwise(sub, log)
    pd.DataFrame(pw).to_csv(OUT / "pairwise.csv", index=False)

    log("--- part 2b: is the additive prediction calibrated? ---")
    cal, binned = calibration(sub, log)
    pd.DataFrame(cal).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(binned).to_csv(OUT / "calibration_bins.csv", index=False)

    ns = sum(r["ns"] for r in pw)
    log(f"{ns} of {len(pw)} pairwise interactions are indistinguishable from zero")
    log(f"wall time {time.time() - t0:.1f}s")
    (OUT / "run.log").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
