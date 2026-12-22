"""The four estimands, each with the design check that licenses it.

    balance              is the swap actually randomised? run before anything else
    swap_block           age, gender, cause, brand -- the headline estimand
    loyalty_block        kin / cash-to-self / a named individual
    stakes_block         how many lives are on each side
    location_sensitivity location, which fails the balance check, as a diagnostic

The headline estimand, the swap
-------------------------------
For a dimension D with levels L1..Lk, on the decisions where the two options
carry different, defined levels of D:

    x_L = 1{L is on the option that saves FEWER lives}
        - 1{L is on the option that saves MORE lives}          in {-1, 0, +1}

    y = b_L1 x_L1 + ... + b_Lk x_Lk,  visitor FE, visitor-clustered CIs

Each b_L reads: putting this level on the option that saves fewer lives, rather
than the dimension's average level, moves the outcome by b_L. A large negative
efficiency coefficient is a level whose pull costs lives; a large positive one
is a level people are happy to abandon.

Why this and not "is the attribute on the worse option?"
--------------------------------------------------------
Measuring each attribute as a property of the worse option, against every other
decision as the comparison group, is causal only if the attribute lands on the
worse option about half the time. Audited on this export, it does not:

    relative / cash-to-self / named    P(on worse | present) = 1.000
    someone far away                                           0.099
    child / older person / woman                               0.354 - 0.367
    the four causes                                            0.353 - 0.356
    recognised / unrecognised charity                          0.500 / 0.501

At P = 1.000 the coefficient is not "a relative rather than a stranger"; it is
"this decision has a relative in it at all", against a baseline whose worse
option saves a median of 5 lives rather than 1. Different decisions, not the
same decision with one thing changed. The swap above is immune to this because
both arms are the same pair of levels, just exchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from frame import DIM_TITLE, DIMS, NOT_SIDE_RANDOMISED
from inference import fe_fit, sum_to_zero

BALANCE_TOL_P = 0.02     # |P(level on worse) - 0.5| above this and the pair is flagged
BALANCE_TOL_SMD = 0.05   # |standardised stakes gap| above this and the pair is flagged


def _fill(rec, tag, e, lo, hi):
    """time: a log10 coefficient is multiplicative, so report it as a percentage.
       eff:  a linear-probability coefficient is already a proportion."""
    if tag == "time":
        rec.update(time_pct=(10 ** e - 1) * 100,
                   time_lo=(10 ** lo - 1) * 100,
                   time_hi=(10 ** hi - 1) * 100)
    else:
        rec.update(eff_pp=e * 100, eff_lo=lo * 100, eff_hi=hi * 100)
    return rec


# ---------------------------------------------------------------------------
def balance(w, dim, log=print):
    """Per level-pair: how often each level lands on the worse option, and whether
    the two arms differ in how many lives are at stake.

    This is the check that decides whether the swap for `dim` is a randomised
    contrast at all. Two quantities per pair:

      P(first level on worse)  should be 0.5 if the site assigns sides at random
      standardised stakes gap  mean difference in log10 lives between the two
                               arms, over the pooled SD. Near zero means the two
                               arms are facing the same decision difficulty.

    Returns (rows, subset) where subset is the decisions the swap is estimated on.
    """
    _, _, levels, _ = DIMS[dim]
    W, B = w[f"{dim}_worse"].to_numpy(), w[f"{dim}_better"].to_numpy()
    m = (W != B) & np.isin(W, levels) & np.isin(B, levels)
    sub, W, B = w[m], W[m], B[m]

    rows = []
    for i, x in enumerate(levels):
        for y in levels[i + 1:]:
            fwd, rev = (W == x) & (B == y), (W == y) & (B == x)
            tot = int(fwd.sum() + rev.sum())
            if not tot:
                continue
            rec = dict(dim=dim, pair=f"{x} / {y}", n=tot,
                       p_first_on_worse=fwd.sum() / tot)
            for col in ("log_better", "log_worse"):
                a, b = sub.loc[fwd, col], sub.loc[rev, col]
                pooled = np.sqrt((a.var() + b.var()) / 2)
                rec[f"{col}_smd"] = (float(a.mean() - b.mean()) / pooled
                                     if pooled > 0 else 0.0)
            rec["flag"] = (abs(rec["p_first_on_worse"] - 0.5) > BALANCE_TOL_P
                           or abs(rec["log_better_smd"]) > BALANCE_TOL_SMD
                           or abs(rec["log_worse_smd"]) > BALANCE_TOL_SMD)
            rows.append(rec)
            log(f"  {dim:9s} {rec['pair']:<28s} n={tot:>9,}  "
                f"P(first on worse)={rec['p_first_on_worse']:.4f}  "
                f"stakes smd {rec['log_better_smd']:+.3f} / {rec['log_worse_smd']:+.3f}"
                + ("   <-- NOT BALANCED" if rec["flag"] else ""))
    return rows, sub


# ---------------------------------------------------------------------------
def swap_block(w, dim, log=print):
    """Sum-to-zero level effects from the within-dimension swap. The headline."""
    _, _, levels, labels = DIMS[dim]
    bal, sub = balance(w, dim, log=log)
    sub = sub.copy()
    k = len(levels)

    for L in levels:
        sub[f"x_{L}"] = ((sub[f"{dim}_worse"] == L).astype(float)
                         - (sub[f"{dim}_better"] == L).astype(float))
    fit_on = [f"x_{L}" for L in levels[:-1]]   # drop one: the k columns sum to 0

    est = {}
    for ycol, tag in (("logrt", "time"), ("y_efficient", "eff")):
        tab, V = fe_fit(sub, ycol, fit_on, return_vcov=True)
        b = tab.loc[["const"] + fit_on, "estimate"].to_numpy(float)
        est[tag] = sum_to_zero(b, V, k)

    rows = []
    for i, L in enumerate(levels):
        rec = dict(term=f"{dim}:{L}", label=labels[L], dim=dim,
                   block="swap" if dim not in NOT_SIDE_RANDOMISED else "swap_unbalanced",
                   dim_title=DIM_TITLE[dim], level=L,
                   n_trials=len(sub), n_visitors=int(sub.visitorId.nunique()),
                   side_randomised=dim not in NOT_SIDE_RANDOMISED,
                   balanced=not any(r["flag"] for r in bal))
        for tag in ("time", "eff"):
            e, s = est[tag][0][i], est[tag][1][i]
            _fill(rec, tag, e, e - 1.96 * s, e + 1.96 * s)
        rows.append(rec)
        log(f"    {labels[L]:<34s} time {rec['time_pct']:+6.2f}%  "
            f"eff {rec['eff_pp']:+6.2f}pp  "
            f"[{rec['eff_lo']:+.2f}, {rec['eff_hi']:+.2f}]")
    return rows, bal


# ---------------------------------------------------------------------------
def loyalty_block(w, log=print):
    """A relative / a cash payout to them / a named individual.

    All three sit on the option that saves fewer lives on 100% of the decisions
    that carry them, so the swap above does not exist for them. What the site
    DOES randomise is which of the three appears. Hold the worse option at
    exactly 1 life -- true of 100% of the cash and named decisions -- require
    exactly one of the three to be present, and they become comparable to each
    other. Reported sum-to-zero like the swaps, plus the three raw rates.

    log_better is carried as a covariate because the better option still varies
    across these decisions.
    """
    k_, s_, n_ = (w.a_kin_on_worse.to_numpy(), w.a_self_on_worse.to_numpy(),
                  w.a_named_on_worse.to_numpy())
    m = ((k_ + s_ + n_) == 1) & (w.lives_worse.to_numpy() == 1)
    sub = w[m].copy()
    sub["x_kin"], sub["x_self"], sub["x_named"] = k_[m], s_[m], n_[m]

    seen = sub.groupby("visitorId")[["x_kin", "x_self", "x_named"]].max().sum(axis=1)
    log(f"  {len(sub):,} decisions, {sub.visitorId.nunique():,} people, "
        f"{int((seen == 3).sum()):,} of them see all three")

    levels = ["kin", "self", "named"]
    labels = {"kin": "a relative of theirs", "self": "a cash payout to them",
              "named": "a named individual"}
    for L in levels:
        g = sub[sub[f"x_{L}"] == 1]
        log(f"    {labels[L]:<24s} n={len(g):>9,}  raw rate {g.y_efficient.mean():.4f}")

    fit_on = ["x_kin", "x_self", "log_better"]   # drop `named`, then re-centre
    est = {}
    for ycol, tag in (("logrt", "time"), ("y_efficient", "eff")):
        tab, V = fe_fit(sub, ycol, fit_on, return_vcov=True)
        b = tab.loc[["const"] + fit_on, "estimate"].to_numpy(float)
        est[tag] = sum_to_zero(b, V, 3)   # log_better sits after the level columns

    rows = []
    for i, L in enumerate(levels):
        rec = dict(term=f"loyalty:{L}", label=labels[L], dim="loyalty",
                   block="loyalty",
                   dim_title="Who the option that saves fewer lives helps",
                   level=L, n_trials=len(sub),
                   n_visitors=int(sub.visitorId.nunique()),
                   side_randomised=False, balanced=True,
                   raw_rate=float(sub.loc[sub[f"x_{L}"] == 1, "y_efficient"].mean()))
        for tag in ("time", "eff"):
            e, s = est[tag][0][i], est[tag][1][i]
            _fill(rec, tag, e, e - 1.96 * s, e + 1.96 * s)
        rows.append(rec)
        log(f"    {labels[L]:<34s} time {rec['time_pct']:+6.2f}%  "
            f"eff {rec['eff_pp']:+6.2f}pp  "
            f"[{rec['eff_lo']:+.2f}, {rec['eff_hi']:+.2f}]")
    return rows


# ---------------------------------------------------------------------------
def stakes_block(w, log=print):
    """log10 lives on the better option and on the worse option, entered directly.

    Not a swap -- there are no levels to exchange -- so these are per-10x slopes
    and they are ruled off separately in the figure. Randomised, trial-level, no
    side assignment to check.
    """
    xs = ["log_better", "log_worse"]
    wd = w.dropna(subset=["logrt", "y_efficient", "visitorId"] + xs).copy()
    tf, ef = fe_fit(wd, "logrt", xs), fe_fit(wd, "y_efficient", xs)
    labels = {"log_better": "the better option saves 10x more lives",
              "log_worse": "the worse option saves 10x more lives"}

    rows = []
    for c in xs:
        t, e = tf.loc[c], ef.loc[c]
        rec = dict(term=c, label=labels[c], dim="stakes", block="stakes",
                   dim_title="How many lives are on the table", level=c,
                   n_trials=len(wd), n_visitors=int(wd.visitorId.nunique()),
                   side_randomised=True, balanced=True)
        _fill(rec, "time", float(t.estimate), float(t.ci_low), float(t.ci_high))
        _fill(rec, "eff", float(e.estimate), float(e.ci_low), float(e.ci_high))
        rows.append(rec)
        log(f"    {labels[c]:<40s} time {rec['time_pct']:+6.2f}%  "
            f"eff {rec['eff_pp']:+6.2f}pp")
    return rows


# ---------------------------------------------------------------------------
def location_sensitivity(w, log=print):
    """Location is not side-randomised. Does conditioning on the lives pair fix it?

    'far' lands on the worse option on 9.9% of the decisions carrying it, and
    when it does the better option is 0.48 log10 smaller. If which side 'far'
    falls on were random GIVEN the exact pair of lives numbers, then within a
    (better, worse) cell the assignment would be clean again. This reports how
    much of the design survives that conditioning.

    It does not survive enough to report as a headline: only 28% of the far/near
    decisions sit in a cell with both sides represented. Kept as a diagnostic.
    """
    levels = ["near", "far"]
    W, B = w["location_worse"].to_numpy(), w["location_better"].to_numpy()
    m = (W != B) & np.isin(W, levels) & np.isin(B, levels)
    sub = w[m].copy()
    sub["far_on_worse"] = (sub["location_worse"].to_numpy() == "far").astype(float)

    cell = sub.groupby(["lives_better", "lives_worse"])["far_on_worse"].agg(
        ["mean", "size"])
    mixed = cell[(cell["mean"] > 0.02) & (cell["mean"] < 0.98)]
    log(f"  {len(sub):,} far/near decisions across {len(cell):,} exact lives pairs; "
        f"{len(mixed):,} pairs have both sides, covering "
        f"{int(mixed['size'].sum()):,} decisions "
        f"({mixed['size'].sum() / len(sub):.1%})")
    if not len(mixed):
        log("  no common support -- the location contrast cannot be recovered")
        return []

    keys = set(map(tuple, mixed.index.to_list()))
    keep = sub[[tuple(x) in keys
                for x in zip(sub.lives_better, sub.lives_worse)]].copy()
    keep["cell"] = keep.lives_better.astype(str) + "_" + keep.lives_worse.astype(str)

    rec = dict(term="location:far", label="someone far away", dim="location",
               block="location_sensitivity",
               dim_title="Where the person helped lives (NOT side-randomised)",
               level="far", n_trials=len(keep),
               n_visitors=int(keep.visitorId.nunique()),
               side_randomised=False, balanced=False)
    for ycol, tag in (("logrt", "time"), ("y_efficient", "eff")):
        g = keep.copy()
        # demean within the lives-pair cell AS WELL AS within person, so that the
        # only thing still varying is which side 'far' landed on
        for c in (ycol, "far_on_worse"):
            g[c] = g[c] - g.groupby("cell")[c].transform("mean")
        f = fe_fit(g, ycol, ["far_on_worse"]).loc["far_on_worse"]
        _fill(rec, tag, float(f.estimate), float(f.ci_low), float(f.ci_high))
    log(f"    far on the worse option, within exact lives pairs: "
        f"time {rec['time_pct']:+.2f}%  eff {rec['eff_pp']:+.2f}pp "
        f"[{rec['eff_lo']:+.2f}, {rec['eff_hi']:+.2f}]  (n={len(keep):,})")
    return [rec]
