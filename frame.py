"""Build the analysis frame: one row per decision, with worse/better level columns.

The raw MyGoodness export is TWO ROWS PER TRIAL -- the same decision seen from
each card's point of view, exact mirror images. Everything here works in the
LEFT frame, one row per trial, so "this" always means the left-hand card and no
decision is counted twice.

The central move is in `attach_sides`. Every attribute is recorded per card
("this" / "other"), which is a screen position and tells you nothing causal.
We relabel both cards by which one saves more lives, giving `<dim>_worse` and
`<dim>_better`. That is what makes the swap in estimands.py expressible.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Where the data lives. The export is not public; see README.
# ---------------------------------------------------------------------------
DATA = pathlib.Path(__file__).parent / "data"
BASE = DATA / "base.parquet"        # one row per card-perspective, all design columns
LATENCY = DATA / "latency.parquet"  # _id, task_id, decision_latency_s

MIN_RT, MAX_RT = 2.0, 300.0   # decisions faster or slower than this are not decisions

# dimension -> (this-card column, other-card column, levels kept, labels for figures)
DIMS = {
    "age": ("task_this_who_age", "task_other_who_age",
            ["young", "adult", "senior"],
            {"young": "a child", "adult": "an adult", "senior": "an older person"}),
    "gender": ("task_this_who_gender", "task_other_who_gender",
               ["female", "male"],
               {"female": "a woman", "male": "a man"}),
    "cause": ("task_this_what_cause", "task_other_what_cause",
              ["medical", "nutrition", "assault", "water"],
              {"medical": "medical care", "nutrition": "nutrition",
               "assault": "assault support", "water": "clean water"}),
    "brand": ("task_this_what_brand", "task_other_what_brand",
              ["recognized", "unrecognized", "no brand"],
              {"recognized": "a charity they would recognise",
               "unrecognized": "an unfamiliar charity",
               "no brand": "no charity named"}),
    "location": ("task_this_where_location", "task_other_where_location",
                 ["near", "far"],
                 {"near": "someone nearby", "far": "someone far away"}),
}

DIM_TITLE = {
    "age": "How old the person helped is",
    "gender": "Whether the person helped is a woman or a man",
    "cause": "What the charity does",
    "brand": "Whether the charity is named",
    "location": "Where the person helped lives",
}

# `location` fails the balance check in estimands.balance() -- 'far' lands on the
# worse option on only 9.9% of the decisions carrying it. Kept in the output as a
# diagnostic, never reported as a causal effect.
NOT_SIDE_RANDOMISED = {"location"}

# The cause column has a fifth level, `financial`, which is the cash-to-self arm
# rather than a charity. It is ALWAYS the worse option, so it has no better-option
# arm and no swap exists for it. Excluded from `cause` above; recovered in
# estimands.loyalty_block, where the thing that IS randomised is estimated instead.
_TRUE = {"true", "1", "1.0", "t", "yes"}
_FALSE = {"false", "0", "0.0", "f", "no", "", "nan", "none"}


def to_bool(s: pd.Series) -> pd.Series:
    """Coerce a mixed bool / 'TRUE' / 'FALSE' / 1 / 0 column to nullable boolean.

    Never use .astype(int) on these raw columns: the string 'FALSE' is truthy and
    silently yields a column of all ones.
    """
    if s.dtype == bool:
        return s.astype("boolean")
    if pd.api.types.is_numeric_dtype(s):
        return s.where(s.isna(), s != 0).astype("boolean")
    t = s.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[t.isin(_TRUE)] = True
    out[t.isin(_FALSE)] = False
    return out


def load() -> pd.DataFrame:
    """LEFT frame joined to decision latency, before any filtering."""
    for p in (BASE, LATENCY):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. The MyGoodness export is not redistributed with "
                "this repository -- see README.md. results/ and figures/ are "
                "committed, so figures.py runs without it."
            )
    df = pd.read_parquet(BASE)
    left = df[df["task_this_screen_side"].astype("string") == "Left"]
    lat = pd.read_parquet(LATENCY, columns=["_id", "task_id", "decision_latency_s"])
    return left.merge(lat, on=["_id", "task_id"], how="left", validate="one_to_one")


def cascade(df: pd.DataFrame, log=print) -> pd.DataFrame:
    """The filter cascade, logged at every step so the frame is auditable.

    F2 ("no information hidden on either card") is deliberately NOT applied. The
    site sometimes hid an attribute behind a click, and dropping those decisions
    would throw away a fifth of the data. Hiding is randomised -- P(hidden) is
    0.199 within every dimension's swap sample -- so it cannot bias the swap; at
    most it attenuates. Only 2.4% of decisions were left hidden and never
    revealed. Re-running on the fully-visible subset moves every level effect by
    under 0.3 per 100 and leaves every sign unchanged.
    """
    def step(d, name):
        log(f"  {name:<22s} {len(d):>10,} rows  {d.visitorId.nunique():>9,} visitors")
        return d

    step(df, "F0_raw")
    df = step(df[df["Answered"] == 1], "F1_answered")
    df = step(df[df["task_this_efficiency"] != df["task_other_efficiency"]],
              "F2_no_ties")
    df = step(df[df["decision_latency_s"].between(MIN_RT, MAX_RT)],
              "F3_latency_2_300s")
    return df.copy()


def attach_sides(w: pd.DataFrame) -> pd.DataFrame:
    """Relabel both cards by which one saves more lives, and build the outcomes.

    After this the frame carries, for every dimension D:
        D_worse   the level shown on the option that saves FEWER lives
        D_better  the level shown on the option that saves more
    which is the only framing in which "the same trial with one thing swapped"
    is a statement the data can answer.
    """
    worse_is_other = (w.task_this_efficiency > w.task_other_efficiency).to_numpy()

    # y = 1 when the participant took the option that saves more lives
    chose_this = pd.to_numeric(w.task_this_chosen, errors="coerce").to_numpy(float)
    w["y_efficient"] = np.where(worse_is_other, chose_this, 1.0 - chose_this)

    # log10 of the decision time: times are right-skewed, so a coefficient here is
    # a proportional change, converted to seconds against the median in figures.py
    w["logrt"] = np.log10(w.decision_latency_s.astype(float))

    hi = w[["task_this_efficiency", "task_other_efficiency"]].max(axis=1).astype(float)
    lo = w[["task_this_efficiency", "task_other_efficiency"]].min(axis=1).astype(float)
    w["log_better"] = np.log10(np.clip(hi, 1, None))
    w["log_worse"] = np.log10(np.clip(lo, 1, None))
    w["lives_better"], w["lives_worse"] = hi.to_numpy(), lo.to_numpy()

    for dim, (tc, oc, _, _) in DIMS.items():
        t = w[tc].astype("string").fillna("~").to_numpy()
        o = w[oc].astype("string").fillna("~").to_numpy()
        w[f"{dim}_worse"] = np.where(worse_is_other, o, t)
        w[f"{dim}_better"] = np.where(worse_is_other, t, o)

    # the three loyalty targets, which never appear on the better option
    for key, tc, oc in (("a_kin", "task_this_isKin", "task_other_isKin"),
                        ("a_self", "task_this_who_self", "task_other_who_self"),
                        ("a_named", "task_this_who_named", "task_other_who_named")):
        t = to_bool(w[tc]).fillna(False).to_numpy()
        o = to_bool(w[oc]).fillna(False).to_numpy()
        w[f"{key}_on_worse"] = np.where(worse_is_other, o, t).astype(float)

    return w


def build(log=print) -> pd.DataFrame:
    """load -> cascade -> attach_sides. The frame every estimand in estimands.py uses."""
    w = attach_sides(cascade(load(), log=log))
    log(f"frame {len(w):,} decisions by {w.visitorId.nunique():,} people")
    log(f"base rate {w.y_efficient.mean():.4f}; "
        f"median decision time {w.decision_latency_s.median():.0f}s")
    return w
