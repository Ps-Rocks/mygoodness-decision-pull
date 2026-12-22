# What pulls people off the life-saving choice

Bare-bones code for two figures from the MyGoodness decision-time project
(Prathmesh Soni and Erez Yoeli, MIT).

MyGoodness shows a visitor two charitable options side by side. One saves more
lives than the other. Both carry randomised attributes — who is helped, what
the charity does, whether it is named. This repository estimates, for each
attribute level, **what happens when that level is moved onto the option that
saves fewer lives**: how much less often people take the life-saving option,
and how much longer they take to decide.

**The finding: within every attribute, whatever slows people down is what costs
lives.** The two outcomes do not come apart.

| Put this on the option that saves fewer lives | Choice, per 100 | Time |
|---|---:|---:|
| a child | **−11.7** | **+0.59s** |
| a relative of theirs | **−10.4** | **+1.10s** |
| medical care | −4.6 | +0.24s |
| clean water | −2.0 | +0.13s |
| an unfamiliar charity | −1.7 | +0.17s |
| a woman | −1.5 | +0.13s |
| an adult | −0.3 | −0.03s *(n.s. on time)* |
| a charity they would recognise | −0.7 | +0.10s |
| no charity named | +2.4 | −0.27s |
| nutrition | +2.2 | −0.12s |
| assault support | +4.4 | −0.24s |
| a named individual | **+10.4** | **−0.83s** |
| an older person | **+12.0** | **−0.54s** |

Each effect is against the **average level of the same attribute**, not against
a dropped reference level. Within-attribute correlation between the two
outcomes: age −0.998, cause −0.997, brand −0.996, loyalty −0.981, gender
−1.000. A *named individual* repels rather than attracts, which cuts against
the identifiable-victim literature.

![ranked](figures/fig_pull_ranked.png)

![scatter](figures/fig_pull_scatter.png)

## The estimand

For an attribute `D` with levels `L1..Lk`, on the decisions where the two
options carry different, defined levels of `D`:

```
x_L = 1{L is on the option that saves FEWER lives}
    - 1{L is on the option that saves MORE  lives}        in {-1, 0, +1}

y   = b_L1 x_L1 + ... + b_Lk x_Lk,   visitor fixed effects,
                                     visitor-clustered 95% CIs
```

The `k` regressors sum to zero on every row, so one is dropped to fit and the
whole vector is then re-centred to sum to zero, with the covariance carried
through the contrast matrix (`inference.sum_to_zero`). Both arms of the
contrast are the same pair of levels, just exchanged, which is what makes this
a randomised comparison.

### Why not "is the attribute on the worse option?"

Because the attribute has to land on the worse option about half the time for
that to be causal, and on this export it does not:

| | P(on the worse option, given present) |
|---|---:|
| a relative / cash to self / a named individual | **1.000** |
| someone far away | **0.099** |
| a child / an older person / a woman | 0.354 – 0.367 |
| the four causes | 0.353 – 0.356 |
| a recognised / unrecognised charity | 0.500 / 0.501 |

At P = 1.000 the coefficient is not "a relative rather than a stranger" — it is
"this decision has a relative in it at all", against a baseline whose worse
option saves a median of 5 lives rather than 1. Different decisions, not the
same decision with one thing changed.

### The design check that licenses the swap

`estimands.balance` runs before every swap and is written to
`results/balance.csv`. Within a dimension the side assignment is exact:

| dimension | pairs | P(level on worse option) | stakes gap between arms |
|---|---|---|---|
| age | 3 | .4990 – .5006 | ≤ 0.008 |
| gender | 1 | .4995 | ≤ 0.001 |
| cause | 6 | .4963 – .5030 | ≤ 0.029 |
| brand | 3 | .4988 – .5012 | ≤ 0.011 |
| **location** | 1 | **.0991** | **1.23** |

"Stakes gap" is the standardised mean difference in `log10` lives between the
two arms. 13 of 14 pairs pass; **location** fails both tests and is excluded
from the figures, kept only as a stratified diagnostic.

### Two blocks that are not swaps

- **loyalty** — a relative, a cash payout to the visitor, and a named
  individual are *always* on the worse option, so no swap exists. What the site
  does randomise is which of the three appears, so they are compared with each
  other, worse option held at exactly 1 life.
- **stakes** — `log10` lives on each side, entered directly. A per-10× slope,
  not a level swap, so it is ruled off at the foot of the ranked figure and
  left out of the scatter entirely.

## Frame

One row per decision, LEFT card frame (the raw export is two mirrored rows per
trial). Filters: answered → efficiencies differ → decision time in [2, 300]s.
**2,516,817 decisions by 256,044 people**; 78 of 100 take the life-saving
option overall; median decision time 14s.

The "no information hidden" filter is deliberately *not* applied — it would
drop a fifth of the data. Hiding is randomised (P = 0.199 within every
dimension's swap sample), so it cannot bias the swap, and only 2.4% of
decisions were left hidden and never revealed. Re-running on the fully-visible
subset moves every level effect by under 0.3 per 100 and changes no sign.

## Layout

```
inference.py              cluster-robust OLS, visitor FE, sum-to-zero contrasts
frame.py                  load, filter cascade, worse/better relabelling
estimands.py              the balance check and the four estimands
estimate.py               entry point -> results/
figures.py                entry point -> figures/            (figures 1-2)

combinations.py           Panel C re-specified, and whether pulls add
figures_combinations.py   entry point -> figures/            (figures 3-4)

results/                  results.csv, balance.csv, run.log  (committed)
results/combo/            panelC, pairwise, calibration      (committed)
figures/                  the four PNGs                      (committed)
```

## Do combinations of attributes add?

Summing the one-at-a-time swap effects into a single predicted pull per
decision, the observed outcome tracks that prediction with slope **1.028**
[1.020, 1.035] on choice and **1.010** [0.984, 1.035] on time, and **11 of 12
pairwise interactions are indistinguishable from zero**. Combinations need no
new parameters. See `combinations.py`.

## Running it

```bash
pip install -r requirements.txt
python figures.py                 # figures 1-2 from the committed results
python figures_combinations.py    # figures 3-4, likewise
python estimate.py                # refits from the raw data; ~2 min
python combinations.py            # needs estimate.py's output first
```

`figures.py` needs nothing but this repository. `estimate.py` needs the
MyGoodness export in `data/` as `base.parquet` and `latency.parquet`; that data
is not redistributed here.

## Status

Exploratory, not pre-registered. All intervals are visitor-clustered (CR1) at
95%. The estimates are marginal, one attribute at a time; interactions between
attributes are not estimated here.
