# What pulls people off the life-saving choice

Code for two figures from the MyGoodness decision-time project
(Prathmesh Soni and Erez Yoeli, MIT).

MyGoodness shows a visitor two charitable options side by side; one saves more
lives. Both carry randomised attributes. This estimates, for each attribute
level, what happens when that level is moved onto the option that saves fewer
lives: how much less often people take the life-saving option, and how much
longer they take.

**Within every attribute, whatever slows people down is what costs lives.**

| Put this on the option that saves fewer lives | Choice, per 100 | Time |
|---|---:|---:|
| a child | −11.7 | +0.59s |
| a relative of theirs | −10.4 | +1.10s |
| medical care | −4.6 | +0.24s |
| clean water | −2.0 | +0.13s |
| an unfamiliar charity | −1.7 | +0.17s |
| a woman | −1.5 | +0.13s |
| a charity they would recognise | −0.7 | +0.10s |
| an adult | −0.3 | −0.03s *(n.s. on time)* |
| nutrition | +2.2 | −0.12s |
| no charity named | +2.4 | −0.27s |
| assault support | +4.4 | −0.24s |
| a named individual | +10.4 | −0.83s |
| an older person | +12.0 | −0.54s |

Each effect is against the average level of the same attribute. Within-attribute
correlation between the two outcomes: sex −1.000, age −0.998, cause −0.997,
branding −0.996, kinship −0.981.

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

Both arms are the same pair of levels with the sides exchanged, which is what
makes this causal. The `k` regressors sum to zero on every row, so one is
dropped to fit and the vector is recentred to sum to zero with the covariance
carried through the contrast matrix (`inference.sum_to_zero`); each coefficient
then reads against the average level of its own attribute.

Asking instead whether the attribute is *present on the worse option* would not
be causal here: a relative, a cash payout and a named individual are on the
worse option 100% of the time, and `far` only 9.9% of the time.

`estimands.balance` runs before every exchange and writes `results/balance.csv`.
13 of 14 level pairs pass; **location** fails (P = .0991, stakes SMD 1.23) and is
excluded from the figures, kept only as a stratified diagnostic.

Two blocks are not exchanges. **Kinship** (a relative, a cash payout, a named
individual) is always on the worse option, so the three are compared with each
other at one life. **Stakes** is a per-10x slope on each side.

## Frame

One row per decision, LEFT card (the export is two mirrored rows per trial).
Filters: answered -> lives differ -> decision time in [2, 300]s. **2,516,817
decisions by 256,044 people**; base rate 0.782; median time 14s. The "nothing
hidden" filter is deliberately not applied: it would cost a fifth of the data,
hiding is randomised (P = 0.199 within every estimation sample), and refitting
without it moves nothing by more than 0.3 per 100.

## Running it

```bash
pip install -r requirements.txt
python figures.py     # redraws both PNGs from results/ ; needs only this repo
python estimate.py    # refits from data/{base,latency}.parquet ; ~2 min
```

```
inference.py   cluster-robust OLS, visitor fixed effects, sum-to-zero contrasts
frame.py       loading, filter cascade, worse/better relabelling
estimands.py   the balance check and the estimands
estimate.py    entry point -> results/
figures.py     entry point -> figures/
```

The MyGoodness export is not redistributed here.

## Status

Exploratory, not pre-registered. All intervals visitor-clustered (CR1) at 95%.
These are marginal effects, one attribute at a time; interactions between
attributes are estimated elsewhere.
