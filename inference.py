"""Cluster-robust OLS, visitor fixed effects, and sum-to-zero level effects.

Three functions, in the order they compose:

    cluster_ols   OLS with CR1 visitor-clustered standard errors
    fe_fit        the same, after demeaning every variable within visitor
    sum_to_zero   turn a drop-one fit into a vector of effects that sums to zero,
                  carrying the covariance through so the intervals stay right

Nothing here is specific to this dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_ols(y, X, clusters, names=None, return_vcov=False):
    """OLS with CR1 cluster-robust standard errors.

    y        (n,)    outcome
    X        (n, k)  design matrix, INCLUDING an intercept column
    clusters (n,)    group labels; the SEs allow arbitrary correlation inside a group

    Plain numpy rather than statsmodels: the formula API builds dense design
    matrices that do not fit comfortably at 2.5M rows.

    The CR1 small-sample correction is (G / (G - 1)) * ((n - 1) / (n - k)), the
    same one Stata applies with `vce(cluster)`.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, clusters = y[ok], X[ok], np.asarray(clusters)[ok]
    n, k = X.shape
    if n == 0:
        raise ValueError("cluster_ols: no finite rows after dropping NaN")

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # meat = sum over clusters g of (X_g' u_g)(X_g' u_g)'
    codes, _ = pd.factorize(clusters, sort=False)
    g = int(codes.max()) + 1
    acc = np.zeros((g, k))
    np.add.at(acc, codes, X * resid[:, None])
    meat = acc.T @ acc

    dof = (g / (g - 1)) * ((n - 1) / (n - k)) if g > 1 else 1.0
    V = XtX_inv @ meat @ XtX_inv * dof
    se = np.sqrt(np.clip(np.diag(V), 0, None))

    out = pd.DataFrame({
        "term": names if names is not None else [f"x{i}" for i in range(k)],
        "estimate": beta,
        "se": se,
        "ci_low": beta - 1.96 * se,
        "ci_high": beta + 1.96 * se,
        "n_obs": n,
        "n_clusters": g,
    })
    return (out, V) if return_vcov else out


def fe_fit(g, ycol, xcols, cluster="visitorId", return_vcov=False):
    """Visitor fixed effects by within-person demeaning, visitor-clustered.

    Subtracting each person's own mean from every variable absorbs anything
    fixed about that person -- how generous they are, how fast they read, what
    device they are on -- so each coefficient is identified by how that person's
    own answer moves across their own decisions.

    The model is linear in y, so with a 0/1 outcome this is a linear probability
    model and the coefficients are already in probability units.
    """
    dm = {c: (g[c] - g.groupby(cluster)[c].transform("mean")).to_numpy(float)
          for c in [ycol] + xcols}
    X = np.column_stack([np.ones(len(g))] + [dm[c] for c in xcols])
    out = cluster_ols(dm[ycol], X, g[cluster].to_numpy(), ["const"] + xcols,
                      return_vcov=return_vcov)
    if return_vcov:
        tab, V = out
        return tab.set_index("term"), V
    return out.set_index("term")


def sum_to_zero(b, V, n_levels, first_col=1):
    """Recover a sum-to-zero vector of level effects from a drop-one fit.

    The swap regressors satisfy sum_L x_L = 0 on every row, so the full set is
    rank deficient and one level has to be dropped to fit. Dropping it silently
    makes every number a contrast with that level. Re-centring puts them back on
    a common footing: each effect is then read against the AVERAGE level of the
    same attribute.

    With k levels and fitted coefficients (const, b_1 .. b_{k-1}), the centred
    effects are a linear map C @ b, so the covariance is C @ V @ C' exactly --
    the intervals are carried through rather than recomputed or approximated.

    b          fitted coefficient vector, const first
    V          its cluster-robust covariance matrix
    n_levels   k, the number of levels including the dropped one
    first_col  index of b_1 in b (1 when the intercept is the only thing before it)

    Returns (estimates, standard errors), each of length k.
    """
    k = n_levels
    C = np.zeros((k, len(b)))
    for i in range(k - 1):
        C[i, first_col + i] = 1.0           # the k-1 fitted levels, in order
    C[:, first_col:first_col + k - 1] -= 1.0 / k   # ...then centre all k on their mean
    est = C @ np.asarray(b, float)
    se = np.sqrt(np.clip(np.diag(C @ V @ C.T), 0, None))
    return est, se
