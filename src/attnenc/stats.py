"""Statistics used in the paper: FDR, Spearman with a label-permutation test,
the high/low-level proportion metric and the per-network mixed models."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def fdr_bh(p, q=0.05):
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    sig = np.zeros(len(p), bool)
    if not ok.any():
        return sig
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    s = np.zeros(len(pv), bool)
    s[order] = ranked <= q
    sig[ok] = s
    return sig


def spearman_perm(x, y, n_perm=1000, rng=None):
    """Spearman rho and two-tailed permutation p (shuffling participant labels)."""
    rng = rng or np.random.default_rng(1234)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    rho = stats.spearmanr(x, y).statistic
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    p = (1 + (np.abs(null) >= abs(rho)).sum()) / (n_perm + 1)
    return float(rho), float(p)


def proportions(enc_hi, enc_lo):
    """W_hi = hi+ / (hi+ + lo+), W_lo = lo+ / (hi+ + lo+); '+' = clipped at 0.
    NaN where both are <= 0."""
    hi, lo = np.clip(enc_hi, 0, None), np.clip(enc_lo, 0, None)
    tot = hi + lo
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, hi / tot, np.nan), np.where(tot > 0, lo / tot, np.nan)


def network_mixed(values: np.ndarray, attention: np.ndarray, regions: pd.DataFrame,
                  family_col="family", standardize_attention=False) -> pd.DataFrame:
    """Per family: value ~ attention + (1 + attention | region), as in the paper.

    values: (subjects, regions); attention: (subjects,).
    """
    import statsmodels.formula.api as smf

    a = (attention - attention.mean()) / attention.std() if standardize_attention else attention
    rows = []
    for fam, idx in regions.groupby(family_col).groups.items():
        idx = list(idx)
        df = pd.DataFrame({
            "value": values[:, idx].ravel(),
            "attention": np.repeat(a, len(idx)),
            "roi": np.tile(idx, len(a)),
        }).dropna()
        try:
            with warnings.catch_warnings():  # convergence is reported in the table instead
                warnings.simplefilter("ignore")
                fit = smf.mixedlm("value ~ attention", df, groups=df["roi"], re_formula="~attention").fit(
                method=["lbfgs", "powell"], reml=True)
            b, se = fit.params["attention"], fit.bse["attention"]
            z, p = fit.tvalues["attention"], fit.pvalues["attention"]
            lo, hi = fit.conf_int().loc["attention"]
            rows.append({"family": fam, "b": b, "se": se, "z": z, "p": p, "ci_low": lo, "ci_high": hi,
                         "n_rois": len(idx), "converged": bool(fit.converged)})
        except Exception as e:  # report, don't hide, a model that fails
            rows.append({"family": fam, "error": repr(e), "n_rois": len(idx)})
    return pd.DataFrame(rows)
