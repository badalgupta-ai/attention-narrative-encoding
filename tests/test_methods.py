"""Tests on synthetic data where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from attnenc.attention import sacpm_score
from attnenc.encoding import (FeatureSpace, RidgeCV, corr_cols, encode_subject, lagged_pairs,
                              null_r, phase_randomize)
from attnenc.features import pool_per_tr
from attnenc.stats import fdr_bh, network_mixed, proportions, spearman_perm


def story(rng, T=120, D=50, n_sec=9):
    return {s: rng.standard_normal((T, D)) for s in range(1, n_sec + 1)}


def brain_from(X_by_sec, rng, w, lag=2, noise=1.0):
    Y = {}
    for s, X in X_by_sec.items():
        sig = np.zeros((len(X), w.shape[1]))
        sig[lag:] = X[:-lag] @ w
        Y[s] = sig + noise * rng.standard_normal(sig.shape)
    return Y


def test_ridge_matches_closed_form():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((100, 8)), rng.standard_normal((100, 3))
    m = RidgeCV(alphas=np.array([3.0])).fit(X, Y)
    w = np.linalg.solve(X.T @ X + 3 * np.eye(8), X.T @ Y)
    assert np.allclose(m.predict(X), X @ w)


def test_lag_pairs_no_wrap():
    X = {1: np.arange(6.0)[:, None]}
    Y = {1: np.arange(6.0)[:, None] * 10}
    Xs, Ys = lagged_pairs(X, Y, [1], delays=(2,))
    assert Xs[:, 0].tolist() == [0, 1, 2, 3] and Ys[:, 0].tolist() == [20, 30, 40, 50]


def test_encoding_recovers_signal_and_rejects_noise():
    rng = np.random.default_rng(1)
    X = story(rng)
    w = np.zeros((50, 4))
    w[:, :2] = rng.standard_normal((50, 2)) / 7  # regions 0-1 driven, 2-3 pure noise
    Y = brain_from(X, rng, w)
    space = FeatureSpace(X, k=32)
    r, P, Yte = encode_subject(space, Y)
    assert r[:2].min() > 0.3 and np.abs(r[2:]).max() < 0.15
    null = null_r(P, Yte, 200, rng)
    p = (1 + (null >= r).sum(0)) / 201
    assert p[:2].max() < 0.01 and p[2:].min() > 0.01


def test_phase_randomize_keeps_spectrum():
    rng = np.random.default_rng(2)
    y = np.cumsum(rng.standard_normal((256, 2)), axis=0)
    z = phase_randomize(y, rng)
    assert np.allclose(np.abs(np.fft.rfft(y, axis=0)), np.abs(np.fft.rfft(z, axis=0)))


def test_residualized_space_is_orthogonal_to_low_level():
    rng = np.random.default_rng(3)
    low = story(rng, D=40)
    high = {s: low[s] @ rng.standard_normal((40, 60)) + rng.standard_normal((120, 60)) for s in low}
    lo = FeatureSpace(low, k=32)
    hi = FeatureSpace(high, k=32, residualize_on=lo)
    A = np.vstack([lo.transformed[s] for s in range(1, 7)])
    B = np.vstack([hi.transformed[s] for s in range(1, 7)])
    Az = (A - A.mean(0)) / A.std(0)
    Bz = (B - B.mean(0)) / B.std(0)
    assert np.abs(Az.T @ Bz / len(A)).max() < 1e-6  # every low PC vs every high PC


def test_pool_per_tr():
    words = pd.DataFrame({"onset": [0.1, 1.9, 2.5, 7.0], "section": [1, 1, 1, 1]})
    states = np.array([[1.0], [3.0], [5.0], [7.0]])
    out = pool_per_tr(states, np.arange(4), words, {1: 4})
    assert out[1][:, 0].tolist() == [2.0, 5.0, 0.0, 7.0]


def test_sacpm_score_sign():
    rng = np.random.default_rng(4)
    n = 268
    hi = np.zeros((n, n), bool); hi[0, 1] = hi[1, 0] = True
    lo = np.zeros((n, n), bool); lo[2, 3] = lo[3, 2] = True
    base = rng.standard_normal((300, n))
    base[:, 1] = base[:, 0] + 0.3 * rng.standard_normal(300)  # strong high-attention edge
    s = sacpm_score(base, hi, lo, np.triu_indices(n, 1))
    assert s["attention"] > 1


def test_proportions():
    whi, wlo = proportions(np.array([0.2, -0.1, -0.1]), np.array([0.2, 0.3, -0.2]))
    assert whi[0] == 0.5 and whi[1] == 0 and wlo[1] == 1 and np.isnan(whi[2])


def test_fdr_and_spearman_null():
    assert fdr_bh([0.001, 0.01, 0.04, 0.5, 0.9]).tolist() == [True, True, False, False, False]
    rng = np.random.default_rng(5)
    rho, p = spearman_perm(rng.standard_normal(49), rng.standard_normal(49), 500, rng)
    assert p > 0.01


def test_mixed_model_finds_planted_slope_only():
    rng = np.random.default_rng(6)
    n, R = 49, 10
    att = rng.standard_normal(n)
    regions = pd.DataFrame({"family": ["A"] * 5 + ["B"] * 5})
    vals = rng.normal(0, 1, (n, R))
    vals[:, :5] += 0.5 * att[:, None]
    res = network_mixed(vals, att, regions).set_index("family")
    assert res.loc["A", "p"] < 0.001 and res.loc["B", "p"] > 0.01
