"""Encoding models as specified in Gao, Leong & Rosenberg (2026).

- Predictors: 768-d GPT-2 embeddings per TR, z-scored and reduced to 32
  principal components (fit on training data only).
- Hemodynamic lag: brain at TR t+2 is predicted from the story at TR t
  (a fixed 4 s shift). `delays` allows a multi-delay (FIR) design instead,
  used only for the robustness check.
- Ridge regression; the penalty is chosen per region by nested 5-fold
  cross-validation over a log-spaced grid from 1e-1 to 1e8.
- Train on sections 1-6, test on sections 7-9; score = Pearson r between
  predicted and observed held-out BOLD.
"""
from __future__ import annotations

import numpy as np

ALPHAS = np.logspace(-1, 8, 10)


def zscore(x, axis=0):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(axis=axis, keepdims=True)
    sd[sd == 0] = 1
    return (x - x.mean(axis=axis, keepdims=True)) / sd


def pca_fit(X: np.ndarray, k: int = 32):
    mu = X.mean(0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, vt[:k].T


def lagged_pairs(X_by_sec: dict, Y_by_sec: dict, sections, delays=(2,)):
    """Stack sections; within each section, pair predictors at t-d with brain at t.
    Rows before the longest delay are dropped (no wrap across sections)."""
    xs, ys = [], []
    dmax = max(delays)
    for s in sections:
        X, Y = X_by_sec[s], Y_by_sec[s]
        T = min(len(X), len(Y))
        blocks = [X[dmax - d:T - d] for d in delays]
        xs.append(np.hstack(blocks))
        ys.append(Y[dmax:T])
    return np.vstack(xs), np.vstack(ys)


class RidgeCV:
    """Ridge for many targets; per-target alpha from k-fold CV on training rows."""

    def __init__(self, alphas=ALPHAS, folds: int = 5):
        self.alphas, self.folds = alphas, folds

    @staticmethod
    def _svd(X, Y):
        u, s, vt = np.linalg.svd(X, full_matrices=False)
        return vt.T, s, u.T @ Y

    @staticmethod
    def _pred(Xte, v, s, uty, a):
        return (Xte @ v) @ ((s / (s ** 2 + a))[:, None] * uty)

    def fit(self, X, Y):
        n = len(X)
        edges = np.linspace(0, n, self.folds + 1).astype(int)  # contiguous folds (time series)
        score = np.zeros((len(self.alphas), Y.shape[1]))
        for f in range(self.folds):
            te = np.arange(edges[f], edges[f + 1])
            tr = np.setdiff1d(np.arange(n), te)
            v, s, uty = self._svd(X[tr], Y[tr])
            for i, a in enumerate(self.alphas):
                p = self._pred(X[te], v, s, uty, a)
                score[i] += corr_cols(Y[te], p)
        self.alpha_ = self.alphas[np.nanargmax(score, axis=0)]
        self.v, self.s, self.uty = self._svd(X, Y)
        return self

    def predict(self, X):
        out = np.empty((len(X), self.uty.shape[1]))
        for a in np.unique(self.alpha_):
            c = self.alpha_ == a
            out[:, c] = self._pred(X, self.v, self.s, self.uty[:, c], a)
        return out


def corr_cols(a, b):
    a, b = zscore(a), zscore(b)
    return (a * b).mean(0)


class FeatureSpace:
    """Fixed predictor transform (z-score + PCA on training sections) for one
    feature set. The story is the same for every listener, so this is fit once."""

    def __init__(self, X_by_sec: dict, train=range(1, 7), k: int = 32, residualize_on: "FeatureSpace|None" = None):
        Xtr = np.vstack([X_by_sec[s] for s in train])
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0)
        self.sd[self.sd == 0] = 1
        Z = {s: (X - self.mu) / self.sd for s, X in X_by_sec.items()}
        if residualize_on is not None:
            # keep only what layer-8 carries beyond the low-level PCs (OLS on train)
            L = residualize_on.transformed
            Ltr = np.vstack([L[s] for s in train])
            Ztr = np.vstack([Z[s] for s in train])
            B, *_ = np.linalg.lstsq(np.c_[np.ones(len(Ltr)), Ltr], Ztr, rcond=None)
            Z = {s: Z[s] - np.c_[np.ones(len(L[s])), L[s]] @ B for s in Z}
        Ztr = np.vstack([Z[s] for s in train])
        self.pmu, self.comp = pca_fit(Ztr, k)
        self.transformed = {s: (Z[s] - self.pmu) @ self.comp for s in Z}


def encode_subject(space: FeatureSpace, Y_by_sec: dict, train=range(1, 7), test=range(7, 10),
                   delays=(2,)):
    """Held-out r per region, plus the prediction and observed test data (for the null)."""
    Yz = {s: zscore(Y) for s, Y in Y_by_sec.items()}
    Xtr, Ytr = lagged_pairs(space.transformed, Yz, train, delays)
    Xte, Yte = lagged_pairs(space.transformed, Yz, test, delays)
    m = RidgeCV().fit(Xtr, Ytr)
    P = m.predict(Xte)
    return corr_cols(Yte, P), P, Yte


def phase_randomize(Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same power spectrum, random phases (independently per column)."""
    T = len(Y)
    F = np.fft.rfft(Y, axis=0)
    ph = rng.uniform(0, 2 * np.pi, F.shape)
    ph[0] = 0
    if T % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * (np.angle(F) + ph)), n=T, axis=0)


def null_r(P: np.ndarray, Yte: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """(n_perm, regions) correlations of the prediction with phase-randomized data."""
    Pz = zscore(P)
    out = np.empty((n_perm, P.shape[1]))
    for i in range(n_perm):
        out[i] = (Pz * zscore(phase_randomize(Yte, rng))).mean(0)
    return out
