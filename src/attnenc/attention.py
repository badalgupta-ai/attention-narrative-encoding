"""Sustained attention scores from Rosenberg et al.'s (2016) connectome-based
predictive model (saCPM), applied to each listener's story-listening data.

The masks (`saCPM.mat`, from github.com/monicadrosenberg/Rosenberg_PNAS2020)
mark edges between the 268 Shen et al. (2013) regions whose connectivity
predicted better (high-attention) or worse (low-attention) performance on the
gradual-onset continuous performance task in an independent sample.
Score = mean connectivity over high-attention edges minus mean over
low-attention edges, as the paper describes.

Note: the paper applied a 122-region version of this model (following Song et
al., 2021) that is not public; here the original 268-region model is used.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MASK_URL = "https://raw.githubusercontent.com/monicadrosenberg/Rosenberg_PNAS2020/master/saCPM.mat"
SHEN_URL = "https://neurovault.org/media/images/8423/shen_2mm_268_parcellation.nii.gz"


def load_masks(cache: Path):
    from scipy.io import loadmat

    f = cache / "saCPM.mat"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(urllib.request.urlopen(MASK_URL, timeout=120).read())
    m = loadmat(f)
    hi, lo = m["high_attention_mask"].astype(bool), m["low_attention_mask"].astype(bool)
    iu = np.triu_indices(268, 1)
    return hi | hi.T, lo | lo.T, iu


def node_timeseries(vox: np.ndarray, node_of_voxel: np.ndarray, n_nodes: int = 268) -> np.ndarray:
    """(T, V) voxels -> (T, 268) node means; nodes with no voxels are NaN."""
    T = vox.shape[0]
    out = np.full((T, n_nodes), np.nan)
    for n in range(1, n_nodes + 1):
        m = node_of_voxel == n
        if m.any():
            out[:, n - 1] = vox[:, m].mean(axis=1)
    return out


def sacpm_score(ts: np.ndarray, hi: np.ndarray, lo: np.ndarray, iu) -> dict:
    """Fisher-z connectivity, then mean over each mask's edges (upper triangle).
    Edges that touch a missing node are left out."""
    with np.errstate(invalid="ignore"):
        r = np.corrcoef(ts.T)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    e = z[iu]
    h, l_ = hi[iu], lo[iu]
    ok = ~np.isnan(e)
    pos, neg = np.nanmean(e[h & ok]), np.nanmean(e[l_ & ok])
    return {"attention": pos - neg, "high_strength": pos, "low_strength": neg,
            "n_high_edges": int((h & ok).sum()), "n_low_edges": int((l_ & ok).sum())}
