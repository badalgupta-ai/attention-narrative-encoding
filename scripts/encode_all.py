"""Fit the encoding models for every reduced listener (resumable).

Feature spaces (each: z-score, 32 PCs fit on sections 1-6):
  L8     GPT-2 layer 8 (the paper's main model)
  L1     GPT-2 layer 1 (low-level)
  L8u    layer 8 residualized on the layer-1 PCs (high-level, unique)
For each space and region: held-out r on sections 7-9 and 1,000
phase-randomized null correlations.

Usage: python scripts/encode_all.py <cache> [--delays 2] [--tag main] [--perm 1000]
Writes <cache>/encoding_<tag>/sub-*.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnenc.encoding import FeatureSpace, encode_subject, null_r  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cache", type=Path)
ap.add_argument("--delays", type=int, nargs="+", default=[2])
ap.add_argument("--tag", default="main")
ap.add_argument("--perm", type=int, default=1000)
a = ap.parse_args()

fz = np.load(a.cache / "features_tr.npz")
sec = range(1, 10)
L1 = FeatureSpace({s: fz[f"L1_s{s}"] for s in sec})
spaces = {
    "L8": FeatureSpace({s: fz[f"L8_s{s}"] for s in sec}),
    "L1": L1,
    "L8u": FeatureSpace({s: fz[f"L8_s{s}"] for s in sec}, residualize_on=L1),
}
out = a.cache / f"encoding_{a.tag}"
out.mkdir(exist_ok=True)
for f in sorted((a.cache / "subjects").glob("sub-*.npz")):
    dst = out / f.name
    if dst.exists():
        continue
    d = np.load(f)
    Y = {s: d[f"roi_s{s}"].astype(np.float64) for s in sec}
    rng = np.random.default_rng(1234 + int(f.stem[-3:]))
    res = {}
    for name, sp in spaces.items():
        r, P, Yte = encode_subject(sp, Y, delays=tuple(a.delays))
        res[f"r_{name}"] = r.astype(np.float32)
        res[f"null_{name}"] = null_r(P, Yte, a.perm, rng).astype(np.float32)
    np.savez_compressed(dst, **res)
    print(f.stem, "L8 max r %.3f median %.3f" % (res["r_L8"].max(), np.median(res["r_L8"])), flush=True)
