"""saCPM attention score per listener, from story-listening data in sections 1-6.

Usage: python scripts/attention_scores.py <cache>
Writes <cache>/attention.csv.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnenc.attention import load_masks, node_timeseries, sacpm_score  # noqa: E402

cache = Path(sys.argv[1])
shen = nib.load(cache / "atlas/shen268_2mm.nii.gz")
hi, lo, iu = load_masks(cache)
rows = []
for f in sorted((cache / "subjects").glob("sub-*.npz")):
    d = np.load(f)
    mask4 = d["mask4"].astype(bool)
    grid = nib.Nifti1Image(mask4.astype(np.uint8), d["aff4"])
    lab = np.asarray(resample_to_img(shen, grid, interpolation="nearest",
                                     force_resample=True, copy_header=True).dataobj).astype(int)[mask4]
    ts = []
    for s in range(1, 7):
        x = node_timeseries(d[f"vox_s{s}"].astype(np.float32), lab)
        ts.append((x - x.mean(0)) / x.std(0))  # z-score within section, then concatenate
    row = {"subject": f.stem, "n_trs": sum(len(t) for t in ts)}
    row.update(sacpm_score(np.vstack(ts), hi, lo, iu))
    rows.append(row)
pd.DataFrame(rows).to_csv(cache / "attention.csv", index=False)
print(pd.DataFrame(rows).describe().round(4).to_string())
