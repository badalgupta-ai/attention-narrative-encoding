"""Download the English Le Petit Prince scans (OpenNeuro ds003643) and reduce
each one to region time series, deleting the large file afterwards.

Regions, following the paper as closely as public files allow:
- 114 cortical regions: Yeo et al. (2011) 17-network solution split into
  spatially contiguous components (CBIG release).
- 8 subcortical regions: left/right hippocampus, amygdala, striatum
  (caudate + putamen + accumbens) and thalamus from Harvard-Oxford
  (TemplateFlow copy). The paper used Brainnetome's 8 subcortical groups,
  which cover the same structures.
A 4 mm copy of every brain voxel is also kept, so another atlas (Shen-268, for
the attention model) can be applied later without downloading again.
"""
from __future__ import annotations

import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

S3 = "https://s3.amazonaws.com/openneuro.org/ds003643"
TR = 2.0
YEO_BASE = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/"
            "Yeo2011_fcMRI_clustering/1000subjects_reference/Yeo_JNeurophysiol11_SplitLabels/")
YEO_NII = YEO_BASE + "MNI152/Yeo2011_17Networks_N1000.split_components.FSL_MNI152_2mm.nii.gz"
YEO_CSV = YEO_BASE + "Yeo2011_17networks_N1000.split_components.glossary.csv"
HO_NII = "https://s3.amazonaws.com/templateflow/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_res-02_atlas-HOSPA_desc-th25_dseg.nii.gz"
HO_GROUPS = {  # name -> Harvard-Oxford label indices (TemplateFlow HOSPA table)
    "LH_Hippocampus": [9], "RH_Hippocampus": [19],
    "LH_Amygdala": [10], "RH_Amygdala": [20],
    "LH_Striatum": [5, 6, 11], "RH_Striatum": [16, 17, 21],
    "LH_Thalamus": [4], "RH_Thalamus": [15],
}
# Paper's network families (Yeo-17 networks grouped)
FAMILY = {"VisCent": "Visual", "VisPeri": "Visual", "SomMotA": "Somatomotor", "SomMotB": "Somatomotor",
          "DorsAttnA": "Dorsal Attention", "DorsAttnB": "Dorsal Attention",
          "SalVentAttnA": "Salience/Ventral Attention", "SalVentAttnB": "Salience/Ventral Attention",
          "LimbicA": "Limbic", "LimbicB": "Limbic", "ContA": "Control", "ContB": "Control", "ContC": "Control",
          "DefaultA": "Default/Temporal-Parietal", "DefaultB": "Default/Temporal-Parietal",
          "DefaultC": "Default/Temporal-Parietal", "TempPar": "Default/Temporal-Parietal"}


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def list_keys(prefix: str) -> list[str]:
    q = f"https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=ds003643/{prefix}"
    xml = urllib.request.urlopen(q, timeout=120).read().decode()
    return [k[len("ds003643/"):] for k in re.findall(r"<Key>([^<]+)</Key>", xml)]


def english_subjects() -> pd.DataFrame:
    raw = urllib.request.urlopen(S3 + "/participants.tsv", timeout=120).read().decode("utf-8-sig")
    df = pd.read_csv(io.StringIO(raw), sep="\t")
    return df[df.participant_id.str.startswith("sub-EN")].reset_index(drop=True)


def bold_keys(sub: str) -> list[str]:
    keys = [k for k in list_keys(f"derivatives/{sub}/func/") if k.endswith("desc-preproc_bold.nii.gz")]
    run = lambda k: int(re.search(r"run-(\d+)", k).group(1))
    return sorted(keys, key=run)  # 9 runs = sections 1..9 in order


# ------------------------------------------------------------------- atlases
def load_atlases(cache: Path):
    """Region labels and names: 114 Yeo cortical + 8 subcortical."""
    import nibabel as nib

    yeo_img = nib.load(fetch(YEO_NII, cache / "yeo114.nii.gz"))
    gloss = pd.read_csv(fetch(YEO_CSV, cache / "yeo114.csv"))
    ho_img = nib.load(fetch(HO_NII, cache / "hospa.nii.gz"))
    return yeo_img, gloss, ho_img


def region_table(gloss: pd.DataFrame) -> pd.DataFrame:
    """One row per region (122), with Yeo-17 network and the paper's family."""
    names = gloss["Label Name"].astype(str).tolist()
    rows = []
    for n in names[1:115]:  # row i = atlas label i; row 0 is NONE
        net = n.split("_")[2]  # 17Networks_LH_VisCent_Striate -> VisCent
        rows.append({"name": n.replace("17Networks_", ""), "network17": net, "family": FAMILY.get(net, "Other")})
    for g in HO_GROUPS:
        rows.append({"name": g, "network17": "Subcortical", "family": "Subcortical"})
    return pd.DataFrame(rows)


def _labels_on_grid(atlas_img, ref_img):
    from nilearn.image import resample_to_img
    import nibabel as nib

    ref3d = nib.Nifti1Image(np.zeros(ref_img.shape[:3], np.int8), ref_img.affine)
    lab = resample_to_img(atlas_img, ref3d, interpolation="nearest", force_resample=True, copy_header=True)
    return np.asarray(lab.dataobj).astype(int)


class Reducer:
    """Turns a 4D scan into (T, 122) region means and a 4 mm voxel copy."""

    def __init__(self, cache: Path):
        self.yeo, self.gloss, self.ho = load_atlases(cache)
        self.grid = None

    def _prepare(self, img):
        key = (img.shape[:3], img.affine.round(3).tobytes())
        if self.grid == key:
            return
        yeo = _labels_on_grid(self.yeo, img).ravel()
        ho = _labels_on_grid(self.ho, img).ravel()
        labels = np.where((yeo >= 1) & (yeo <= 114), yeo, 0)  # atlas label i = region i
        for j, idx in enumerate(HO_GROUPS.values()):
            labels[np.isin(ho, idx) & (labels == 0)] = 115 + j
        self.labels = labels
        self.grid = key

    def reduce(self, path: Path):
        import nibabel as nib

        img = nib.load(path)
        self._prepare(img)
        data = np.asarray(img.dataobj, dtype=np.float32)
        T = data.shape[3]
        flat = data.reshape(-1, T)
        good = flat.std(axis=1) > 0
        ts = np.zeros((T, 122), np.float32)
        for r in range(1, 123):
            m = (self.labels == r) & good
            if m.any():
                ts[:, r - 1] = flat[m].mean(axis=0)
        # 4 mm copy (2x2x2 block average) of brain voxels
        x, y, z = (s // 2 * 2 for s in data.shape[:3])
        d4 = data[:x, :y, :z].reshape(x // 2, 2, y // 2, 2, z // 2, 2, T).mean(axis=(1, 3, 5))
        aff4 = img.affine.copy()
        aff4[:3, :3] *= 2
        aff4[:3, 3] += img.affine[:3, :3] @ np.array([0.5, 0.5, 0.5])
        mask4 = d4.std(axis=3) > 0
        return ts, d4[mask4].astype(np.float16), mask4, aff4


def process_subject(sub: str, red: Reducer, out: Path, tmp: Path) -> dict:
    """Download, reduce and delete one subject's 9 runs. Idempotent."""
    done = out / f"{sub}.npz"
    if done.exists():
        return {"sub": sub, "status": "cached"}
    keys = bold_keys(sub)
    if len(keys) != 9:
        return {"sub": sub, "status": f"skipped: {len(keys)} runs"}
    ts_list, vox, masks = [], [], []
    for i, k in enumerate(keys):
        f = fetch(f"{S3}/{k}", tmp / Path(k).name)
        ts, v, mask4, aff4 = red.reduce(f)
        f.unlink()
        ts_list.append(ts)
        vox.append(v)
        masks.append(mask4)
    common = np.logical_and.reduce(masks)
    vox = [_restrict(v_, m, common) for v_, m in zip(vox, masks)]
    np.savez_compressed(done, **{f"roi_s{i+1}": t for i, t in enumerate(ts_list)},
                        **{f"vox_s{i+1}": v for i, v in enumerate(vox)}, mask4=common, aff4=aff4)
    return {"sub": sub, "status": "ok", "trs": [t.shape[0] for t in ts_list]}


def _restrict(v: np.ndarray, mask: np.ndarray, common: np.ndarray) -> np.ndarray:
    """Voxel rows (in `mask` order) restricted to the common mask, transposed to (T, V)."""
    keep = common[mask]
    return v[keep].T


def words() -> pd.DataFrame:
    raw = urllib.request.urlopen(S3 + "/annotation/EN/lppEN_word_information.csv", timeout=120).read().decode()
    df = pd.read_csv(io.StringIO(raw), keep_default_na=False)  # keep words like "NA" as text
    return df[["word", "onset", "offset", "section"]]
