"""Extra checks: specificity beyond whole-brain encoding, FIR robustness, comprehension.

Usage: python scripts/checks.py <cache> <resultsdir>
Needs analyze.py's outputs and, for the FIR check, encode_all.py --tag fir.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnenc.stats import fdr_bh, spearman_perm  # noqa: E402

cache, res = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(1234)
regions = pd.read_csv(cache / "regions.csv")
subj = pd.read_csv(res / "subjects.csv")
att = subj.attention.to_numpy()
R8 = np.load(res / "per_subject_region.npz")["r_L8"]
whole = R8.mean(1)  # each listener's mean encoding over all 122 regions


def partial_spearman(x, y, z, n_perm=1000):
    """Rank-based partial correlation of x and y controlling z, permutation p."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    resid = lambda v: v - np.polyval(np.polyfit(rz, v, 1), rz)  # noqa: E731
    ex, ey = resid(rx), resid(ry)
    r = np.corrcoef(ex, ey)[0, 1]
    null = np.array([np.corrcoef(rng.permutation(ex), ey)[0, 1] for _ in range(n_perm)])
    return float(r), float((1 + (np.abs(null) >= abs(r)).sum()) / (n_perm + 1))


out = {"attention_vs_whole_brain_encoding": spearman_perm(att, whole, 1000, rng)}

rows = [(net, *partial_spearman(att, R8[:, list(idx)].mean(1), whole))
        for net, idx in regions.groupby("network17").groups.items()]
pc = pd.DataFrame(rows, columns=["network17", "partial_rho", "p"])
pc["sig_fdr"] = fdr_bh(pc.p)
pc.to_csv(res / "network_attention_partial_global.csv", index=False)

q = subj.quiz.to_numpy()
ok = ~np.isnan(q)
out["n_quiz"] = int(ok.sum())
out["quiz_vs_attention"] = spearman_perm(att[ok], q[ok], 1000, rng)
out["quiz_vs_attention_partial_whole_brain"] = partial_spearman(att[ok], q[ok], whole[ok])
out["quiz_vs_whole_brain_partial_attention"] = partial_spearman(whole[ok], q[ok], att[ok])

fir_dir = cache / "encoding_fir"
if fir_dir.exists():
    Rf = np.stack([np.load(fir_dir / f"{s}.npz")["r_L8"] for s in subj.subject])
    fr = [(net, *spearman_perm(att, Rf[:, list(idx)].mean(1), 1000, rng))
          for net, idx in regions.groupby("network17").groups.items()]
    fir = pd.DataFrame(fr, columns=["network17", "rho_fir", "p"])
    fir["sig_fdr"] = fdr_bh(fir.p)
    fir.to_csv(res / "network_attention_fir.csv", index=False)
    preg = [spearman_perm(att, Rf[:, j], 1000, rng)[1] for j in range(Rf.shape[1])]
    out["fir"] = {"median_r_fir": float(np.median(Rf)), "median_r_2tr": float(np.median(R8)),
                  "sig_attention_regions": int(fdr_bh(preg).sum()), "sig_networks": int(fir.sig_fdr.sum())}

(res / "checks.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
print(pc.round(3).to_string())
