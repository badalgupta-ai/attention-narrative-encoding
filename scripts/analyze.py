"""Group statistics, attention effects and comparison with the paper.

Usage: python scripts/analyze.py <cache> <outdir> [--tag main]
Writes CSV tables to <outdir> and prints a paper-vs-reproduction summary.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnenc.stats import fdr_bh, network_mixed, proportions, spearman_perm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cache", type=Path)
ap.add_argument("outdir", type=Path)
ap.add_argument("--tag", default="main")
ap.add_argument("--perm", type=int, default=1000)
ap.add_argument("--shuffles", type=int, default=200)
a = ap.parse_args()
a.outdir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1234)

regions = pd.read_csv(a.cache / "regions.csv")
att = pd.read_csv(a.cache / "attention.csv").set_index("subject")
enc_dir = a.cache / f"encoding_{a.tag}"
subs = [s for s in att.index if (enc_dir / f"{s}.npz").exists()]
att = att.loc[subs]
E = {s: np.load(enc_dir / f"{s}.npz") for s in subs}
R = {k: np.stack([E[s][f"r_{k}"] for s in subs]) for k in ("L8", "L1", "L8u")}  # (n_sub, 122)
attention = att["attention"].to_numpy()
n, nr = R["L8"].shape
summary = {"n_subjects": n}


# 1. Group-level encoding significance: median r across listeners vs the median
#    of the listeners' phase-randomized nulls (draw i of every listener together).
def group_sig(key):
    obs = np.median(R[key], axis=0)
    null = np.median(np.stack([E[s][f"null_{key}"] for s in subs]), axis=0)  # (perm, 122)
    p = (1 + (null >= obs).sum(0)) / (null.shape[0] + 1)
    return obs, p, fdr_bh(p)


tab = regions.copy()
for k in ("L8", "L1", "L8u"):
    tab[f"median_r_{k}"], tab[f"p_{k}"], tab[f"sig_{k}"] = group_sig(k)
summary["sig_encoding_L8"] = int(tab.sig_L8.sum())
summary["sig_high_L8u"] = int(tab.sig_L8u.sum())
summary["sig_low_L1"] = int(tab.sig_L1.sum())
summary["max_median_r_L8"] = float(tab.median_r_L8.max())
summary["best_region_L8"] = tab.name[tab.median_r_L8.idxmax()]

# 2. Attention vs layer-8 encoding, per region (Spearman + permutation, FDR over 122).
rho, p = zip(*[spearman_perm(attention, R["L8"][:, j], a.perm, rng) for j in range(nr)])
tab["rho_att_L8"], tab["p_att_L8"] = rho, p
tab["sig_att_L8"] = fdr_bh(tab.p_att_L8)
summary["sig_attention_regions"] = int(tab.sig_att_L8.sum())
summary["sig_attention_in_encoding_regions"] = int((tab.sig_att_L8 & tab.sig_L8).sum())
best = tab.rho_att_L8.idxmax()
summary["strongest_attention_region"] = [tab.name[best], float(tab.rho_att_L8[best])]
tab.to_csv(a.outdir / "regions_results.csv", index=False)

# 2b. Per Yeo-17 network: listener's mean encoding over the network's regions.
net_rows = []
for net, idx in regions.groupby("network17").groups.items():
    r_, p_ = spearman_perm(attention, R["L8"][:, list(idx)].mean(1), a.perm, rng)
    net_rows.append({"network17": net, "n_regions": len(idx), "rho": r_, "p": p_})
nets = pd.DataFrame(net_rows)
nets["sig_fdr"] = fdr_bh(nets.p)
nets.to_csv(a.outdir / "network_attention.csv", index=False)

# 3. High- vs low-level proportions and the per-family mixed models.
Whi, Wlo = proportions(R["L8u"], R["L1"])
fam = regions[["family"]].copy()
mixed_hi = network_mixed(Whi, attention, fam, standardize_attention=True)  # b per SD of attention
mixed_lo = network_mixed(Wlo, attention, fam, standardize_attention=True)
mixed_hi.assign(measure="W_hi").to_csv(a.outdir / "mixed_W_hi.csv", index=False)
mixed_lo.assign(measure="W_lo").to_csv(a.outdir / "mixed_W_lo.csv", index=False)

# 3b. Shuffled-attention null for the mixed models: share of family tests with p < .05
#     when attention is randomly reassigned to listeners (nominal rate: 0.05).
hits = []
for _ in range(a.shuffles):
    m = network_mixed(Whi, rng.permutation(attention), fam, standardize_attention=True)
    hits.append(float((m["p"] < 0.05).mean()))
summary["shuffled_attention_mixed_false_positive_rate"] = float(np.mean(hits))

# 3c. Stricter person-level test: each listener's mean W_hi over a family's regions,
#     Spearman with attention across listeners (n = listeners, not listener x region rows).
pl = []
for f_, idx in fam.groupby("family").groups.items():
    r_, p_ = spearman_perm(attention, np.nanmean(Whi[:, list(idx)], 1), a.perm, rng)
    pl.append({"family": f_, "rho_W_hi": r_, "p": p_})
pl = pd.DataFrame(pl)
pl["sig_fdr"] = fdr_bh(pl.p)
pl.to_csv(a.outdir / "person_level_W_hi.csv", index=False)

# 4. Extension: comprehension (quiz accuracy).
part = pd.read_csv(a.cache / "participants.tsv", sep="\t", encoding="utf-8-sig").set_index("participant_id")
quiz = (part.loc[subs, "correct_quiz_questions"] / part.loc[subs, "total_quiz_questions"]).to_numpy(float)
mean_enc = R["L8"][:, tab.sig_L8.to_numpy()].mean(1) if tab.sig_L8.any() else R["L8"].mean(1)
ext = {
    "quiz_mean": float(np.nanmean(quiz)), "quiz_sd": float(np.nanstd(quiz)),
    "quiz_unique_values": int(len(np.unique(quiz[~np.isnan(quiz)]))),
    "attention_vs_quiz": spearman_perm(attention, quiz, a.perm, rng),
    "encoding_vs_quiz": spearman_perm(mean_enc, quiz, a.perm, rng),
    "attention_vs_mean_encoding": spearman_perm(attention, mean_enc, a.perm, rng),
}
summary["extension"] = ext
pd.DataFrame({"subject": subs, "attention": attention, "quiz": quiz, "mean_encoding": mean_enc,
              "mean_W_hi": np.nanmean(Whi, 1)}).to_csv(a.outdir / "subjects.csv", index=False)
np.savez_compressed(a.outdir / "per_subject_region.npz", W_hi=Whi, W_lo=Wlo, **{f"r_{k}": v for k, v in R.items()})

(a.outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
print(nets.round(3).to_string())
print(mixed_hi.round(4).to_string())
print(mixed_lo.round(4).to_string())
print(pl.round(3).to_string())
