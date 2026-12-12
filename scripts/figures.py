"""Figures for the README.

Usage: python scripts/figures.py <cache> <resultsdir> <figdir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from nilearn import plotting  # noqa: E402
from nilearn.image import resample_to_img  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnenc.data import HO_GROUPS, load_atlases  # noqa: E402

cache, res, figdir = (Path(p) for p in sys.argv[1:4])
figdir.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.titlelocation": "left"})

tab = pd.read_csv(res / "regions_results.csv")
yeo, gloss, ho = load_atlases(cache / "atlas")
lab = np.asarray(yeo.dataobj).astype(int)
lab[(lab < 1) | (lab > 114)] = 0
ho_lab = np.asarray(resample_to_img(ho, yeo, interpolation="nearest", force_resample=True,
                                    copy_header=True).dataobj).astype(int)
for k, idxs in enumerate(HO_GROUPS.values()):
    lab[(lab == 0) & np.isin(ho_lab, idxs)] = 115 + k


def region_img(values):
    v = np.zeros(123)
    v[1:] = np.nan_to_num(values)
    return nib.Nifti1Image(v[lab].astype(np.float32), yeo.affine)


# Figure 1: where GPT-2 layer 8 predicts the brain, and where attention tracks it.
fig = plt.figure(figsize=(7.2, 3.4))
ax1 = fig.add_axes([0.0, 0.52, 1.0, 0.44])
ax2 = fig.add_axes([0.0, 0.02, 1.0, 0.44])
enc = np.where(tab.sig_L8, tab.median_r_L8, 0)
vmax1 = float(np.ceil(tab.median_r_L8.max() * 20) / 20)
plotting.plot_stat_map(region_img(enc), display_mode="z", cut_coords=[-12, 0, 12, 28, 44, 56], axes=ax1,
                       cmap="inferno", vmin=0, vmax=vmax1, threshold=1e-6, colorbar=True,
                       draw_cross=False, annotate=False, black_bg=False, symmetric_cbar=False,
                       cbar_tick_format="%.2f")
ax1.set_title(f"a  Median held-out r, GPT-2 layer 8 ({int(tab.sig_L8.sum())}/122 regions significant, FDR)",
              loc="left", fontsize=9)
rho = tab.rho_att_L8.to_numpy()
plotting.plot_stat_map(region_img(rho), display_mode="z", cut_coords=[-12, 0, 12, 28, 44, 56], axes=ax2,
                       cmap="RdBu_r", vmax=0.6, threshold=1e-6, colorbar=True, draw_cross=False,
                       annotate=False, black_bg=False, symmetric_cbar=True, cbar_tick_format="%.1f")
ax2.set_title(f"b  Attention vs encoding, Spearman ρ across listeners "
              f"({int(tab.sig_att_L8.sum())}/122 significant, FDR)", loc="left", fontsize=9)
fig.savefig(figdir / "fig1_maps.png")
plt.close(fig)

# Figure 2: network-level attention vs encoding, paper vs reproduction vs specificity check.
PAPER = {"ContA": 0.25, "ContB": 0.24, "DorsAttnB": 0.28, "SalVentAttnA": 0.38, "SalVentAttnB": 0.27,
         "SomMotB": 0.23}  # Gao, Leong & Rosenberg (2026), networks they report as significant
nets = pd.read_csv(res / "network_attention.csv").set_index("network17")
part = pd.read_csv(res / "network_attention_partial_global.csv").set_index("network17")
order = nets.sort_values("rho").index.tolist()
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y = np.arange(len(order))
ax.scatter(nets.loc[order, "rho"], y, s=26, color="#1b6ca8", label="This reproduction (n = 49)", zorder=3)
ax.scatter(part.loc[order, "partial_rho"], y, s=26, facecolor="white", edgecolor="#1b6ca8",
           label="Controlling whole-brain encoding", zorder=3)
py = [order.index(k) for k in PAPER]
ax.scatter(list(PAPER.values()), py, marker="D", s=24, color="#d9822b", label="Paper (reported networks)", zorder=4)
for k in nets.index[nets.sig_fdr]:
    ax.text(nets.rho[k] + 0.03, order.index(k), "*", va="center", fontsize=9, color="#1b6ca8")
ax.axvline(0, color="0.5", lw=0.7)
ax.set_yticks(y, order)
ax.set_xlabel("Spearman ρ, attention vs mean layer-8 encoding in network")
ax.set_title("Attention tracks encoding in attention and control networks, mostly via a whole-brain effect")
ax.legend(loc="lower right", frameon=False)
ax.margins(x=0.06, y=0.03)
fig.text(0.0, -0.04, "* FDR q < .05 across 18 networks. Open circles: partial ρ controlling each listener's "
         "mean encoding over all 122 regions.", fontsize=7, color="0.35")
fig.savefig(figdir / "fig2_networks.png")
plt.close(fig)

# Figure 3: W_hi slope per family (mixed model, paper's spec) next to the person-level test.
mh = pd.read_csv(res / "mixed_W_hi.csv").dropna(subset=["b"])
pl = pd.read_csv(res / "person_level_W_hi.csv")
order = mh.sort_values("b").family.tolist()
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, gridspec_kw={"wspace": 0.08})
y = np.arange(len(order))
m = mh.set_index("family").loc[order]
col = np.where(m.p < 0.05, "#1b6ca8", "#9aa5b1")
a.errorbar(m.b, y, xerr=[m.b - m.ci_low, m.ci_high - m.b], fmt="none", ecolor=col, elinewidth=1)
a.scatter(m.b, y, c=col, s=18, zorder=3)
a.axvline(0, color="0.5", lw=0.7)
a.set_yticks(y, order)
a.set_xlabel("Slope of W_hi per SD of attention")
a.set_title("a  Mixed model (paper's specification)")
p2 = pl.set_index("family").loc[order]
col2 = np.where(p2.p < 0.05, "#1b6ca8", "#9aa5b1")
b.barh(y, p2.rho_W_hi, color=col2, height=0.6)
b.axvline(0, color="0.5", lw=0.7)
b.set_xlabel("Spearman ρ, attention vs mean W_hi")
b.set_title("b  Person-level test (n = listeners)")
for axx in (a, b):
    axx.margins(x=0.08)
fig.text(0.0, -0.13, "Blue: p < .05 uncorrected. W_hi = share of positive encoding carried by "
         "high-level (layer 8 beyond layer 1) features.", fontsize=7, color="0.35")
fig.savefig(figdir / "fig3_abstraction.png")
plt.close(fig)

# Figure 4: strongest region, and comprehension.
sub = pd.read_csv(res / "subjects.csv")
arr = np.load(res / "per_subject_region.npz")
j = int(tab.rho_att_L8.idxmax())
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.35})
a.scatter(sub.attention, arr["r_L8"][:, j], s=14, color="#1b6ca8")
a.set_xlabel("Attention score (saCPM)")
a.set_ylabel("Held-out r, layer 8")
a.set_title(f"a  {tab.name[j]}: ρ = {tab.rho_att_L8[j]:.2f}")
a.margins(0.06)
jit = np.random.default_rng(0).uniform(-0.006, 0.006, len(sub))
b.scatter(sub.attention, sub.quiz + jit, s=14, color="#4d4d4d")
b.set_xlabel("Attention score (saCPM)")
b.set_ylabel("Quiz accuracy (jittered ±0.6%)")
okq = sub.quiz.notna()
b.set_title(f"b  Attention predicts comprehension (n = {int(okq.sum())})")
b.margins(0.06)
fig.savefig(figdir / "fig4_region_and_quiz.png")
plt.close(fig)
print("figures written to", figdir)
