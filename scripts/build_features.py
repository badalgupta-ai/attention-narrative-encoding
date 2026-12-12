"""GPT-2 features per 2-s TR for the whole story.

Usage: python scripts/build_features.py <cache>
Needs the reduced scans (for each section's number of TRs).
Writes <cache>/words.csv, <cache>/gpt2_tokens.npz, <cache>/features_tr.npz.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnenc.data import words  # noqa: E402
from attnenc.features import pool_per_tr, token_states, word_rate  # noqa: E402

cache = Path(sys.argv[1])
W = words()
W.to_csv(cache / "words.csv", index=False)
states, wid = token_states(W.word.astype(str).tolist(), layers=list(range(13)))
np.savez_compressed(cache / "gpt2_tokens.npz", wid=wid, **{f"L{L}": v.astype(np.float16) for L, v in states.items()})

first = np.load(next((cache / "subjects").glob("sub-*.npz")))
n_trs = {s: first[f"roi_s{s}"].shape[0] for s in range(1, 10)}
feats = {}
for L in (1, 8):
    for s, X in pool_per_tr(states[L], wid, W, n_trs).items():
        feats[f"L{L}_s{s}"] = X
for s, r in word_rate(W, n_trs).items():
    feats[f"rate_s{s}"] = r
np.savez_compressed(cache / "features_tr.npz", **feats)
print("tokens", len(wid), "TRs", n_trs)
