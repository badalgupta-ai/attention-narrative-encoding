"""GPT-2 features for every 2-second TR of the story, as in the paper:
contextual token embeddings from a chosen layer, mean-pooled over the tokens
that fall in each TR.

Context: the paper gives each token up to 1,024 preceding tokens. Re-running
GPT-2 once per token is too slow on a CPU, so windows of 1,024 tokens advance
512 at a time and each token keeps the output from the window where it sits in
the second half: every token sees between 512 and 1,023 preceding tokens.
The story runs as one text across its 9 sections, so context carries over.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TR = 2.0


def token_states(words: list[str], layers: list[int], model_name: str = "gpt2",
                 window: int = 1024, keep_after: int = 512, device: str = "cpu"):
    """Hidden states (layer -> (n_tokens, 768)) and each token's word index.

    Layer numbering follows Hugging Face `hidden_states`: 0 = embeddings,
    k = output of transformer block k.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    # blank entries in the word table carry no text: skip them, keep original indices
    keep = np.array([i for i, w in enumerate(words) if isinstance(w, str) and w.strip()])
    enc = tok([words[i] for i in keep], is_split_into_words=True, add_special_tokens=False)
    ids = np.array(enc["input_ids"])
    wid = keep[np.array(enc.word_ids())]
    n = len(ids)
    out = {L: np.zeros((n, model.config.n_embd), np.float32) for L in layers}
    start, first = 0, True
    while True:
        stop = min(start + window, n)
        with torch.no_grad():
            hs = model(torch.tensor(ids[start:stop])[None].to(device), output_hidden_states=True).hidden_states
        keep = 0 if first else keep_after
        for L in layers:
            out[L][start + keep:stop] = hs[L][0, keep:].cpu().numpy()
        if stop == n:
            break
        start = stop - keep_after
        first = False
    return out, wid


def pool_per_tr(states: np.ndarray, wid: np.ndarray, words: pd.DataFrame,
                n_trs: dict[int, int], onset_shift_s: float = 0.0) -> dict[int, np.ndarray]:
    """Mean of token states within each TR of each section.

    A token's time is its word's onset. TRs with no tokens get zeros.
    Returns section -> (n_TR, D).
    """
    t = words["onset"].to_numpy()[wid] + onset_shift_s
    sec = words["section"].to_numpy()[wid]
    out = {}
    for s, T in n_trs.items():
        m = sec == s
        tr = np.floor(t[m] / TR).astype(int)
        ok = (tr >= 0) & (tr < T)
        X = np.zeros((T, states.shape[1]), np.float32)
        cnt = np.bincount(tr[ok], minlength=T).astype(np.float32)
        np.add.at(X, tr[ok], states[m][ok])
        nz = cnt > 0
        X[nz] /= cnt[nz, None]
        out[s] = X
    return out


def word_rate(words: pd.DataFrame, n_trs: dict[int, int], onset_shift_s: float = 0.0) -> dict[int, np.ndarray]:
    out = {}
    for s, T in n_trs.items():
        t = words.loc[words.section == s, "onset"].to_numpy() + onset_shift_s
        tr = np.floor(t / TR).astype(int)
        out[s] = np.bincount(tr[(tr >= 0) & (tr < T)], minlength=T).astype(float)
    return out
