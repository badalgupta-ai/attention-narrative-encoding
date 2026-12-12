# attention-narrative-encoding

[![tests](https://github.com/badalgupta-ai/attention-narrative-encoding/actions/workflows/tests.yml/badge.svg)](https://github.com/badalgupta-ai/attention-narrative-encoding/actions/workflows/tests.yml)

An independent reproduction of **Gao, Leong & Rosenberg (2026), "Individual
Differences in Sustained Attention Tune Semantic Abstraction in Neural Encoding
of Narratives"** ([bioRxiv](https://doi.org/10.64898/2026.10.21.760815)), built
from public data before the authors' code was released.

**The question:** people who listen to the same story differ in how well they
sustain attention. Does a listener's attention change *what kind* of language
information their brain tracks? The paper reports that higher-attention
listeners show stronger GPT-2 encoding in control, salience and attention
networks, and that their encoding leans toward high-level (contextual) rather
than low-level (word-form) information.

## Results at a glance

**Reproduced:** listeners with higher sustained attention show stronger GPT-2
encoding, most strongly in salience/ventral attention, dorsal attention and
control networks, matching the paper's network pattern.
**Not reproduced:** the paper's claim that attention shifts encoding toward
high-level features (W_hi) in control and salience networks.
**New:** most of the attention effect is whole-brain rather than network
specific, the paper's mixed-model test runs at about 4x its nominal
false-positive rate, and attention predicts story comprehension.

| Result | Paper | This reproduction (n = 49) |
|---|---|---|
| Regions with significant layer-8 encoding (FDR) | 73 / 122 | 116 / 122 |
| Regions where attention correlates with encoding (FDR) | 18 / 122 | 34 / 122 (all inside encoding regions) |
| Strongest attention-encoding region | right insula, r = .61 | right SalVentAttnA medial frontal, ρ = .54 |
| Network ρ, attention vs encoding: SalVentAttnA | .38 | .52 (FDR sig.) |
| SalVentAttnB | .27 | .58 (FDR sig.) |
| DorsAttnB | .28 | .43 (FDR sig.) |
| ContB | .24 | .37 (FDR sig.) |
| ContA | .25 | .34 (p = .023, not FDR sig.) |
| SomMotB | .23 | .23 (p = .12) |
| Regions significant for high-level / low-level encoding | 38 / 18 | 111 / 90 |
| W_hi ~ attention, Control (mixed model) | b = .027, p = .018 | b = .014 per SD, p = .21 |
| W_hi ~ attention, Salience/VA | b = .030, p = .037 | b = .006 per SD, p = .79 |
| W_lo ~ attention, Dorsal Attention | b = −.035, p = .026 | b = −.021 per SD, p = .22 |

![Encoding and attention maps](figures/fig1_maps.png)

*Figure 1. (a) Median held-out correlation between predicted and observed BOLD
for GPT-2 layer 8, regions significant against 1,000 phase-randomized nulls
(FDR). (b) Spearman correlation across 49 listeners between attention score
and encoding, per region.*

![Network-level attention effects](figures/fig2_networks.png)

*Figure 2. Attention vs encoding per Yeo-17 network. Filled: this reproduction;
diamonds: the paper's reported values; open circles: the same correlation after
controlling for each listener's mean encoding across the whole brain.*

### What the extra checks show

1. **The effect is mostly whole-brain.** High-attention listeners are better
   predicted almost everywhere: attention correlates with mean encoding over all
   122 regions (ρ = .49, p = .002). Once that is controlled, only SalVentAttnB
   keeps a clear effect (partial ρ = .36, p = .017, not FDR-significant across 18
   networks). This could reflect global engagement or data quality; the scans
   alone can't separate them.
2. **The paper's mixed model is anti-conservative.** `W ~ attention + (1 + attention | region)`
   treats each listener × region row as independent, but attention varies only
   between listeners. With attention randomly reassigned (100 shuffles), the model
   gives p < .05 in 22% of tests instead of 5%. A person-level test (mean W_hi per
   network, Spearman across listeners) finds no family with an attention effect
   (all p > .16). See Figure 3.
3. **Robust to the hemodynamic model.** A 4-delay FIR model (lags 1-4 TRs) fits
   slightly better (median r .068 vs .055) and gives the same picture: 34
   significant regions, the same networks.

![High- vs low-level encoding](figures/fig3_abstraction.png)

*Figure 3. Slope of W_hi on attention per network family. (a) The paper's mixed
model; (b) the stricter person-level test.*

### Extension: attention and comprehension

The corpus includes each listener's quiz score, which the paper did not use.
Attention predicts comprehension (ρ = .45, p = .003, n = 48), and still does
after controlling whole-brain encoding (partial ρ = .33, p = .022); encoding
adds nothing once attention is known (partial ρ = .18, p = .25). That attention
predicts behaviour also argues against the attention score being only a
data-quality index.

![Strongest region and comprehension](figures/fig4_region_and_quiz.png)

*Figure 4. (a) Attention vs encoding in the strongest region. (b) Attention vs
quiz accuracy (points jittered vertically by up to 0.6%).*

## Data

- **fMRI:** *Le Petit Prince* corpus ([OpenNeuro ds003643](https://openneuro.org/datasets/ds003643)),
  49 English-speaking listeners, 9 sections of about 10 minutes, TR = 2 s,
  preprocessed volumes in MNI Colin27 space. Streamed one scan at a time from
  OpenNeuro's public S3 bucket and reduced on the fly (about 33 GB in total).
- **Word timings:** the corpus's word-level annotation (15,376 words).
- **Attention model:** the saCPM masks of Rosenberg et al.
  ([Rosenberg_PNAS2020](https://github.com/monicadrosenberg/Rosenberg_PNAS2020)),
  defined on the Shen et al. (2013) 268-node atlas.

## Pipeline

| Step | What it does | Code |
|---|---|---|
| Reduce scans | Mean signal in 114 Yeo-17 cortical regions + 8 Harvard-Oxford subcortical regions (122 total); a 4 mm copy for the 268-node attention model | `attnenc/data.py`, `scripts/reduce_all.py` |
| Language features | GPT-2 hidden states (layers 1 and 8), tokens mean-pooled within each 2 s TR | `attnenc/features.py` |
| Attention score | saCPM: mean connectivity of high-attention edges minus low-attention edges, sections 1-6 | `attnenc/attention.py`, `scripts/attention_scores.py` |
| Encoding models | z-score, 32 PCs, 2-TR shift, ridge with nested 5-fold choice of penalty (10⁻¹ to 10⁸), train sections 1-6, test 7-9 | `attnenc/encoding.py`, `scripts/encode_all.py` |
| Significance | 1,000 phase-randomized nulls per listener, group median, FDR q < .05 | `attnenc/encoding.py`, `scripts/analyze.py` |
| High vs low level | Layer 8 residualized on layer-1 PCs (high) vs layer 1 (low); W_hi = hi⁺/(hi⁺+lo⁺); mixed model per network family, `W ~ attention + (1 + attention | region)` | `attnenc/stats.py`, `scripts/analyze.py` |

Timing check: word rate predicts auditory-cortex signal best at a lag of
+2 TRs (4 s), matching the paper's fixed 2-TR shift.

## Where this differs from the paper

1. **Attention model on 268 nodes.** The paper applied a 122-region version of
   saCPM that is not public; this uses the original 268-node model on a 4 mm
   copy of each scan. Scores are not on the same scale as the paper's.
2. **Subcortical regions** come from Harvard-Oxford (hippocampus, amygdala,
   striatum, thalamus per hemisphere), not Brainnetome.
3. **Template mismatch.** Scans are in Colin27 space; the Yeo and Harvard-Oxford
   atlases are MNI152. At region scale the effect is small. (The Shen atlas was
   itself built in Colin27.)
4. **GPT-2 context** is 512 to 1,023 preceding tokens (sliding windows), not a
   full 1,024 for every token, to keep CPU time reasonable.
5. **Tokens per TR:** 5.7 here versus 7.31 in the paper, likely because the word
   annotation carries no punctuation. 39 of 2,816 TRs have no words and get
   zero vectors.
6. **Layer numbering** follows Hugging Face (`hidden_states[0]` = embeddings).
7. **Group significance** compares the median r across listeners with the
   median of their nulls. This appears more liberal than the paper's test, so
   region counts run higher throughout (116 vs 73); the attention analyses do not
   depend on it.
8. **W_lo = 1 − W_hi** wherever both are defined, so here its mixed-model slopes
   mirror W_hi's. The paper reports different networks for W_lo and W_hi, so its
   exact definition may differ.
9. **Left out:** the paper's predictive-coding analysis.

Any of 1 to 8 could explain why the W_hi result differs; the reproduction
shows only that it does not hold under these choices.

## Run it

```bash
pip install -e .
python scripts/reduce_all.py CACHE            # downloads + reduces 49 listeners
python scripts/build_features.py CACHE        # GPT-2 features per TR
python scripts/attention_scores.py CACHE
python scripts/encode_all.py CACHE
python scripts/analyze.py CACHE results/
python scripts/encode_all.py CACHE --delays 1 2 3 4 --tag fir --perm 1   # robustness
python scripts/checks.py CACHE results/
python scripts/figures.py CACHE results/ figures/
pytest -q
```

## Tests

`tests/test_methods.py` checks each method against synthetic data with a known
answer: ridge against the closed form, lag pairing without wrap-around,
recovery of planted encoding with nulls that reject noise regions,
phase randomization preserving the spectrum, the high-level space being
orthogonal to the low-level one, per-TR pooling, the attention score's sign,
FDR, and a mixed model that finds a planted slope and only that.

## Reference

Gao, Y., Leong, Y. C., & Rosenberg, M. D. (2026). Individual differences in
sustained attention tune semantic abstraction in neural encoding of narratives.
*bioRxiv*. https://doi.org/10.64898/2026.10.21.760815

## License

MIT © Badal Gupta
