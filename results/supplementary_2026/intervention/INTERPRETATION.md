# Five-lambda B1 results — completed 2026-12-06

All **680/680** planned teacher-forced probability evaluations completed:
20 historical eligible source pairs, two saved continuations, 17 conditions.
No audio was generated. The original selection, source tokens, three Random
vectors, alpha=0.5, six K/V layers, ordinary-tone context and INT4-weight/FP32
arithmetic were preserved. Each lambda's per-layer K/V norms matched historical PG.

| Lambda | Both signs correct | Mean odd response (nats/audio token) |
|---|---:|---:|
| 0 (PCA16) | 90% | 0.010898 |
| 0.25 | 90% | 0.011338 |
| 0.5 | 95% | 0.011811 |
| 0.75 | 100% | 0.012629 |
| 1 (ParaGeo16) | 100% | 0.014411 |

Random controls had both-sign rates of 70%, 45% and 55%. Every lambda's
mean odd-response advantage over the average of these three fixed Random
controls had a positive five-comparison Bonferroni-adjusted bootstrap interval.
This is a comparison to those frozen controls, not the entire population of
possible random directions.

The lambda=1 minus PCA mean odd-response difference was **+0.003513**:
paired 95% interval **[+0.001374, +0.005891]**, eight-comparison adjusted interval
**[+0.000626, +0.006904]**. Lambda=1 also exceeded 0.75 and 0.5 under that same
adjustment. The other five prespecified lambda contrasts had adjusted intervals
crossing zero; the point estimates increasing with lambda does not establish
that every adjacent step is statistically distinguishable.

These results support a stronger directional **conditional probability response**
for full ParaGeo than PCA on this fixed panel. They do not establish successful
free audio generation, perceptual pitch control, or an optimal lambda for all
representation/acoustic endpoints. Both-sign percentages refer to probability
changes, not generated-audio success rates. Causal interpretation is limited to
the controlled K/V intervention and the measured token probabilities.

Inference uses 20 source-sentence clusters and 10,000 paired bootstrap draws,
not 680 independent samples. These are the previously inspected 20 eligible
pairs out of 48 candidates: the lambda sweep remains exploratory rather than
an independent confirmation. All planned scores and all lambda contrasts are
reported; original negative free-generation results are retained.

## Validation and provenance

- 75 native CPU tests passed before freezing this child.
- Legacy missing raw means were recovered from actual training paired K/V
  differences, with counts/projected means checked. Original artifacts were
  not overwritten. Reconstructed historical PG maximum absolute error: 2.57e-16.
- Repeated scores, zero-strength hook and checked prefix/full scores matched.
- Historical per-sentence odd responses for PG and all three Random controls
  were reproduced exactly (maximum drift **0** for each).
- All 680 sealed score records and the complete condition grid passed audit.
- All 13 frozen inputs and 10 frozen source files were unchanged; recomputing
  the summary reproduced the saved statistics.
- Raw evidence remains private; the downloaded archive checksum was verified.
  Hashes and public artifact checksums are in `AUDIT.json`.

`REPORT.md` and `SUMMARY_PUBLIC.json` are the native scorer outputs. `METHODS.csv`
and `CONTRASTS.csv` are direct aggregate exports from that JSON. Earlier A/C,
original B1/B2 and the existing rebuttal were not modified by this result commit.
