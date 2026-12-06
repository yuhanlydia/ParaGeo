# C2: geometry–actual-acoustics correspondence

Status: completed native CPU analysis; exploratory, previously inspected test bank.

Computed at 2026-12-06T13:17:13Z.

Completion is valid only with a matching ../COMPLETE.json and all sealed artifact hashes.

Training contents: 60; planned test contents: 20; complete feature-panel contents: 16.

All methods use training-only transforms and axes. Primary samples are not selected by ASR WER. The ASR≤0.20 rows are separately labelled sensitivity analyses.

Intervals condition on the frozen fit and available complete panel. Audio cells and frames are not independent sentence units. No new speech was generated.

## Actual representation ranks

| Method | Actual rank |
|---|---:|
| full | 3072 |
| pca16 | 16 |
| parageo16 | 16 |
| random16 | 16 |

PG/PCA actual ranks match: True. If false, differences are not a matched-rank comparison.

## all_panel

| Family | Method | Cells | Sentences | Overall r | 95% interval | Within-sentence r | 95% interval |
|---|---|---:|---:|---:|---|---:|---|
| pace | full | 208 | 16 | 0.931062 | [0.906138, 0.951190] | 0.947250 | [0.924344, 0.965613] |
| pace | pca16 | 208 | 16 | 0.931353 | [0.906944, 0.951236] | 0.947052 | [0.924123, 0.965367] |
| pace | parageo16 | 208 | 16 | 0.847111 | [0.818676, 0.892077] | 0.906853 | [0.861160, 0.940254] |
| pace | random16 | 208 | 16 | 0.666097 | [0.577223, 0.768007] | 0.778495 | [0.680721, 0.854535] |
| pitch | full | 208 | 16 | 0.462869 | [0.328246, 0.576712] | 0.505953 | [0.381402, 0.616168] |
| pitch | pca16 | 208 | 16 | 0.449720 | [0.314037, 0.565270] | 0.518987 | [0.387321, 0.631548] |
| pitch | parageo16 | 208 | 16 | 0.600974 | [0.531664, 0.671834] | 0.650661 | [0.570692, 0.719480] |
| pitch | random16 | 208 | 16 | 0.298959 | [0.186964, 0.416504] | 0.347712 | [0.187682, 0.497918] |
| volume | full | 208 | 16 | 0.448794 | [0.348398, 0.556812] | 0.528486 | [0.421856, 0.633616] |
| volume | pca16 | 208 | 16 | 0.456399 | [0.355619, 0.564088] | 0.531481 | [0.426011, 0.635903] |
| volume | parageo16 | 208 | 16 | 0.582079 | [0.489197, 0.672176] | 0.605933 | [0.521360, 0.686239] |
| volume | random16 | 208 | 16 | 0.246831 | [0.077743, 0.436020] | 0.418094 | [0.277684, 0.542817] |

## ASR_le_0_20

| Family | Method | Cells | Sentences | Overall r | 95% interval | Within-sentence r | 95% interval |
|---|---|---:|---:|---:|---|---:|---|
| pace | full | 198 | 16 | 0.937166 | [0.912439, 0.957009] | 0.955728 | [0.933206, 0.972598] |
| pace | pca16 | 198 | 16 | 0.937316 | [0.912975, 0.956963] | 0.955491 | [0.933081, 0.972372] |
| pace | parageo16 | 198 | 16 | 0.840126 | [0.812877, 0.885842] | 0.903536 | [0.855567, 0.938434] |
| pace | random16 | 198 | 16 | 0.703706 | [0.617775, 0.806585] | 0.837087 | [0.773050, 0.890447] |
| pitch | full | 198 | 16 | 0.459659 | [0.327237, 0.573917] | 0.504144 | [0.380052, 0.617344] |
| pitch | pca16 | 198 | 16 | 0.446701 | [0.311367, 0.563081] | 0.518350 | [0.387490, 0.633017] |
| pitch | parageo16 | 198 | 16 | 0.601733 | [0.530620, 0.673366] | 0.645193 | [0.562426, 0.714774] |
| pitch | random16 | 198 | 16 | 0.331962 | [0.212948, 0.467598] | 0.434978 | [0.277633, 0.568484] |
| volume | full | 198 | 16 | 0.503598 | [0.384087, 0.624004] | 0.579464 | [0.464067, 0.684555] |
| volume | pca16 | 198 | 16 | 0.513047 | [0.392986, 0.630918] | 0.582671 | [0.468992, 0.686859] |
| volume | parageo16 | 198 | 16 | 0.619094 | [0.515197, 0.716425] | 0.638936 | [0.550678, 0.718858] |
| volume | random16 | 198 | 16 | 0.255820 | [0.072096, 0.464023] | 0.428653 | [0.276971, 0.561211] |

## Primary paired PG−PCA comparisons

| Family | Shared cells | Sentences | Δ within-sentence r | 95% interval | Bonferroni interval for 3 comparisons |
|---|---:|---:|---:|---|---|
| pace | 208 | 16 | -0.040198 | [-0.067162, -0.018099] | [-0.074245, -0.013871] |
| pitch | 208 | 16 | 0.131674 | [0.066473, 0.195835] | [0.052874, 0.210996] |
| volume | 208 | 16 | 0.074452 | [0.044410, 0.104289] | [0.038580, 0.110037] |

Percentile intervals use 10,000 paired sentence resamples; the Bonferroni confidence level is 98.3333% per primary comparison. They are exploratory intervals, not a fresh confirmatory claim. No p-value is fabricated.

If any bootstrap draw is undefined or fewer than two sentence clusters contribute, the interval is withheld and the reason is retained. No replacement draws are sampled.

Pace is log ASR words per total second, pitch is log median voiced F0, and volume is RMS dBFS. These retain the old A3 definitions. The high−low family axis is an acoustic probe, not a claim that the independent B interventions are opposite directions.

The prior A3 CSV, when supplied, is checked against recomputed point values and counts. It is never used to manufacture uncertainty without paired observations.

Only REPORT.md, SUMMARY.json, CORRELATIONS.csv and COMPARISONS.csv are aggregate publication candidates. Keep the protocol, pair arrays, ledgers and native paths private.
