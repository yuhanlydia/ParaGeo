# C3 content-rank sensitivity: CPU result

Status: completed exploratory analysis of the new A bank. This is not a recovery of the original 590-row experiment.

Three fixed disjoint eight-content training subsets; common test panel: 16 sentences × 13 readings.

## Training-rank and null-column diagnostics

| Subset | Effective content rank | Legacy columns | Extra columns | Extra mean-energy fraction | Extra raw-basis overlap | PG projector distance | Strict/legacy PG rank |
|---|---:|---:|---:|---:|---:|---:|---|
| subset_0 | 7 | 8 | 1 | 0.000000 | 0.000344 | 0.110821 | 16/16 |
| subset_1 | 7 | 8 | 1 | 0.000000 | 0.000134 | 0.067707 | 16/16 |
| subset_2 | 7 | 8 | 1 | 0.000000 | 0.000258 | 0.093590 | 16/16 |

## Method table

| Subset | Method | Cosine | Same-family margin | Sentence / Full | Reading / Full | Residual / Full |
|---|---|---:|---:|---:|---:|---:|
| subset_0 | effective | 0.246631 | 0.401047 | 0.078045 | 0.745584 | 0.394619 |
| subset_0 | legacy_svd8 | 0.246623 | 0.401094 | 0.078032 | 0.745446 | 0.394298 |
| subset_1 | effective | 0.367253 | 0.424450 | 0.075480 | 0.640674 | 0.354890 |
| subset_1 | legacy_svd8 | 0.367263 | 0.424494 | 0.075462 | 0.640637 | 0.354794 |
| subset_2 | effective | 0.347019 | 0.376671 | 0.085593 | 0.714988 | 0.406782 |
| subset_2 | legacy_svd8 | 0.347008 | 0.376587 | 0.085551 | 0.714728 | 0.406548 |

## One fixed primary comparison

Effective − legacy margin: **-0.000002**, exploratory 95% interval **[-0.000027, +0.000022]**.
Defined paired sentences: 16/16.

- Each test sentence is averaged equally across the three fixed fits before 10,000 sentence bootstrap draws. Fits are not independent samples.
- Missing subset/attribute endpoints remain undefined; an incomplete primary panel withholds its interval.
- The extra SVD columns have no resolved centered-mean variance; their effect on the raw style basis is measured, not assumed harmless.
- Extra column count may exceed one when effective rank is below seven. Null-space vectors and any observed sensitivity depend on numerical basis choices.
- Twenty-four seven-content omissions audit rank ≤6 only; they are not original 80-way LOCO classification results.
- All 20 planned test contents and 260 requests are retained in the private panel ledger. No ASR gate or outcome-selected subset is used.
- Rank mismatch is reported; no arbitrary columns are added to equalize PG ranks.
- Scientific inference is conditional on fixed training fits and previously inspected generated data. No generation-control claim follows.
