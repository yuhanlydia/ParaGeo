# C1 component ablation: native CPU result

Status: native computation completed; supplementary exploratory evidence on previously inspected data.

Training: 60 contents. Test: 20 planned contents / 260 requests; common complete panel: 16 × 13 readings.

All bases and target-minus-ordinary templates use training data only. No supervised classifier or GPU inference.

## Method table

| Method | Actual rank | Cosine | Same-family margin | Sentence / own Full | Reading / own Full | Residual / own Full | Complete margin sentences |
|---|---:|---:|---:|---:|---:|---:|---:|
| pca_within_kv | 16 | 0.379077 | 0.454484 | 0.107364 | 0.859195 | 0.488196 | 16 |
| pg_within_kv | 16 | 0.419206 | 0.475914 | 0.051903 | 0.485070 | 0.275776 | 16 |
| pg_lambda05_within_kv | 16 | 0.382798 | 0.455816 | 0.083547 | 0.788499 | 0.444282 | 16 |
| pca_global_kv | 16 | 0.362540 | 0.493627 | 0.226119 | 0.704816 | 0.385015 | 16 |
| pg_global_kv | 16 | 0.429203 | 0.498987 | 0.045474 | 0.455540 | 0.256549 | 16 |
| pg_within_k | 16 | 0.380738 | 0.423534 | 0.051975 | 0.375823 | 0.249880 | 16 |
| pg_within_v | 16 | 0.426746 | 0.496992 | 0.048579 | 0.485284 | 0.254591 | 16 |

Energy entries are fractions, with each K/V component normalized by its own Full baseline. They are descriptive ANOVA decompositions, not proof of pure semantic/style separation. No CI is asserted for energy retention in this child analysis.

## Eight fixed paired margin contrasts

| Contrast (first − second) | Difference | 95% pointwise interval | Bonferroni interval (8 contrasts) | Defined sentences |
|---|---:|---|---|---:|
| centering_without_projection: pca_within_kv − pca_global_kv | -0.039143 | [-0.057487, -0.021120] | [-0.064912, -0.014811] | 16 |
| centering_with_projection: pg_within_kv − pg_global_kv | -0.023073 | [-0.030723, -0.015999] | [-0.033421, -0.013544] | 16 |
| projection_after_within_centering: pg_within_kv − pca_within_kv | 0.021430 | [+0.003707, +0.039082] | [-0.003450, +0.047182] | 16 |
| projection_after_global_centering: pg_global_kv − pca_global_kv | 0.005360 | [-0.019187, +0.029173] | [-0.029343, +0.037791] | 16 |
| joint_vs_key: pg_within_kv − pg_within_k | 0.052379 | [+0.034601, +0.069546] | [+0.027728, +0.075407] | 16 |
| joint_vs_value: pg_within_kv − pg_within_v | -0.021079 | [-0.031278, -0.011030] | [-0.035781, -0.007741] | 16 |
| lambda_half_vs_pca: pg_lambda05_within_kv − pca_within_kv | 0.001332 | [-0.002459, +0.005065] | [-0.003855, +0.006537] | 16 |
| lambda_full_vs_half: pg_within_kv − pg_lambda05_within_kv | 0.020097 | [+0.005164, +0.035036] | [-0.000395, +0.041872] | 16 |

## Original A held-out contrast sensitivity, lambda 0 / 0.5 / 1

| Lambda | Test-to-test cosine | Test-to-test family margin | Defined contrasts |
|---:|---:|---:|---:|
| 0 | 0.214903 | 0.263625 | 214/240 |
| 0.5 | 0.217416 | 0.263174 | 214/240 |
| 1 | 0.226469 | 0.264574 | 214/240 |
- half_minus_pca: -0.000450, 95% CI [-0.003750, +0.002765]
- full_minus_half: 0.001400, 95% CI [-0.015928, +0.018563]
- full_minus_pca: 0.000949, 95% CI [-0.018737, +0.020355]
These original A test-to-test scores differ from C1 train-template margin scores.

## Interpretation and audit

- Bootstrap uses one shared sentence draw for all methods; 10,000 repeats. Conditional on the fixed fits and observed panel.
- Bonferroni endpoints use marginal coverage 1−0.05/8. Percentile intervals remain approximate and exploratory, not a guarantee of simultaneous coverage in this finite sample.
- Each sentence endpoint requires every one of the 12 targets. A contrast CI is withheld if any common-panel sentence lacks either endpoint. A point based on fewer defined pairs is descriptive only; all planned counts remain visible.
- Rank loss is retained and disclosed, with no arbitrary columns added. A different actual rank qualifies interpretation of a nominal rank-16 contrast.
- K-only/V-only comparisons assess representation components; no matched K-only/V-only PCA superiority claim follows.
- This train-template margin is a supplementary endpoint, not the original test-to-test A primary metric.
- Source/input hashes and the full requested-cell ledger remain in PROTOCOL.json, PANEL.json and RECEIPT.json.
- Keep private sentence IDs, input paths and per-sentence endpoint records local; publish sanitized aggregate tables only.
