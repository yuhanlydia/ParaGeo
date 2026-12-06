# ParaGeo: held-out geometry and intervention supplement (2026-12-06)

This is a reproducibility supplement for the frozen GLM-4-Voice ParaGeo study. It adds executable numerical analyses, controlled-probability scoring code, contract tests, frozen text inputs and **previously computed aggregate results**. It does **not** include an author response, revised paper, raw model weights, WAVs, speech token sequences, or raw K/V banks.

## Evidence and scientific scope

1. **A / A1–A3:** 100 fixed English sentences, 60/20/20 train/development/test; twelve attribute readings plus ordinary reference (1,300 synthesis/WAV/ASR checks). Projections and attribute directions are fitted on training content only. The original test-to-test same-family cosine margin uses 20 planned test contents (214/240 defined cells); train-prototype alignment, ANOVA energy and measured F0/RMS/rate correlations use the 16 fully populated test contents (208 audio recordings).
2. **C1/C2/C3:** K-only, V-only, joint K/V, global vs. within-content centering, measured acoustics, and numerical content rank sensitivity. Matched rank is 16. The original eight-content centering design has **seven** effective content directions; the separate 80-way experiment was not reconstructed from this 100-sentence bank.
3. **Five-point orthogonalization:** \`B_lambda = orth[(I - lambda S S^T) B_PCA]\`, with lambda \`0, 0.25, 0.5, 0.75, 1\`. Lambda 0 is PCA on the same within-content-centered training residuals; lambda 1 is ParaGeo. The new sweep is **exploratory**, because those test contents were already inspected.
4. **Fixed-trajectory K/V probability intervention (B1):** original 48 candidate source sentences, 20 qualified high/low pairs, 17 frozen conditions, 680/680 teacher-forced probability scores. Same audio token continuations, prompt, source-selection rules, six original K/V layers, norm-matched per-layer K and V blocks, and alpha 0.5. This measures conditional token probabilities, not success at free speech synthesis.
5. **Free generation controls:** 360 output recordings across four attributes and matched random vectors; **no improvement** in the prespecified joint content-and-attribute success endpoint.

The original 80-way accuracy of 9.49% (Full K/V: 11.69%; within-content permutation mean: 1.25%) concerns a separate eight-sentence/80-control experiment. Do not merge it with the 12-attribute/100-sentence geometry results.

## Publicly available files

| Evidence | Files |
|---|---|
| Frozen text and attribute inventory | [data/supplementary_2026/](../../data/supplementary_2026/) |
| Original A, A1 alignment, CKA, 1,300-audio ASR and B2 report | [heldout/](heldout/) |
| Five-lambda geometry, energy and acoustics | [geometry/](geometry/) |
| C1 component and centering ablations | [components/](components/) |
| C2 correlations with actual waveform measurements | [acoustics/](acoustics/) |
| C3 effective-rank sensitivity | [rank/](rank/) |
| Fixed B1 probability interventions and sentence-level intervals | [intervention/](intervention/) |
| 360-output free-generation negative result and B2 controls | [generation/](generation/) |

The \`METHODS.csv\`, \`CONTRASTS.csv\`, \`CORRELATIONS.csv\`, and public summary JSONs retain observed values and failed/neutral comparisons. No test-selected optimum is reported.

## Level 1: independently check the published aggregate tables (CPU, no model)

From this repository root:

\`\`\`bash
python scripts/validate_supplementary_2026.py
python -m json.tool results/supplementary_2026/intervention/SUMMARY_PUBLIC.json >/dev/null
\`\`\`

The validator checks selected numerical identities and denominators in the **saved summaries**, not the original experimental observations. Passing it is **not** equivalent to reproducing the scientific experiments.

## Level 2: run numerical computations using the original frozen features (CPU)

Install \`pip install -e '.[dev]'\` and \`pip install -r experiments/supplementary_2026/requirements.txt\`. The exact original native input ledger is **not public**. The following commands require an independently supplied, unchanged parent A run containing:

\`\`\`text
$A/F0.json
$A/train/records.jsonl
$A/train/memory.npz
$A/test/records.jsonl
$A/test/memory.npz
\`\`\`

Feature vectors must be from audio-token replay through the frozen model, not reconstructed from this repository's CSVs. The original trained basis and source identities are checked before any held-out evaluation.

\`\`\`bash
export A=/path/to/original/ab_20261203
python -m pytest -q tests/test_ab_protocol.py tests/test_ab_direction_transfer.py \
  tests/test_cpu_component_ablation.py tests/test_cpu_acoustic_correspondence.py \
  tests/test_cpu_content_rank.py tests/test_lambda_grid_025_075.py tests/test_lambda_b1.py

python scripts/analyze_cpu_component_ablation.py freeze \
  --parent "$A" --output runs/reproduce_components --fresh-cpu-hours 12
python scripts/analyze_cpu_component_ablation.py run --output runs/reproduce_components
python scripts/analyze_cpu_content_rank.py freeze \
  --parent "$A" --output runs/reproduce_rank
python scripts/analyze_cpu_content_rank.py run --output runs/reproduce_rank
\`\`\`

A1 analysis uses \`python scripts/analyze_ab_evidence.py freeze --parent-run "$A" --output runs/reproduce_a1 --exposure-status seen\` then \`evaluate --output runs/reproduce_a1\`. Its prerequisite is a complete, matching original frozen A basis and parent receipt.

C2 and the five-point A/C sweep additionally require the **original actual-waveform** ASR and acoustic files:

\`\`\`bash
export ASR=/path/to/original/asr_records
export ACOUSTICS=/path/to/original/acoustic_records
python scripts/analyze_cpu_acoustic_correspondence.py freeze \
  --parent "$A" --asr "$ASR" --acoustics "$ACOUSTICS" \
  --output runs/reproduce_acoustics
python scripts/analyze_cpu_acoustic_correspondence.py run --output runs/reproduce_acoustics
python scripts/analyze_lambda_grid_025_075.py freeze \
  --parent "$A" --asr "$ASR" --acoustics "$ACOUSTICS" \
  --output runs/reproduce_lambda --fresh-cpu-hours 12
python scripts/analyze_lambda_grid_025_075.py run --output runs/reproduce_lambda
\`\`\`

The original code enforces frozen inputs, coverage and data integrity. It should not be run against fabricated feature records. Test-suite success alone does not establish reproduction of the archived numerical values.

## Level 3: rerun the GPU controlled-probability intervention

Requires the original pretrained model revision and runtime assets, and the archived B1 run's selection, frozen directions, **actual source audio-token continuations**, zero-perturbation scores and per-layer block norms. These items are **not** present in the public release; exact B1 score reproduction cannot currently be completed solely from the public repository. After restoring the private inputs to your own secure environment:

\`\`\`bash
export B1=/path/to/original/probability_confirmation
python scripts/prepare_lambda_b1.py --a-run "$A" --b1-root "$B1" \
  --output runs/reproduce_b1 --hours 12 --recover-raw-mean-from-training
python scripts/score_lambda_b1.py --root runs/reproduce_b1
\`\`\`

The scripts verify the historical lambda-1 control and random controls; unexpected score drift is recorded instead of silently replaced. No additional waveforms are generated in this stage.

## Measurement definitions and limits

- Cross-content cosine margin: same-attribute minus within-family other-attribute cosine on distinct test contents.
- Training-prototype alignment: cosine between held-out target-minus-ordinary features and training-only attribute directions; not the original test-to-test margin.
- Energy: projected sentence-associated/reading-associated ANOVA energy retained relative to Full K/V; not proof of purely semantic/style components.
- Acoustic correlation: within-sentence Pearson between projected measurements and actual log-F0, RMS dBFS or log ASR words per duration.
- CKA (Centered Kernel Alignment): biased linear similarity of coordinate geometry over 48 frozen balanced reading splits; these are dependent partitions.
- B1 \`odd=(delta_plus-delta_minus)/2\`: antisymmetric high-minus-low conditional log-probability effect relative to zero intervention. Both signs requires \`delta_plus>0\` and \`delta_minus<0\`.
- Confidence intervals: paired **source-sentence** cluster bootstrap; frames, tokens, attributes and the 680 scoring operations are not independent sentence replicates.

The strict held-out data split is a content split within one synthetic-speech model. Several supplemental analyses reuse previously inspected panels and are exploratory; they are not a second independently preregistered confirmation. External models, human listening and reliable free-waveform control are not established by these results.