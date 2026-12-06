# Audio-conditioned free-generation control: completed negative result

This result is reported alongside the positive fixed-trajectory conditional-probability probe; the two endpoints are different.

## Experiment

The 2026-12-06 completion involved **20 frozen source recordings × 2 paired seeds × 9 arms = 360 audio outputs**. Arms were one unmodified response, four frozen ParaGeo directions and four norm-matched random directions. Attributes: slow pace, fast pace, fearful and sad. The task was to repeat audio from the actual source recording; prompts did not include target attribute names. Intervention was applied to source-audio prefill positions with alpha 0.5. The original four directions were selected using previous representation evidence, and 1/20 source transcripts had exact historical overlap; this is not an all-unseen-content study.

Each of 360/360 outputs completed generation, WAV decoding, ASR and acoustic measurement; 240/240 planned local automated emotion judgments completed. The mean per-output normalized WER was 22.42%, corpus WER 31.48%. For the unmodified arm, 30/40 outputs reached the <=10% single-output WER threshold.

## Prespecified joint content-and-target success

A pair succeeded only when the neutral and intervention waveforms met WER <= 10%, no token limit was reached, and the prespecified target acoustic/emotion criterion passed. Results below are over **all 40 planned pairs per attribute**:

| Attribute | ParaGeo | Matched Random | Difference |
|---|---:|---:|---:|
| Slow pace | 1/40 (2.5%) | 1/40 (2.5%) | 0.0 percentage points |
| Fast pace | 0/40 | 0/40 | 0.0 |
| Fearful | 0/40 | 0/40 | 0.0 |
| Sad | 0/40 | 0/40 | 0.0 |

No attribute met the preregistered superiority criterion. For slow pace the source-cluster bootstrap 95% interval for the ParaGeo-minus-Random effect was [-7.5, +7.5] percentage points; the one-sided p was 0.75 and Holm p was 1.00. The other three attributes had no joint successes. The local automated emotion judgment is not a human perception benchmark.

## Reproduction boundary

The analysis source is \`scripts/analyze_attribute_audio_b.py\` with the native \`run_attribute_audio_b_*.py\` scripts and saved preprocessing/ASR logic. The complete run's original \`analysis/ITEMS.json\`, \`analysis/SUMMARY.json\`, WAV/audio-token files, source transcripts, judge logs and runtime receipts remain in the native offline evidence archive and are not included in the public GitHub release. Without those inputs, the 360-output finding can be checked as an aggregate report, but cannot be independently regenerated exactly from the public repository alone.

Interpretation: the test **did not demonstrate a ParaGeo free-generation advantage over matched Random** under this specified setup. It does not show that no possible K/V intervention can ever affect generated speech.