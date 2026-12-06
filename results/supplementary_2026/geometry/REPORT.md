# C2: geometry–actual-acoustics correspondence

Status: completed native CPU analysis; exploratory, previously inspected test bank.

Computed at 2026-12-06T14:16:40Z.

Completion is valid only with a matching ../COMPLETE.json and all sealed artifact hashes.

Training contents: 60; planned test contents: 20; complete feature-panel contents: 16.

All methods use training-only transforms and axes. Primary samples are not selected by ASR WER. The ASR≤0.20 rows are separately labelled sensitivity analyses.

Intervals condition on the frozen fit and available complete panel. Audio cells and frames are not independent sentence units. No new speech was generated.

## Actual representation ranks

| Method | Actual rank |
|---|---:|
| full | 3072 |
| pca16 | 16 |
| lambda025 | 16 |
| lambda05 | 16 |
| lambda075 | 16 |
| parageo16 | 16 |
| random16 | 16 |

PG/PCA actual ranks match: True. If false, differences are not a matched-rank comparison.

## all_panel

| Family | Method | Cells | Sentences | Overall r | 95% interval | Within-sentence r | 95% interval |
|---|---|---:|---:|---:|---|---:|---|
| pace | full | 208 | 16 | 0.931062 | [0.906138, 0.951190] | 0.947250 | [0.924344, 0.965613] |
| pace | pca16 | 208 | 16 | 0.931353 | [0.906944, 0.951236] | 0.947052 | [0.924123, 0.965367] |
| pace | lambda025 | 208 | 16 | 0.930685 | [0.908514, 0.949154] | 0.947854 | [0.925027, 0.965970] |
| pace | lambda05 | 208 | 16 | 0.927236 | [0.908071, 0.944716] | 0.948332 | [0.925294, 0.966264] |
| pace | lambda075 | 208 | 16 | 0.912198 | [0.894738, 0.932233] | 0.943726 | [0.916662, 0.964189] |
| pace | parageo16 | 208 | 16 | 0.847111 | [0.818676, 0.892077] | 0.906853 | [0.861160, 0.940254] |
| pace | random16 | 208 | 16 | 0.666097 | [0.577223, 0.768007] | 0.778495 | [0.680721, 0.854535] |
| pitch | full | 208 | 16 | 0.462869 | [0.328246, 0.576712] | 0.505953 | [0.381402, 0.616168] |
| pitch | pca16 | 208 | 16 | 0.449720 | [0.314037, 0.565270] | 0.518987 | [0.387321, 0.631548] |
| pitch | lambda025 | 208 | 16 | 0.459667 | [0.330137, 0.570934] | 0.524357 | [0.393982, 0.636457] |
| pitch | lambda05 | 208 | 16 | 0.479533 | [0.358970, 0.584202] | 0.538208 | [0.411168, 0.648000] |
| pitch | lambda075 | 208 | 16 | 0.526411 | [0.424730, 0.618140] | 0.578934 | [0.465175, 0.676485] |
| pitch | parageo16 | 208 | 16 | 0.600974 | [0.531664, 0.671834] | 0.650661 | [0.570692, 0.719480] |
| pitch | random16 | 208 | 16 | 0.298959 | [0.186964, 0.416504] | 0.347712 | [0.187682, 0.497918] |
| volume | full | 208 | 16 | 0.448794 | [0.348398, 0.556812] | 0.528486 | [0.421856, 0.633616] |
| volume | pca16 | 208 | 16 | 0.456399 | [0.355619, 0.564088] | 0.531481 | [0.426011, 0.635903] |
| volume | lambda025 | 208 | 16 | 0.466669 | [0.362933, 0.574916] | 0.531126 | [0.426282, 0.635100] |
| volume | lambda05 | 208 | 16 | 0.484523 | [0.378042, 0.592065] | 0.536920 | [0.433607, 0.638992] |
| volume | lambda075 | 208 | 16 | 0.522683 | [0.418879, 0.625413] | 0.561032 | [0.463943, 0.655147] |
| volume | parageo16 | 208 | 16 | 0.582079 | [0.489197, 0.672176] | 0.605933 | [0.521360, 0.686239] |
| volume | random16 | 208 | 16 | 0.246831 | [0.077743, 0.436020] | 0.418094 | [0.277684, 0.542817] |

## ASR_le_0_20

| Family | Method | Cells | Sentences | Overall r | 95% interval | Within-sentence r | 95% interval |
|---|---|---:|---:|---:|---|---:|---|
| pace | full | 198 | 16 | 0.937166 | [0.912439, 0.957009] | 0.955728 | [0.933206, 0.972598] |
| pace | pca16 | 198 | 16 | 0.937316 | [0.912975, 0.956963] | 0.955491 | [0.933081, 0.972372] |
| pace | lambda025 | 198 | 16 | 0.935746 | [0.913582, 0.954219] | 0.955541 | [0.933012, 0.972485] |
| pace | lambda05 | 198 | 16 | 0.930540 | [0.911020, 0.948742] | 0.954577 | [0.931063, 0.972100] |
| pace | lambda075 | 198 | 16 | 0.911525 | [0.893894, 0.933081] | 0.946568 | [0.918408, 0.967470] |
| pace | parageo16 | 198 | 16 | 0.840126 | [0.812877, 0.885842] | 0.903536 | [0.855567, 0.938434] |
| pace | random16 | 198 | 16 | 0.703706 | [0.617775, 0.806585] | 0.837087 | [0.773050, 0.890447] |
| pitch | full | 198 | 16 | 0.459659 | [0.327237, 0.573917] | 0.504144 | [0.380052, 0.617344] |
| pitch | pca16 | 198 | 16 | 0.446701 | [0.311367, 0.563081] | 0.518350 | [0.387490, 0.633017] |
| pitch | lambda025 | 198 | 16 | 0.456368 | [0.327771, 0.568888] | 0.522578 | [0.391669, 0.637077] |
| pitch | lambda05 | 198 | 16 | 0.476023 | [0.356182, 0.581906] | 0.534942 | [0.407339, 0.646724] |
| pitch | lambda075 | 198 | 16 | 0.523163 | [0.421244, 0.615496] | 0.573515 | [0.457854, 0.673136] |
| pitch | parageo16 | 198 | 16 | 0.601733 | [0.530620, 0.673366] | 0.645193 | [0.562426, 0.714774] |
| pitch | random16 | 198 | 16 | 0.331962 | [0.212948, 0.467598] | 0.434978 | [0.277633, 0.568484] |
| volume | full | 198 | 16 | 0.503598 | [0.384087, 0.624004] | 0.579464 | [0.464067, 0.684555] |
| volume | pca16 | 198 | 16 | 0.513047 | [0.392986, 0.630918] | 0.582671 | [0.468992, 0.686859] |
| volume | lambda025 | 198 | 16 | 0.522869 | [0.399421, 0.641108] | 0.581448 | [0.468235, 0.685111] |
| volume | lambda05 | 198 | 16 | 0.538232 | [0.413149, 0.656463] | 0.584608 | [0.473759, 0.686440] |
| volume | lambda075 | 198 | 16 | 0.570251 | [0.451425, 0.681132] | 0.603101 | [0.499628, 0.697723] |
| volume | parageo16 | 198 | 16 | 0.619094 | [0.515197, 0.716425] | 0.638936 | [0.550678, 0.718858] |
| volume | random16 | 198 | 16 | 0.255820 | [0.072096, 0.464023] | 0.428653 | [0.276971, 0.561211] |

## Primary paired PG−PCA comparisons

| Family | Shared cells | Sentences | Δ within-sentence r | 95% interval | Bonferroni interval for 3 comparisons |
|---|---:|---:|---:|---|---|
| pace | 208 | 16 | -0.040198 | [-0.067162, -0.018099] | [-0.074245, -0.013871] |
| pitch | 208 | 16 | 0.131674 | [0.066473, 0.195835] | [0.052874, 0.210996] |
| volume | 208 | 16 | 0.074452 | [0.044410, 0.104289] | [0.038580, 0.110037] |

Percentile intervals use 10,000 paired sentence resamples; historical PG−PCA C2 uses 3-way Bonferroni, while the 24 lambda/acoustic comparisons use family-wide Bonferroni coverage. These are exploratory on previously inspected sentences, not confirmation. No p-value is fabricated.

If any bootstrap draw is undefined or fewer than two sentence clusters contribute, the interval is withheld and the reason is retained. No replacement draws are sampled.

Pace is log ASR words per total second, pitch is log median voiced F0, and volume is RMS dBFS. These retain the old A3 definitions. The high−low family axis is an acoustic probe, not a claim that the independent B interventions are opposite directions.

The prior A3 CSV, when supplied, is checked against recomputed point values and counts. It is never used to manufacture uncertainty without paired observations.

Only REPORT.md, SUMMARY.json, CORRELATIONS.csv and COMPARISONS.csv are aggregate publication candidates. Keep the protocol, pair arrays, ledgers and native paths private.


## Five-point λ grid acoustic comparisons (exploratory)

| Scope | Family | Comparison | Δ within-sentence r | 95% CI | Bonferroni CI (24 comparisons) |
|---|---|---|---:|---|---|
| all_panel | pace | quarter_minus_pca | 0.000802 | [0.000064, 0.001697] | [-0.000247, 0.002200] |
| all_panel | pace | half_minus_pca | 0.001280 | [-0.000982, 0.003844] | [-0.002122, 0.005375] |
| all_panel | pace | threequarter_minus_pca | -0.003325 | [-0.011161, 0.004260] | [-0.016117, 0.008515] |
| all_panel | pace | full_minus_pca | -0.040198 | [-0.067162, -0.018099] | [-0.086452, -0.008999] |
| all_panel | pace | half_minus_quarter | 0.000478 | [-0.001094, 0.002213] | [-0.001977, 0.003273] |
| all_panel | pace | threequarter_minus_half | -0.004606 | [-0.010419, 0.000620] | [-0.014349, 0.003381] |
| all_panel | pace | full_minus_threequarter | -0.036873 | [-0.056622, -0.021456] | [-0.070343, -0.015898] |
| all_panel | pace | full_minus_half | -0.041479 | [-0.066796, -0.021105] | [-0.084611, -0.013068] |
| all_panel | pitch | quarter_minus_pca | 0.005370 | [0.003008, 0.008504] | [0.002027, 0.010842] |
| all_panel | pitch | half_minus_pca | 0.019221 | [0.012626, 0.027359] | [0.009439, 0.033442] |
| all_panel | pitch | threequarter_minus_pca | 0.059947 | [0.038509, 0.083254] | [0.027585, 0.099288] |
| all_panel | pitch | full_minus_pca | 0.131674 | [0.066473, 0.195835] | [0.030861, 0.234135] |
| all_panel | pitch | half_minus_quarter | 0.013851 | [0.009301, 0.019127] | [0.007125, 0.022529] |
| all_panel | pitch | threequarter_minus_half | 0.040726 | [0.025211, 0.057026] | [0.017612, 0.067190] |
| all_panel | pitch | full_minus_threequarter | 0.071727 | [0.026759, 0.116009] | [0.001102, 0.141069] |
| all_panel | pitch | full_minus_half | 0.112453 | [0.052400, 0.172098] | [0.018506, 0.206592] |
| all_panel | volume | quarter_minus_pca | -0.000355 | [-0.002076, 0.001630] | [-0.002932, 0.002601] |
| all_panel | volume | half_minus_pca | 0.005438 | [0.000565, 0.010600] | [-0.001694, 0.012852] |
| all_panel | volume | threequarter_minus_pca | 0.029551 | [0.016435, 0.042446] | [0.009690, 0.047841] |
| all_panel | volume | full_minus_pca | 0.074452 | [0.044410, 0.104289] | [0.028655, 0.119107] |
| all_panel | volume | half_minus_quarter | 0.005794 | [0.002463, 0.009219] | [0.000881, 0.010527] |
| all_panel | volume | threequarter_minus_half | 0.024113 | [0.015177, 0.033050] | [0.010554, 0.037315] |
| all_panel | volume | full_minus_threequarter | 0.044901 | [0.027191, 0.062844] | [0.018705, 0.072249] |
| all_panel | volume | full_minus_half | 0.069013 | [0.042274, 0.095693] | [0.029760, 0.108962] |
| ASR_le_0_20 | pace | quarter_minus_pca | 0.000051 | [-0.000418, 0.000563] | [-0.000617, 0.000838] |
| ASR_le_0_20 | pace | half_minus_pca | -0.000914 | [-0.002499, 0.000743] | [-0.003286, 0.001654] |
| ASR_le_0_20 | pace | threequarter_minus_pca | -0.008922 | [-0.015766, -0.002904] | [-0.020192, 0.000161] |
| ASR_le_0_20 | pace | full_minus_pca | -0.051955 | [-0.078695, -0.030870] | [-0.097922, -0.022507] |
| ASR_le_0_20 | pace | half_minus_quarter | -0.000964 | [-0.002153, 0.000224] | [-0.002739, 0.000823] |
| ASR_le_0_20 | pace | threequarter_minus_half | -0.008009 | [-0.013426, -0.003482] | [-0.017188, -0.001498] |
| ASR_le_0_20 | pace | full_minus_threequarter | -0.043032 | [-0.063000, -0.027616] | [-0.077899, -0.021442] |
| ASR_le_0_20 | pace | full_minus_half | -0.051041 | [-0.076450, -0.031254] | [-0.095426, -0.023165] |
| ASR_le_0_20 | pitch | quarter_minus_pca | 0.004229 | [0.002527, 0.006078] | [0.001689, 0.007164] |
| ASR_le_0_20 | pitch | half_minus_pca | 0.016592 | [0.011323, 0.021991] | [0.008431, 0.025212] |
| ASR_le_0_20 | pitch | threequarter_minus_pca | 0.055166 | [0.035053, 0.075005] | [0.024826, 0.086660] |
| ASR_le_0_20 | pitch | full_minus_pca | 0.126843 | [0.061458, 0.190724] | [0.021625, 0.221941] |
| ASR_le_0_20 | pitch | half_minus_quarter | 0.012363 | [0.008427, 0.016320] | [0.006521, 0.018695] |
| ASR_le_0_20 | pitch | threequarter_minus_half | 0.038574 | [0.023290, 0.054028] | [0.015397, 0.062566] |
| ASR_le_0_20 | pitch | full_minus_threequarter | 0.071677 | [0.026227, 0.116331] | [-0.002704, 0.140197] |
| ASR_le_0_20 | pitch | full_minus_half | 0.110251 | [0.049722, 0.170283] | [0.012272, 0.200352] |
| ASR_le_0_20 | volume | quarter_minus_pca | -0.001223 | [-0.002406, 0.000298] | [-0.002988, 0.001119] |
| ASR_le_0_20 | volume | half_minus_pca | 0.001937 | [-0.001369, 0.006020] | [-0.002970, 0.008161] |
| ASR_le_0_20 | volume | threequarter_minus_pca | 0.020429 | [0.009100, 0.033661] | [0.004199, 0.040757] |
| ASR_le_0_20 | volume | full_minus_pca | 0.056265 | [0.026562, 0.089189] | [0.013842, 0.108556] |
| ASR_le_0_20 | volume | half_minus_quarter | 0.003160 | [0.000727, 0.006043] | [-0.000326, 0.007631] |
| ASR_le_0_20 | volume | threequarter_minus_half | 0.018493 | [0.009796, 0.028170] | [0.006080, 0.033973] |
| ASR_le_0_20 | volume | full_minus_threequarter | 0.035835 | [0.017377, 0.055984] | [0.009512, 0.067810] |
| ASR_le_0_20 | volume | full_minus_half | 0.054328 | [0.027236, 0.084019] | [0.015455, 0.101675] |

## Same-PCA-endpoint comparison for λ=0, 0.25, 0.5, 0.75, 1

| λ | Original A cosine | Original A margin | A1 alignment | A1 margin | Sentence energy retained | Reading energy retained |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.214903 | 0.263625 | 0.379077 | 0.454484 | 0.107364 | 0.859195 |
| 0.25 | 0.215791 | 0.263495 | 0.379951 | 0.454606 | 0.097075 | 0.844479 |
| 0.5 | 0.217416 | 0.263174 | 0.382798 | 0.455816 | 0.083547 | 0.788499 |
| 0.75 | 0.220764 | 0.263427 | 0.393020 | 0.461640 | 0.066713 | 0.665536 |
| 1 | 0.226469 | 0.264574 | 0.419206 | 0.475914 | 0.051903 | 0.485070 |

## Paired λ comparison across original A, A1 alignment/margin, energy

| Comparison | Endpoint | Difference | Source-bootstrap 95% CI |
|---|---|---:|---|
| quarter_minus_pca | a_original_margin | -0.000130 | [-0.00144774361355747, 0.0011618973106265428] |
| quarter_minus_pca | a_original_cosine | 0.000888 | [-0.00028703010588083564, 0.0022798045093022257] |
| quarter_minus_pca | a1_alignment | 0.000874 | [-0.0006420434858468846, 0.002353446221765064] |
| quarter_minus_pca | a1_margin | 0.000122 | [-0.0013647036103006363, 0.0016346581987189935] |
| quarter_minus_pca | sentence_energy_retention | -0.010290 | [-0.013984012414305887, -0.006597475435085171] |
| quarter_minus_pca | reading_energy_retention | -0.014716 | [-0.016445234646815108, -0.011718710357867146] |
| quarter_minus_pca | residual_energy_retention | -0.010650 | [-0.013017597394789426, -0.007945628427329245] |
| quarter_minus_pca | total_energy_retention | -0.010807 | [-0.013169521585011237, -0.00847638689718492] |
| half_minus_pca | a_original_margin | -0.000450 | [-0.003749840644405044, 0.0027652585883342017] |
| half_minus_pca | a_original_cosine | 0.002512 | [-0.0003649828771270771, 0.005885068211466122] |
| half_minus_pca | a1_alignment | 0.003722 | [-0.0005925118245451453, 0.007883412877900637] |
| half_minus_pca | a1_margin | 0.001332 | [-0.002386883806335755, 0.0051612736823988346] |
| half_minus_pca | sentence_energy_retention | -0.023817 | [-0.03289683464369134, -0.015008966500435643] |
| half_minus_pca | reading_energy_retention | -0.070696 | [-0.07266775953032138, -0.059117512012189795] |
| half_minus_pca | residual_energy_retention | -0.043915 | [-0.05001911792386997, -0.036595414209186446] |
| half_minus_pca | total_energy_retention | -0.034242 | [-0.0407732919177188, -0.028568280931812864] |
| threequarter_minus_pca | a_original_margin | -0.000198 | [-0.008079191901193106, 0.007600785024755461] |
| threequarter_minus_pca | a_original_cosine | 0.005861 | [-0.00230186232580362, 0.014046418394550645] |
| threequarter_minus_pca | a1_alignment | 0.013943 | [0.002471702138803166, 0.02509284969859944] |
| threequarter_minus_pca | a1_margin | 0.007157 | [-0.000929332240351827, 0.015537778170657221] |
| threequarter_minus_pca | sentence_energy_retention | -0.040651 | [-0.05711100065352656, -0.024869696821827842] |
| threequarter_minus_pca | reading_energy_retention | -0.193659 | [-0.19685848268795142, -0.16123002084462829] |
| threequarter_minus_pca | residual_energy_retention | -0.113242 | [-0.12535381933424733, -0.098474561660299] |
| threequarter_minus_pca | total_energy_retention | -0.076801 | [-0.09057663342662796, -0.06592945130282503] |
| full_minus_pca | a_original_margin | 0.000949 | [-0.018737352842913505, 0.020354955816968414] |
| full_minus_pca | a_original_cosine | 0.011566 | [-0.01280532116198204, 0.032479705401707235] |
| full_minus_pca | a1_alignment | 0.040129 | [0.011696677858815452, 0.06818128452586462] |
| full_minus_pca | a1_margin | 0.021430 | [0.0034562327852097484, 0.039679606656924285] |
| full_minus_pca | sentence_energy_retention | -0.055461 | [-0.07847449265140458, -0.03335208132074886] |
| full_minus_pca | reading_energy_retention | -0.374126 | [-0.3791252449185277, -0.3093251048462761] |
| full_minus_pca | residual_energy_retention | -0.212420 | [-0.23387408889634997, -0.1873866080732981] |
| full_minus_pca | total_energy_retention | -0.132503 | [-0.1561680301037384, -0.11559609445938886] |
| half_minus_quarter | a_original_margin | -0.000320 | [-0.0023980237922070807, 0.0017278805257714745] |
| half_minus_quarter | a_original_cosine | 0.001625 | [-0.0002813035767231927, 0.0037409362396104953] |
| half_minus_quarter | a1_alignment | 0.002847 | [-3.335696248257292e-05, 0.005590287059410951] |
| half_minus_quarter | a1_margin | 0.001210 | [-0.0010575196533891883, 0.0035676942550703296] |
| half_minus_quarter | sentence_energy_retention | -0.013528 | [-0.0190031462799734, -0.00827100548784871] |
| half_minus_quarter | reading_energy_retention | -0.055980 | [-0.05686297836833522, -0.046969565312719334] |
| half_minus_quarter | residual_energy_retention | -0.033264 | [-0.037151780840794256, -0.02845811214482951] |
| half_minus_quarter | total_energy_retention | -0.023435 | [-0.027720896353675032, -0.019871837368624846] |
| threequarter_minus_half | a_original_margin | 0.000252 | [-0.004843206928194866, 0.005306358664133531] |
| threequarter_minus_half | a_original_cosine | 0.003349 | [-0.0027823174006118005, 0.008781971044009398] |
| threequarter_minus_half | a1_alignment | 0.010222 | [0.0027661290592544546, 0.017548827144733783] |
| threequarter_minus_half | a1_margin | 0.005824 | [0.001027864107932992, 0.01071598877966256] |
| threequarter_minus_half | sentence_energy_retention | -0.016834 | [-0.024477895133726384, -0.009571977150493327] |
| threequarter_minus_half | reading_energy_retention | -0.122963 | [-0.12491359925127332, -0.10121154885718422] |
| threequarter_minus_half | residual_energy_retention | -0.069328 | [-0.07641662034713695, -0.0612110618010305] |
| threequarter_minus_half | total_energy_retention | -0.042559 | [-0.050536811520940514, -0.03695511319849762] |
| full_minus_threequarter | a_original_margin | 0.001147 | [-0.011098361242475133, 0.013373407080616231] |
| full_minus_threequarter | a_original_cosine | 0.005705 | [-0.011079386973744072, 0.019105586099479554] |
| full_minus_threequarter | a1_alignment | 0.026186 | [0.008579289475748823, 0.04352939580831966] |
| full_minus_threequarter | a1_margin | 0.014273 | [0.003553210436170727, 0.02476715312644472] |
| full_minus_threequarter | sentence_energy_retention | -0.014810 | [-0.02243772590204933, -0.007730459002890034] |
| full_minus_threequarter | reading_energy_retention | -0.180467 | [-0.18314425853080482, -0.146942842650607] |
| full_minus_threequarter | residual_energy_retention | -0.099178 | [-0.11004437843841432, -0.08763513275553877] |
| full_minus_threequarter | total_energy_retention | -0.055702 | [-0.06667710173606385, -0.04881924475225257] |
| full_minus_half | a_original_margin | 0.001400 | [-0.015927984000478304, 0.01856329419796222] |
| full_minus_half | a_original_cosine | 0.009053 | [-0.013639409680167473, 0.027801243702280803] |
| full_minus_half | a1_alignment | 0.036408 | [0.011542908531684272, 0.060997426714284604] |
| full_minus_half | a1_margin | 0.020097 | [0.0047071964006364896, 0.03543158863120649] |
| full_minus_half | sentence_energy_retention | -0.031644 | [-0.046845355088697464, -0.01748828380122182] |
| full_minus_half | reading_energy_retention | -0.303430 | [-0.30795596488586424, -0.24832906590405443] |
| full_minus_half | residual_energy_retention | -0.168506 | [-0.1863090543195374, -0.1489374248389542] |
| full_minus_half | total_energy_retention | -0.098261 | [-0.11700886764253303, -0.08588858540462084] |

The original A metric pairs previously unseen TEST sentences; A1 uses TRAIN templates to score the 16 complete TEST sentences. C2 Pearson r uses actual measured F0/pace/RMS on 208 feature-panel cells; 198-cell ASR filtering is sensitivity only.
Energy fractions are relative to the same Full KV baseline for all λ values. Bootstrap intervals are exploratory and cluster by source sentence, not audio cell. Reading-energy retention is not an independently verified pure paralinguistic signal.
Comparisons are not pre-registered confirmation: lambda 0.25/0.75 were added after viewing existing results; do not choose an optimum from this test panel.
The original 80-way experiment used a different eight-sentence protocol and had no matched PCA/half-λ evaluation; it is NOT reconstructed from these 12-attribute records.
No claim of improved free-generation control follows from these analyses.

Published baseline checks: {'status': 'published_C1_C2_half_lambda_endpoints_matched', 'matched_C1_methods': 3, 'matched_C2_legacy_cells': 96, 'matched_half_acoustic_cells': 24}
