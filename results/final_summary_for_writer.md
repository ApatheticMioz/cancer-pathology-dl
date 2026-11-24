# Final registry — summary for the paper writer

_Generated 2026-11-24T19:01:09 · schema v2 · registry sha256 `37508ea64eecff8402e0bbe47c10d1c914c8234e9e7cade9f31c078191297219`_  
Inference protocol: pooled outer-fold **cluster-level** bootstrap (10,000 resamples; TCGA by patient_id, image-level datasets by sample) + fold-level mean±SD + **paired** tests vs declared `control_id` (exact McNemar, paired Wilcoxon, paired bootstrap Δ CI).


## Campaign I (reconciled)

- k-fold campaigns: **27** (27 with per-fold per-slice archives)
- single-split run dirs with per-slice dice: 32
- kfold_*.json bundles byte-identical across archives: 27/27
- **Absent-class theorem:** CONFIRMED: pooled 5-fold g1_panda_vgg16 rho=0.916698 gives theorem batch-level Dice = 84.3639% vs paper 84.39% (|diff|=0.0261%, within 0.1 pct). Sample-level dice_all1=0.9860 and positive-only=0.8324 are consistent with the paper's 98.75%/83.33% family.
- **Runs 03 vs 20 forensics:** args identical = True; single-split max|Δdice|=0.1669 (n_empty_pred_diff=16), 5-fold per-slice archives: fold1 r=1.000000, fold2 r=1.000000, fold3 r=1.000000, fold4 r=1.000000, fold5 r=1.000000

| collapsed PANDA k-fold run | ρ (empty-GT) | q_empty | dice_all_empty1 | dice_pos_only |
|---|---|---|---|---|
| canonical_gradnorm | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g1_panda_mobilenet_v2 | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g1_panda_vgg16 | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g2_panda_mobilenet_v2 | 0.9167 | 0.9956 | 0.9854 | 0.8322 |
| g2_panda_vgg16 | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g4_panda_isolate_gn | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g4_panda_isolate_lr | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g4_panda_lambda_10_1 | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g4_panda_lambda_1_1 | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g4_panda_lambda_1_10 | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g4_panda_lambda_5_1 | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g5_panda_nomacenko | 0.9167 | 1.0000 | 0.9860 | 0.8324 |
| g5_panda_noskip | 0.9167 | 0.9964 | 0.9855 | 0.8324 |

## Macenko spectral/texture audit

Pairs: PANDA 10516, PanNuke 7901 · native dims {'512x512': 10516, '256x256': 7901} · resized-for-parity: 0

| stratum | n | metric | raw mean | mac mean | med rel % | Wilcoxon p | d_z |
|---|---|---|---|---|---|---|---|
| panda_overall | 10516 | laplacian_var | 514.9 | 3261 | 432.76 | 0.0e+00 | 1.430 |
| panda_overall | 10516 | fft_hf_ratio | 0.998 | 0.9975 | -0.07 | 1.1e-265 | -0.323 |
| panda_overall | 10516 | glcm_contrast | 0.2816 | 0.7262 | 109.54 | 0.0e+00 | 1.113 |
| panda_overall | 10516 | glcm_homogeneity | 0.9279 | 0.8842 | -1.19 | 0.0e+00 | -0.880 |
| panda_overall | 10516 | glcm_dissimilarity | 0.009084 | 0.02342 | 109.54 | 0.0e+00 | 1.113 |
| panda_overall | 10516 | glcm_entropy | 1.067 | 1.555 | 15.58 | 0.0e+00 | 0.858 |
| panda_overall | 10516 | od_var_total | 0.06864 | 2.353 | 4035.56 | 0.0e+00 | 2.254 |
| panda_karolinska | 5456 | laplacian_var | 486.6 | 1863 | 274.87 | 0.0e+00 | 2.038 |
| panda_karolinska | 5456 | fft_hf_ratio | 0.9968 | 0.9967 | 0.0 | 2.7e-01 | -0.047 |
| panda_karolinska | 5456 | glcm_contrast | 0.1692 | 0.2859 | 67.46 | 0.0e+00 | 1.890 |
| panda_karolinska | 5456 | glcm_homogeneity | 0.966 | 0.964 | -0.17 | 6.5e-189 | -0.426 |
| panda_karolinska | 5456 | glcm_dissimilarity | 0.005457 | 0.009223 | 67.46 | 0.0e+00 | 1.890 |
| panda_karolinska | 5456 | glcm_entropy | 0.4661 | 0.4899 | 4.45 | 0.0e+00 | 0.642 |
| panda_karolinska | 5456 | od_var_total | 0.05194 | 1.66 | 3787.26 | 0.0e+00 | 8.545 |
| panda_radboud | 5060 | laplacian_var | 545.3 | 4770 | 846.08 | 0.0e+00 | 2.454 |
| panda_radboud | 5060 | fft_hf_ratio | 0.9993 | 0.9983 | -0.09 | 0.0e+00 | -1.178 |
| panda_radboud | 5060 | glcm_contrast | 0.4028 | 1.201 | 199.88 | 0.0e+00 | 2.707 |
| panda_radboud | 5060 | glcm_homogeneity | 0.8869 | 0.7981 | -9.46 | 0.0e+00 | -2.560 |
| panda_radboud | 5060 | glcm_dissimilarity | 0.01299 | 0.03874 | 199.88 | 0.0e+00 | 2.707 |
| panda_radboud | 5060 | glcm_entropy | 1.715 | 2.702 | 53.77 | 0.0e+00 | 2.280 |
| panda_radboud | 5060 | od_var_total | 0.08665 | 3.099 | 4307.56 | 0.0e+00 | 2.910 |
| panda_grade0 | 2873 | laplacian_var | 482.3 | 3112 | 392.05 | 0.0e+00 | 1.305 |
| panda_grade0 | 2873 | fft_hf_ratio | 0.9976 | 0.9967 | -0.09 | 7.6e-149 | -0.522 |
| panda_grade0 | 2873 | glcm_contrast | 0.2265 | 0.5843 | 88.19 | 0.0e+00 | 0.934 |
| panda_grade0 | 2873 | glcm_homogeneity | 0.9461 | 0.9156 | -0.45 | 4.7e-262 | -0.671 |
| panda_grade0 | 2873 | glcm_dissimilarity | 0.007306 | 0.01885 | 88.19 | 0.0e+00 | 0.934 |
| panda_grade0 | 2873 | glcm_entropy | 0.8143 | 1.191 | 7.83 | 0.0e+00 | 0.641 |
| panda_grade0 | 2873 | od_var_total | 0.06152 | 2.309 | 3716.49 | 0.0e+00 | 1.880 |
| panda_grade1 | 2616 | laplacian_var | 518.7 | 2715 | 323.23 | 0.0e+00 | 1.317 |
| panda_grade1 | 2616 | fft_hf_ratio | 0.9975 | 0.9973 | -0.04 | 1.0e-12 | -0.118 |
| panda_grade1 | 2616 | glcm_contrast | 0.2427 | 0.5576 | 81.7 | 0.0e+00 | 0.907 |
| panda_grade1 | 2616 | glcm_homogeneity | 0.9422 | 0.9153 | -0.42 | 1.2e-231 | -0.637 |
| panda_grade1 | 2616 | glcm_dissimilarity | 0.007829 | 0.01799 | 81.7 | 0.0e+00 | 0.907 |
| panda_grade1 | 2616 | glcm_entropy | 0.8423 | 1.141 | 8.99 | 1.2e-301 | 0.630 |
| panda_grade1 | 2616 | od_var_total | 0.06214 | 2.073 | 4138.31 | 0.0e+00 | 2.331 |
| panda_grade2 | 1341 | laplacian_var | 563.4 | 3394 | 399.33 | 8.4e-221 | 1.376 |
| panda_grade2 | 1341 | fft_hf_ratio | 0.998 | 0.9976 | -0.07 | 9.9e-25 | -0.270 |
| panda_grade2 | 1341 | glcm_contrast | 0.3076 | 0.7682 | 108.95 | 8.8e-221 | 1.112 |
| panda_grade2 | 1341 | glcm_homogeneity | 0.9224 | 0.8777 | -2.48 | 3.9e-168 | -0.910 |
| panda_grade2 | 1341 | glcm_dissimilarity | 0.009924 | 0.02478 | 108.95 | 8.8e-221 | 1.112 |
| panda_grade2 | 1341 | glcm_entropy | 1.116 | 1.609 | 20.63 | 4.4e-186 | 0.902 |
| panda_grade2 | 1341 | od_var_total | 0.07236 | 2.261 | 3940.8 | 8.4e-221 | 2.600 |
| panda_grade3 | 1226 | laplacian_var | 583.1 | 3895 | 562.01 | 4.7e-202 | 1.813 |
| panda_grade3 | 1226 | fft_hf_ratio | 0.9987 | 0.9981 | -0.08 | 6.8e-57 | -0.429 |
| panda_grade3 | 1226 | glcm_contrast | 0.3753 | 0.9925 | 152.54 | 5.7e-202 | 1.590 |
| panda_grade3 | 1226 | glcm_homogeneity | 0.8997 | 0.8327 | -7.96 | 5.8e-189 | -1.381 |
| panda_grade3 | 1226 | glcm_dissimilarity | 0.01211 | 0.03201 | 152.54 | 5.7e-202 | 1.590 |
| panda_grade3 | 1226 | glcm_entropy | 1.467 | 2.187 | 41.64 | 3.5e-194 | 1.333 |
| panda_grade3 | 1226 | od_var_total | 0.08588 | 2.555 | 3799.21 | 4.7e-202 | 2.791 |
| panda_grade4 | 1245 | laplacian_var | 477.1 | 3424 | 553.83 | 3.7e-205 | 1.548 |
| panda_grade4 | 1245 | fft_hf_ratio | 0.9983 | 0.998 | -0.06 | 7.4e-18 | -0.188 |
| panda_grade4 | 1245 | glcm_contrast | 0.3065 | 0.8412 | 147.19 | 3.7e-205 | 1.328 |
| panda_grade4 | 1245 | glcm_homogeneity | 0.9156 | 0.8582 | -6.54 | 3.2e-179 | -1.110 |
| panda_grade4 | 1245 | glcm_dissimilarity | 0.009886 | 0.02714 | 147.19 | 3.7e-205 | 1.328 |
| panda_grade4 | 1245 | glcm_entropy | 1.275 | 1.907 | 37.05 | 2.6e-193 | 1.097 |
| panda_grade4 | 1245 | od_var_total | 0.071 | 2.6 | 4927.52 | 3.7e-205 | 2.405 |
| panda_grade5 | 1215 | laplacian_var | 500 | 3841 | 680.12 | 2.9e-200 | 1.872 |
| panda_grade5 | 1215 | fft_hf_ratio | 0.9988 | 0.9982 | -0.07 | 2.2e-66 | -0.489 |
| panda_grade5 | 1215 | glcm_contrast | 0.3468 | 0.9915 | 178.18 | 3.3e-200 | 1.749 |
| panda_grade5 | 1215 | glcm_homogeneity | 0.9013 | 0.8285 | -8.32 | 1.2e-190 | -1.527 |
| panda_grade5 | 1215 | glcm_dissimilarity | 0.01119 | 0.03198 | 178.18 | 3.3e-200 | 1.749 |
| panda_grade5 | 1215 | glcm_entropy | 1.477 | 2.244 | 47.25 | 7.8e-193 | 1.474 |
| panda_grade5 | 1215 | od_var_total | 0.07555 | 2.701 | 4125.33 | 2.9e-200 | 2.905 |
| pannuke_overall | 7901 | laplacian_var | 198.3 | 5415 | 2770.11 | 0.0e+00 | 0.985 |
| pannuke_overall | 7901 | fft_hf_ratio | 1 | 0.9946 | -0.36 | 0.0e+00 | -1.081 |
| pannuke_overall | 7901 | glcm_contrast | 0.9678 | 1.888 | 70.41 | 0.0e+00 | 1.006 |
| pannuke_overall | 7901 | glcm_homogeneity | 0.6313 | 0.5529 | -11.21 | 0.0e+00 | -0.753 |
| pannuke_overall | 7901 | glcm_dissimilarity | 0.03122 | 0.06089 | 70.41 | 0.0e+00 | 1.006 |
| pannuke_overall | 7901 | glcm_entropy | 4.355 | 4.868 | 9.55 | 0.0e+00 | 0.784 |
| pannuke_overall | 7901 | od_var_total | 0.2758 | 1.711 | 596.52 | 0.0e+00 | 1.477 |

## Campaign II (controlled, inner_val_outer_test)

Runs: 0 found · 0 complete (5/5 folds) · 0 partial


## Integrity
2 input artifacts checksummed (sha256). Registry self-hash: `37508ea64eecff8402e0bbe47c10d1c914c8234e9e7cade9f31c078191297219`
