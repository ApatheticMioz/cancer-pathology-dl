# Final registry — summary for the paper writer

_Generated 2026-11-26T23:30:58 · schema v2 · registry sha256 `c6079d6c9f61e647b6bd8a00f15c3d68c1c3ad12639bdec556e2253e67334751`_  
Inference protocol: pooled outer-fold **cluster-level** bootstrap (10,000 resamples; TCGA by patient_id, image-level datasets by sample) + fold-level mean±SD + **paired** tests vs declared `control_id` (exact McNemar, paired Wilcoxon, paired bootstrap Δ CI).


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

Runs: 45 found · 45 complete (5/5 folds) · 0 partial


### Block A — Core Multi-Task vs Single-Task Matrix (24 configs)

| dataset | encoder | task_mode | status | Acc (95% CI) | Macro-F1 | QWK | Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | @best cos_sim | conflict_rate | Paired Δ vs joint (95% CI, p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tcga | mobilenet_v2 | joint | complete | 0.9486 [0.9351, 0.9605] | 0.9436 | n/a | 0.6900 [0.6492, 0.7284] | 0.9761 | 0.8761 | 0.090 | 0.23 | — (control) |
| tcga | mobilenet_v2 | cls_only | complete | 0.9290 [0.9124, 0.9436] | 0.9216 | n/a | 0.0665 [0.0601, 0.0728] | 0.0000 | 0.0232 | n/a | n/a | Δacc -0.0196 [-0.0289, -0.0113] (p=1.22e-08); Δdice_fg -0.6235 [-0.6601, -0.5843] (p=1.10e-216) |
| tcga | mobilenet_v2 | seg_only | complete | 0.3935 [0.3696, 0.4179] | 0.3735 | n/a | 0.7688 [0.7372, 0.7967] | 0.9570 | 0.8912 | n/a | n/a | Δacc -0.5551 [-0.5816, -0.5284] (p=0.00e+00); Δdice_fg +0.0788 [+0.0601, +0.0993] (p=7.36e-110) |
| tcga | vgg16 | joint | complete | 0.9366 [0.9210, 0.9507] | 0.9302 | n/a | 0.7389 [0.6994, 0.7736] | 0.9484 | 0.8752 | 0.176 | 0.28 | — (control) |
| tcga | vgg16 | cls_only | complete | 0.9242 [0.9050, 0.9414] | 0.9177 | n/a | 0.0405 [0.0358, 0.0450] | 0.0000 | 0.0141 | n/a | n/a | Δacc -0.0125 [-0.0281, +0.0014] (p=2.86e-03); Δdice_fg -0.6985 [-0.7321, -0.6604] (p=4.22e-218) |
| tcga | vgg16 | seg_only | complete | 0.3212 [0.2975, 0.3453] | 0.2437 | n/a | 0.7676 [0.7276, 0.8009] | 0.9652 | 0.8961 | n/a | n/a | Δacc -0.6154 [-0.6424, -0.5878] (p=0.00e+00); Δdice_fg +0.0286 [+0.0075, +0.0508] (p=1.08e-32) |
| siim | mobilenet_v2 | joint | complete | 0.8333 [0.8263, 0.8402] | 0.7888 | n/a | 0.0068 [0.0052, 0.0086] | 0.9823 | 0.7649 | 0.227 | 0.07 | — (control) |
| siim | mobilenet_v2 | cls_only | complete | 0.8309 [0.8241, 0.8379] | 0.7832 | n/a | 0.0281 [0.0269, 0.0294] | 0.0000 | 0.0063 | n/a | n/a | Δacc -0.0023 [-0.0082, +0.0036] (p=4.45e-01); Δdice_fg +0.0213 [+0.0192, +0.0233] (p=1.08e-301) |
| siim | mobilenet_v2 | seg_only | complete | 0.2889 [0.2803, 0.2973] | 0.2792 | n/a | 0.2005 [0.1888, 0.2120] | 0.9561 | 0.7877 | n/a | n/a | Δacc -0.5444 [-0.5553, -0.5335] (p=0.00e+00); Δdice_fg +0.1936 [+0.1822, +0.2048] (p=2.64e-171) |
| siim | vgg16 | joint | complete | 0.8352 [0.8282, 0.8422] | 0.7909 | n/a | 0.0779 [0.0711, 0.0851] | 0.9724 | 0.7731 | 0.342 | 0.05 | — (control) |
| siim | vgg16 | cls_only | complete | 0.8312 [0.8242, 0.8382] | 0.7853 | n/a | 0.0288 [0.0276, 0.0301] | 0.0000 | 0.0064 | n/a | n/a | Δacc -0.0040 [-0.0102, +0.0022] (p=2.07e-01); Δdice_fg -0.0492 [-0.0561, -0.0424] (p=7.36e-25) |
| siim | vgg16 | seg_only | complete | 0.2228 [0.2150, 0.2306] | 0.1822 | n/a | 0.2498 [0.2378, 0.2622] | 0.9460 | 0.7908 | n/a | n/a | Δacc -0.6125 [-0.6231, -0.6020] (p=0.00e+00); Δdice_fg +0.1718 [+0.1609, +0.1828] (p=5.31e-160) |
| panda | mobilenet_v2 | joint | complete | 0.4446 [0.4351, 0.4540] | 0.4131 | 0.5787 | 0.4233 [0.4184, 0.4282] | 0.2500 | 0.7011 | 0.201 | 0.00 | — (control) |
| panda | mobilenet_v2 | cls_only | complete | 0.4336 [0.4242, 0.4431] | 0.3978 | 0.5719 | 0.0569 [0.0563, 0.0575] | 0.0000 | 0.0287 | n/a | n/a | Δacc -0.0109 [-0.0203, -0.0018] (p=2.09e-02); Δdice_fg -0.3664 [-0.3713, -0.3615] (p=0.00e+00) |
| panda | mobilenet_v2 | seg_only | complete | 0.2140 [0.2062, 0.2218] | 0.0934 | -0.0859 | 0.4408 [0.4359, 0.4457] | 0.2500 | 0.7088 | n/a | n/a | Δacc -0.2306 [-0.2423, -0.2192] (p=8.23e-314); Δdice_fg +0.0175 [+0.0153, +0.0197] (p=1.39e-251) |
| panda | vgg16 | joint | complete | 0.4511 [0.4418, 0.4607] | 0.4090 | 0.6161 | 0.4336 [0.4286, 0.4385] | 0.2500 | 0.7057 | 0.278 | 0.05 | — (control) |
| panda | vgg16 | cls_only | complete | 0.4438 [0.4344, 0.4532] | 0.4065 | 0.6131 | 0.0249 [0.0244, 0.0253] | 0.0000 | 0.0538 | n/a | n/a | Δacc -0.0073 [-0.0166, +0.0019] (p=1.23e-01); Δdice_fg -0.4087 [-0.4134, -0.4040] (p=0.00e+00) |
| panda | vgg16 | seg_only | complete | 0.1634 [0.1561, 0.1704] | 0.1360 | 0.0370 | 0.4485 [0.4435, 0.4534] | 0.2500 | 0.7114 | n/a | n/a | Δacc -0.2878 [-0.3004, -0.2757] (p=0.00e+00); Δdice_fg +0.0149 [+0.0129, +0.0169] (p=1.51e-250) |
| pannuke | mobilenet_v2 | joint | complete | 0.9882 [0.9858, 0.9906] | 0.9839 | n/a | 0.5997 [0.5952, 0.6043] | 0.7259 | 0.7674 | 0.022 | 0.17 | — (control) |
| pannuke | mobilenet_v2 | cls_only | complete | 0.9787 [0.9756, 0.9819] | 0.9691 | n/a | 0.0590 [0.0579, 0.0601] | 0.0000 | 0.0901 | n/a | n/a | Δacc -0.0095 [-0.0129, -0.0062] (p=2.48e-08); Δdice_fg -0.5407 [-0.5452, -0.5362] (p=0.00e+00) |
| pannuke | mobilenet_v2 | seg_only | complete | 0.0634 [0.0581, 0.0689] | 0.0240 | n/a | 0.5937 [0.5893, 0.5984] | 0.7493 | 0.7696 | n/a | n/a | Δacc -0.9248 [-0.9306, -0.9189] (p=0.00e+00); Δdice_fg -0.0060 [-0.0084, -0.0035] (p=1.70e-04) |
| pannuke | vgg16 | joint | complete | 0.9656 [0.9615, 0.9695] | 0.9494 | n/a | 0.5978 [0.5933, 0.6023] | 0.7668 | 0.7625 | 0.057 | 0.45 | — (control) |
| pannuke | vgg16 | cls_only | complete | 0.9546 [0.9500, 0.9591] | 0.9325 | n/a | 0.0455 [0.0442, 0.0469] | 0.0000 | 0.0175 | n/a | n/a | Δacc -0.0110 [-0.0159, -0.0059] (p=1.63e-05); Δdice_fg -0.5523 [-0.5568, -0.5478] (p=0.00e+00) |
| pannuke | vgg16 | seg_only | complete | 0.0361 [0.0320, 0.0402] | 0.0273 | n/a | 0.6048 [0.6002, 0.6095] | 0.7318 | 0.7786 | n/a | n/a | Δacc -0.9295 [-0.9355, -0.9236] (p=0.00e+00); Δdice_fg +0.0070 [+0.0040, +0.0099] (p=1.89e-15) |

### Block B — SIIM Empty-Slice Loss Ablations vs Joint Controls

| run_id | encoder | seg_loss | control | status | Acc (95% CI) | Macro-F1 | Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | Δacc vs joint [95% CI] (p) | Δdice_fg vs joint [95% CI] (p) | Δdice_empty1 vs joint [95% CI] (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| siim_mobilenet_v2_joint | mobilenet_v2 | default | None | complete | 0.8333 [0.8263, 0.8402] | 0.7888 | 0.0068 [0.0052, 0.0086] | 0.9823 | 0.7649 | — (control) | — (control) | — (control) |
| siim_mobilenet_v2_bce_dice | mobilenet_v2 | bce_dice | siim_mobilenet_v2_joint | complete | 0.8400 [0.8331, 0.8470] | 0.7955 | 0.3171 [0.3050, 0.3297] | 0.9066 | 0.7752 | +0.0067 [+0.0011, +0.0125] (p=2.31e-02) | +0.3103 [+0.2983, +0.3229] (p=1.74e-248) | +0.0103 [+0.0036, +0.0170] (p=3.03e-01) |
| siim_mobilenet_v2_focal_tversky | mobilenet_v2 | focal_tversky | siim_mobilenet_v2_joint | complete | 0.8413 [0.8345, 0.8481] | 0.7971 | 0.3466 [0.3349, 0.3585] | 0.8819 | 0.7626 | +0.0081 [+0.0022, +0.0140] (p=8.88e-03) | +0.3397 [+0.3281, +0.3516] (p=1.59e-281) | -0.0023 [-0.0095, +0.0050] (p=3.16e-06) |
| siim_vgg16_joint | vgg16 | default | None | complete | 0.8352 [0.8282, 0.8422] | 0.7909 | 0.0779 [0.0711, 0.0851] | 0.9724 | 0.7731 | — (control) | — (control) | — (control) |
| siim_vgg16_bce_dice | vgg16 | bce_dice | siim_vgg16_joint | complete | 0.8413 [0.8344, 0.8482] | 0.7987 | 0.3745 [0.3618, 0.3872] | 0.9014 | 0.7840 | +0.0061 [+0.0001, +0.0120] (p=4.29e-02) | +0.2966 [+0.2848, +0.3082] (p=5.50e-260) | +0.0109 [+0.0047, +0.0172] (p=1.67e-02) |
| siim_vgg16_focal_tversky | vgg16 | focal_tversky | siim_vgg16_joint | complete | 0.8244 [0.8174, 0.8315] | 0.7856 | 0.3840 [0.3723, 0.3963] | 0.8840 | 0.7726 | -0.0109 [-0.0169, -0.0050] (p=4.16e-04) | +0.3061 [+0.2947, +0.3178] (p=9.80e-271) | -0.0004 [-0.0069, +0.0061] (p=2.02e-01) |

### Block C — Optimization Dynamics vs Static Joint Controls

| run_id | dataset | grad_method | control | status | Acc (95% CI) | Macro-F1 | QWK | Dice_pos/fg (95% CI) | final_w_seg | final_w_cls | cos_sim (all / @best) | conflict_rate (all / @best) | Δacc [95% CI] (p) | Δdice_fg [95% CI] (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| panda_vgg16_joint | panda | static | None | complete | 0.4511 [0.4418, 0.4607] | 0.4090 | 0.6161 | 0.4336 [0.4286, 0.4385] | 5.000 | 1.000 | 0.213 / 0.278 | 0.15 / 0.05 | — (control) | — (control) |
| panda_vgg16_gradnorm_param | panda | gradnorm_param | panda_vgg16_joint | complete | 0.4380 [0.4286, 0.4477] | 0.3957 | 0.6040 | 0.4281 [0.4232, 0.4329] | 1.430 | 0.570 | 0.202 / 0.233 | 0.18 / 0.12 | -0.0131 [-0.0217, -0.0047] (p=2.98e-03) | -0.0055 [-0.0072, -0.0038] (p=1.76e-45) |
| panda_vgg16_gradnorm_canon | panda | gradnorm_canon | panda_vgg16_joint | complete | 0.4450 [0.4356, 0.4545] | 0.4061 | 0.6119 | 0.4283 [0.4234, 0.4332] | 0.916 | 1.084 | 0.186 / 0.213 | 0.19 / 0.15 | -0.0061 [-0.0144, +0.0023] (p=1.60e-01) | -0.0053 [-0.0067, -0.0040] (p=3.69e-136) |
| panda_vgg16_pcgrad | panda | pcgrad | panda_vgg16_joint | complete | 0.4606 [0.4513, 0.4701] | 0.4202 | 0.6181 | 0.4371 [0.4322, 0.4421] | 5.000 | 1.000 | 0.212 / 0.268 | 0.16 / 0.05 | +0.0095 [+0.0009, +0.0181] (p=3.49e-02) | +0.0035 [+0.0020, +0.0050] (p=1.33e-28) |
| tcga_vgg16_joint | tcga | static | None | complete | 0.9366 [0.9210, 0.9507] | 0.9302 | n/a | 0.7389 [0.6994, 0.7736] | 5.000 | 1.000 | 0.165 / 0.176 | 0.30 / 0.28 | — (control) | — (control) |
| tcga_vgg16_gradnorm_param | tcga | gradnorm_param | tcga_vgg16_joint | complete | 0.9359 [0.9206, 0.9493] | 0.9294 | n/a | 0.7573 [0.7220, 0.7884] | 1.695 | 0.305 | 0.180 / 0.183 | 0.25 / 0.25 | -0.0008 [-0.0106, +0.0093] (p=8.44e-01) | +0.0183 [+0.0059, +0.0324] (p=1.93e-03) |
| tcga_vgg16_gradnorm_canon | tcga | gradnorm_canon | tcga_vgg16_joint | complete | 0.9384 [0.9237, 0.9514] | 0.9320 | n/a | 0.7498 [0.7116, 0.7822] | 1.340 | 0.660 | 0.184 / 0.241 | 0.26 / 0.28 | +0.0018 [-0.0062, +0.0099] (p=5.83e-01) | +0.0108 [-0.0041, +0.0282] (p=9.45e-02) |
| tcga_vgg16_pcgrad | tcga | pcgrad | tcga_vgg16_joint | complete | 0.9420 [0.9262, 0.9562] | 0.9363 | n/a | 0.7440 [0.6994, 0.7827] | 5.000 | 1.000 | 0.174 / 0.187 | 0.29 / 0.35 | +0.0053 [-0.0034, +0.0146] (p=1.20e-01) | +0.0051 [-0.0204, +0.0308] (p=5.57e-01) |

### Block D — PANDA Resolution Scaling (128 → 256 → 512 px)

| run_id | encoder | img_size | control | status | Acc (95% CI) | Macro-F1 | QWK | Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | Δacc vs control [95% CI] (p) | Δdice_fg vs control [95% CI] (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| panda_mobilenet_v2_joint | mobilenet_v2 | 128 | None | complete | 0.4446 [0.4351, 0.4540] | 0.4131 | 0.5787 | 0.4233 [0.4184, 0.4282] | 0.2500 | 0.7011 | — (control) | — (control) |
| panda_mobilenet_v2_256px | mobilenet_v2 | 256 | panda_mobilenet_v2_joint | complete | 0.4923 [0.4828, 0.5019] | 0.4607 | 0.6660 | 0.4884 [0.4835, 0.4935] | 0.2500 | 0.7177 | +0.0477 [+0.0377, +0.0579] (p=2.15e-20) | +0.0651 [+0.0629, +0.0673] (p=0.00e+00) |
| panda_mobilenet_v2_512px | mobilenet_v2 | 512 | panda_mobilenet_v2_256px | complete | 0.5250 [0.5155, 0.5344] | 0.4878 | 0.6954 | 0.5550 [0.5501, 0.5599] | 0.2500 | 0.7323 | +0.0327 [+0.0227, +0.0427] (p=6.82e-11) | +0.0666 [+0.0644, +0.0687] (p=0.00e+00) |
| panda_vgg16_joint | vgg16 | 128 | None | complete | 0.4511 [0.4418, 0.4607] | 0.4090 | 0.6161 | 0.4336 [0.4286, 0.4385] | 0.2500 | 0.7057 | — (control) | — (control) |
| panda_vgg16_256px | vgg16 | 256 | panda_vgg16_joint | complete | 0.4901 [0.4806, 0.4997] | 0.4492 | 0.6596 | 0.5012 [0.4961, 0.5063] | 0.2500 | 0.7237 | +0.0390 [+0.0294, +0.0486] (p=1.31e-15) | +0.0676 [+0.0656, +0.0696] (p=0.00e+00) |
| panda_vgg16_512px | vgg16 | 512 | panda_vgg16_256px | complete | 0.5128 [0.5032, 0.5223] | 0.4772 | 0.6810 | 0.5670 [0.5620, 0.5718] | 0.2500 | 0.7421 | +0.0227 [+0.0127, +0.0326] (p=7.42e-06) | +0.0658 [+0.0637, +0.0679] (p=0.00e+00) |

### Block E — Macenko, No-Skip & Loss-Ratio Ablations vs Matched Controls

| run_id | dataset | encoder | ablation | control | status | Acc (95% CI) | Macro-F1 | QWK | Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | Δacc [95% CI] (p) | Paired Δdice_fg [95% CI] (p) | Naive Δdice_empty1 [95% CI] (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| panda_mobilenet_v2_joint | panda | mobilenet_v2 | baseline (raw) | None | complete | 0.4446 [0.4351, 0.4540] | 0.4131 | 0.5787 | 0.4233 [0.4184, 0.4282] | 0.2500 | 0.7011 | — (control) | — (control) | — (control) |
| panda_mobilenet_v2_macenko | panda | mobilenet_v2 | macenko | panda_mobilenet_v2_joint | complete | 0.4101 [0.4008, 0.4197] | 0.3727 | 0.5260 | 0.4026 [0.3978, 0.4075] | 0.2500 | 0.6948 | -0.0344 [-0.0448, -0.0242] (p=8.78e-11) | -0.0207 [-0.0228, -0.0186] (p=5.52e-235) | -0.0063 [-0.0074, -0.0053] (p=1.51e-243) |
| panda_mobilenet_v2_noskip | panda | mobilenet_v2 | no_skip_connections | panda_mobilenet_v2_joint | complete | 0.4385 [0.4291, 0.4481] | 0.4098 | 0.5804 | 0.3290 [0.3253, 0.3327] | 0.2500 | 0.6760 | -0.0061 [-0.0156, +0.0031] (p=2.03e-01) | -0.0943 [-0.0969, -0.0918] (p=0.00e+00) | -0.0251 [-0.0261, -0.0242] (p=0.00e+00) |
| pannuke_mobilenet_v2_joint | pannuke | mobilenet_v2 | baseline (raw) | None | complete | 0.9882 [0.9858, 0.9906] | 0.9839 | n/a | 0.5997 [0.5952, 0.6043] | 0.7259 | 0.7674 | — (control) | — (control) | — (control) |
| pannuke_mobilenet_v2_macenko | pannuke | mobilenet_v2 | macenko | pannuke_mobilenet_v2_joint | complete | 0.9586 [0.9541, 0.9629] | 0.9402 | n/a | 0.4391 [0.4347, 0.4437] | 0.4257 | 0.6861 | -0.0296 [-0.0342, -0.0253] (p=8.40e-43) | -0.1606 [-0.1643, -0.1568] (p=0.00e+00) | -0.0813 [-0.0842, -0.0783] (p=0.00e+00) |
| tcga_mobilenet_v2_joint | tcga | mobilenet_v2 | baseline (raw) | None | complete | 0.9486 [0.9351, 0.9605] | 0.9436 | n/a | 0.6900 [0.6492, 0.7284] | 0.9761 | 0.8761 | — (control) | — (control) | — (control) |
| tcga_mobilenet_v2_noskip | tcga | mobilenet_v2 | no_skip_connections | tcga_mobilenet_v2_joint | complete | 0.9519 [0.9410, 0.9612] | 0.9466 | n/a | 0.6022 [0.5646, 0.6363] | 0.9851 | 0.8513 | +0.0033 [-0.0046, +0.0112] (p=3.35e-01) | -0.0878 [-0.1124, -0.0630] (p=3.76e-89) | -0.0248 [-0.0345, -0.0154] (p=8.56e-71) |
| panda_vgg16_joint | panda | vgg16 | baseline (λ=5:1) | None | complete | 0.4511 [0.4418, 0.4607] | 0.4090 | 0.6161 | 0.4336 [0.4286, 0.4385] | 0.2500 | 0.7057 | — (control) | — (control) | — (control) |
| panda_vgg16_lambda_1_1 | panda | vgg16 | λ_seg:λ_cls = 1:1 | panda_vgg16_joint | complete | 0.4448 [0.4353, 0.4545] | 0.4009 | 0.6107 | 0.4313 [0.4264, 0.4360] | 0.2500 | 0.7026 | -0.0063 [-0.0150, +0.0026] (p=1.65e-01) | -0.0023 [-0.0038, -0.0009] (p=1.12e-47) | -0.0031 [-0.0040, -0.0023] (p=1.13e-56) |
| panda_vgg16_lambda_10_1 | panda | vgg16 | λ_seg:λ_cls = 10:1 | panda_vgg16_joint | complete | 0.4485 [0.4390, 0.4582] | 0.4099 | 0.6062 | 0.4318 [0.4269, 0.4367] | 0.2500 | 0.7064 | -0.0027 [-0.0115, +0.0062] (p=5.62e-01) | -0.0018 [-0.0034, -0.0001] (p=3.28e-01) | +0.0006 [-0.0003, +0.0015] (p=5.58e-01) |
| panda_vgg16_lambda_1_10 | panda | vgg16 | λ_seg:λ_cls = 1:10 | panda_vgg16_joint | complete | 0.4408 [0.4313, 0.4503] | 0.4046 | 0.6003 | 0.4277 [0.4228, 0.4326] | 0.2500 | 0.7007 | -0.0104 [-0.0196, -0.0013] (p=2.91e-02) | -0.0059 [-0.0074, -0.0044] (p=2.73e-199) | -0.0050 [-0.0059, -0.0042] (p=5.39e-224) |

### PANDA Provider-Stratified Breakdown (Karolinska vs Radboud)

| run_id | provider | n | Accuracy | Macro-F1 | QWK | Dice_fg_present | Dice_empty1 | Dice_empty0 |
|---|---|---|---|---|---|---|---|---|
| panda_mobilenet_v2_256px | karolinska | 5456 | 0.4852 | 0.3658 | 0.5589 | 0.6351 | 0.8655 | 0.3242 |
| panda_mobilenet_v2_256px | radboud | 5060 | 0.5000 | 0.4868 | 0.6468 | 0.3303 | 0.5584 | 0.3445 |
| panda_mobilenet_v2_512px | karolinska | 5456 | 0.5258 | 0.4091 | 0.6159 | 0.6919 | 0.8772 | 0.3411 |
| panda_mobilenet_v2_512px | radboud | 5060 | 0.5241 | 0.5079 | 0.6833 | 0.4074 | 0.5761 | 0.3876 |
| panda_mobilenet_v2_cls_only | karolinska | 5456 | 0.4366 | 0.3109 | 0.4376 | 0.0418 | 0.0135 | 0.0135 |
| panda_mobilenet_v2_cls_only | radboud | 5060 | 0.4304 | 0.4095 | 0.5541 | 0.0732 | 0.0452 | 0.0452 |
| panda_mobilenet_v2_joint | karolinska | 5456 | 0.4419 | 0.3146 | 0.4606 | 0.5689 | 0.8492 | 0.3047 |
| panda_mobilenet_v2_joint | radboud | 5060 | 0.4474 | 0.4304 | 0.5596 | 0.2665 | 0.5415 | 0.3076 |
| panda_mobilenet_v2_macenko | karolinska | 5456 | 0.4203 | 0.2771 | 0.3845 | 0.5385 | 0.8407 | 0.2952 |
| panda_mobilenet_v2_macenko | radboud | 5060 | 0.3992 | 0.3764 | 0.4530 | 0.2563 | 0.5375 | 0.3006 |
| panda_mobilenet_v2_noskip | karolinska | 5456 | 0.4260 | 0.3182 | 0.4534 | 0.4138 | 0.8154 | 0.2666 |
| panda_mobilenet_v2_noskip | radboud | 5060 | 0.4520 | 0.4312 | 0.5608 | 0.2376 | 0.5257 | 0.2887 |
| panda_mobilenet_v2_seg_only | karolinska | 5456 | 0.2634 | 0.0972 | -0.1020 | 0.5830 | 0.8549 | 0.3108 |
| panda_mobilenet_v2_seg_only | radboud | 5060 | 0.1607 | 0.0777 | -0.0687 | 0.2876 | 0.5512 | 0.3200 |
| panda_vgg16_256px | karolinska | 5456 | 0.5115 | 0.3725 | 0.5883 | 0.6482 | 0.8728 | 0.3269 |
| panda_vgg16_256px | radboud | 5060 | 0.4670 | 0.4443 | 0.6119 | 0.3428 | 0.5630 | 0.3528 |
| panda_vgg16_512px | karolinska | 5456 | 0.5315 | 0.3914 | 0.6224 | 0.6983 | 0.8821 | 0.3426 |
| panda_vgg16_512px | radboud | 5060 | 0.4927 | 0.4786 | 0.6412 | 0.4255 | 0.5911 | 0.3973 |
| panda_vgg16_cls_only | karolinska | 5456 | 0.4582 | 0.3245 | 0.4990 | 0.0328 | 0.0501 | 0.0494 |
| panda_vgg16_cls_only | radboud | 5060 | 0.4283 | 0.4034 | 0.5838 | 0.0164 | 0.0578 | 0.0578 |
| panda_vgg16_gradnorm_canon | karolinska | 5456 | 0.4710 | 0.3383 | 0.5131 | 0.5750 | 0.8507 | 0.3066 |
| panda_vgg16_gradnorm_canon | radboud | 5060 | 0.4170 | 0.3920 | 0.5676 | 0.2702 | 0.5414 | 0.3104 |
| panda_vgg16_gradnorm_param | karolinska | 5456 | 0.4619 | 0.3259 | 0.5066 | 0.5726 | 0.8505 | 0.3063 |
| panda_vgg16_gradnorm_param | radboud | 5060 | 0.4123 | 0.3842 | 0.5685 | 0.2725 | 0.5429 | 0.3116 |
| panda_vgg16_joint | karolinska | 5456 | 0.4692 | 0.3396 | 0.5083 | 0.5795 | 0.8547 | 0.3081 |
| panda_vgg16_joint | radboud | 5060 | 0.4316 | 0.4083 | 0.5806 | 0.2764 | 0.5452 | 0.3143 |
| panda_vgg16_lambda_10_1 | karolinska | 5456 | 0.4670 | 0.3238 | 0.4952 | 0.5753 | 0.8551 | 0.3073 |
| panda_vgg16_lambda_10_1 | radboud | 5060 | 0.4285 | 0.4102 | 0.5608 | 0.2772 | 0.5460 | 0.3150 |
| panda_vgg16_lambda_1_1 | karolinska | 5456 | 0.4604 | 0.3137 | 0.4879 | 0.5765 | 0.8515 | 0.3074 |
| panda_vgg16_lambda_1_1 | radboud | 5060 | 0.4281 | 0.4010 | 0.5854 | 0.2748 | 0.5421 | 0.3136 |
| panda_vgg16_lambda_1_10 | karolinska | 5456 | 0.4626 | 0.3302 | 0.4785 | 0.5761 | 0.8503 | 0.3071 |
| panda_vgg16_lambda_1_10 | radboud | 5060 | 0.4172 | 0.4046 | 0.5652 | 0.2678 | 0.5394 | 0.3087 |
| panda_vgg16_pcgrad | karolinska | 5456 | 0.4687 | 0.3353 | 0.4946 | 0.5832 | 0.8568 | 0.3092 |
| panda_vgg16_pcgrad | radboud | 5060 | 0.4520 | 0.4291 | 0.5836 | 0.2797 | 0.5464 | 0.3166 |
| panda_vgg16_seg_only | karolinska | 5456 | 0.1628 | 0.1051 | -0.0608 | 0.5970 | 0.8613 | 0.3142 |
| panda_vgg16_seg_only | radboud | 5060 | 0.1640 | 0.1348 | -0.0379 | 0.2886 | 0.5498 | 0.3214 |

### All Campaign II Runs (full matrix)

| run_id | control | status | best_ep | dice (fold mean±SD) | acc | macro_f1 | qwk | pooled dice [95% CI] | pooled dice_fg [95% CI] | all cos_sim (conflict) | @best cos_sim (conflict) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| panda_mobilenet_v2_256px | panda_mobilenet_v2_joint | complete | 13.2 | 0.4528±0.0122 | 0.4923 | 0.4607 | 0.6660 | 0.7177 [0.7139, 0.7216] | 0.4884 [0.4835, 0.4935] | 0.150 (0.07) | 0.159 (0.00) |
| panda_mobilenet_v2_512px | panda_mobilenet_v2_256px | complete | 15.8 | 0.5305±0.0158 | 0.5250 | 0.4878 | 0.6954 | 0.7323 [0.7286, 0.7360] | 0.5550 [0.5501, 0.5599] | 0.158 (0.14) | 0.169 (0.05) |
| panda_mobilenet_v2_cls_only | panda_mobilenet_v2_joint | complete | 10.6 | 0.0333±0.0003 | 0.4336 | 0.3978 | 0.5719 | 0.0287 [0.0284, 0.0291] | 0.0569 [0.0563, 0.0575] | n/a (n/a) | n/a (n/a) |
| panda_mobilenet_v2_joint | None | complete | 12.2 | 0.3847±0.0186 | 0.4446 | 0.4131 | 0.5787 | 0.7011 [0.6972, 0.7050] | 0.4233 [0.4184, 0.4282] | 0.158 (0.08) | 0.201 (0.00) |
| panda_mobilenet_v2_macenko | panda_mobilenet_v2_joint | complete | 12.8 | 0.3566±0.0036 | 0.4101 | 0.3727 | 0.5260 | 0.6948 [0.6909, 0.6987] | 0.4026 [0.3978, 0.4075] | 0.121 (0.23) | 0.116 (0.20) |
| panda_mobilenet_v2_noskip | panda_mobilenet_v2_joint | complete | 16.0 | 0.3449±0.0058 | 0.4385 | 0.4098 | 0.5804 | 0.6760 [0.6722, 0.6798] | 0.3290 [0.3253, 0.3327] | 0.074 (0.09) | 0.098 (0.03) |
| panda_mobilenet_v2_seg_only | panda_mobilenet_v2_joint | complete | 35.0 | 0.4219±0.0099 | 0.2140 | 0.0934 | -0.0859 | 0.7088 [0.7049, 0.7126] | 0.4408 [0.4359, 0.4457] | n/a (n/a) | n/a (n/a) |
| panda_vgg16_256px | panda_vgg16_joint | complete | 21.4 | 0.4692±0.0035 | 0.4901 | 0.4492 | 0.6596 | 0.7237 [0.7199, 0.7275] | 0.5012 [0.4961, 0.5063] | 0.221 (0.15) | 0.247 (0.15) |
| panda_vgg16_512px | panda_vgg16_256px | complete | 23.2 | 0.5383±0.0088 | 0.5128 | 0.4772 | 0.6810 | 0.7421 [0.7384, 0.7457] | 0.5670 [0.5620, 0.5718] | 0.228 (0.17) | 0.290 (0.07) |
| panda_vgg16_cls_only | panda_vgg16_joint | complete | 17.4 | 0.0539±0.0223 | 0.4438 | 0.4065 | 0.6131 | 0.0538 [0.0534, 0.0543] | 0.0249 [0.0244, 0.0253] | n/a (n/a) | n/a (n/a) |
| panda_vgg16_gradnorm_canon | panda_vgg16_joint | complete | 20.2 | 0.3921±0.0162 | 0.4450 | 0.4061 | 0.6119 | 0.7019 [0.6979, 0.7058] | 0.4283 [0.4234, 0.4332] | 0.186 (0.19) | 0.213 (0.15) |
| panda_vgg16_gradnorm_param | panda_vgg16_joint | complete | 15.8 | 0.3965±0.0078 | 0.4380 | 0.3957 | 0.6040 | 0.7025 [0.6985, 0.7063] | 0.4281 [0.4232, 0.4329] | 0.202 (0.18) | 0.233 (0.12) |
| panda_vgg16_joint | None | complete | 20.6 | 0.4041±0.0092 | 0.4511 | 0.4090 | 0.6161 | 0.7057 [0.7018, 0.7096] | 0.4336 [0.4286, 0.4385] | 0.213 (0.15) | 0.278 (0.05) |
| panda_vgg16_lambda_10_1 | panda_vgg16_joint | complete | 19.2 | 0.4088±0.0057 | 0.4485 | 0.4099 | 0.6062 | 0.7064 [0.7024, 0.7102] | 0.4318 [0.4269, 0.4367] | 0.213 (0.17) | 0.257 (0.15) |
| panda_vgg16_lambda_1_1 | panda_vgg16_joint | complete | 18.0 | 0.4019±0.0083 | 0.4448 | 0.4009 | 0.6107 | 0.7026 [0.6987, 0.7065] | 0.4313 [0.4264, 0.4360] | 0.191 (0.16) | 0.246 (0.12) |
| panda_vgg16_lambda_1_10 | panda_vgg16_joint | complete | 17.4 | 0.3885±0.0121 | 0.4408 | 0.4046 | 0.6003 | 0.7007 [0.6967, 0.7045] | 0.4277 [0.4228, 0.4326] | 0.163 (0.19) | 0.230 (0.07) |
| panda_vgg16_pcgrad | panda_vgg16_joint | complete | 22.6 | 0.4129±0.0093 | 0.4606 | 0.4202 | 0.6181 | 0.7075 [0.7035, 0.7113] | 0.4371 [0.4322, 0.4421] | 0.212 (0.16) | 0.268 (0.05) |
| panda_vgg16_seg_only | panda_vgg16_joint | complete | 34.0 | 0.4255±0.0118 | 0.1634 | 0.1360 | 0.0370 | 0.7114 [0.7075, 0.7154] | 0.4485 [0.4435, 0.4534] | n/a (n/a) | n/a (n/a) |
| pannuke_mobilenet_v2_cls_only | pannuke_mobilenet_v2_joint | complete | 17.2 | 0.0980±0.0018 | 0.9787 | 0.9691 | n/a | 0.0901 [0.0896, 0.0906] | 0.0590 [0.0579, 0.0601] | n/a (n/a) | n/a (n/a) |
| pannuke_mobilenet_v2_joint | None | complete | 34.6 | 0.6972±0.0189 | 0.9882 | 0.9839 | n/a | 0.7674 [0.7643, 0.7705] | 0.5997 [0.5952, 0.6043] | 0.027 (0.30) | 0.022 (0.17) |
| pannuke_mobilenet_v2_macenko | pannuke_mobilenet_v2_joint | complete | 35.8 | 0.6056±0.0237 | 0.9586 | 0.9402 | n/a | 0.6861 [0.6828, 0.6894] | 0.4391 [0.4347, 0.4437] | 0.046 (0.27) | 0.059 (0.23) |
| pannuke_mobilenet_v2_seg_only | pannuke_mobilenet_v2_joint | complete | 30.4 | 0.7052±0.0169 | 0.0634 | 0.0240 | n/a | 0.7696 [0.7666, 0.7729] | 0.5937 [0.5893, 0.5984] | n/a (n/a) | n/a (n/a) |
| pannuke_vgg16_cls_only | pannuke_vgg16_joint | complete | 28.8 | 0.0218±0.0015 | 0.9546 | 0.9325 | n/a | 0.0175 [0.0170, 0.0180] | 0.0455 [0.0442, 0.0469] | n/a (n/a) | n/a (n/a) |
| pannuke_vgg16_joint | None | complete | 34.4 | 0.7017±0.0239 | 0.9656 | 0.9494 | n/a | 0.7625 [0.7593, 0.7656] | 0.5978 [0.5933, 0.6023] | 0.132 (0.28) | 0.057 (0.45) |
| pannuke_vgg16_seg_only | pannuke_vgg16_joint | complete | 30.4 | 0.7075±0.0201 | 0.0361 | 0.0273 | n/a | 0.7786 [0.7756, 0.7818] | 0.6048 [0.6002, 0.6095] | n/a (n/a) | n/a (n/a) |
| siim_mobilenet_v2_bce_dice | siim_mobilenet_v2_joint | complete | 11.4 | 0.7751±0.0171 | 0.8400 | 0.7955 | n/a | 0.7752 [0.7679, 0.7823] | 0.3171 [0.3050, 0.3297] | 0.167 (0.15) | 0.193 (0.12) |
| siim_mobilenet_v2_cls_only | siim_mobilenet_v2_joint | complete | 3.8 | 0.0063±0.0002 | 0.8309 | 0.7832 | n/a | 0.0063 [0.0059, 0.0066] | 0.0281 [0.0269, 0.0294] | n/a (n/a) | n/a (n/a) |
| siim_mobilenet_v2_focal_tversky | siim_mobilenet_v2_joint | complete | 14.8 | 0.7625±0.0250 | 0.8413 | 0.7971 | n/a | 0.7626 [0.7553, 0.7698] | 0.3466 [0.3349, 0.3585] | 0.186 (0.13) | 0.171 (0.15) |
| siim_mobilenet_v2_joint | None | complete | 6.6 | 0.7646±0.0199 | 0.8333 | 0.7888 | n/a | 0.7649 [0.7569, 0.7729] | 0.0068 [0.0052, 0.0086] | 0.218 (0.12) | 0.227 (0.07) |
| siim_mobilenet_v2_seg_only | siim_mobilenet_v2_joint | complete | 23.0 | 0.7876±0.0097 | 0.2889 | 0.2792 | n/a | 0.7877 [0.7805, 0.7949] | 0.2005 [0.1888, 0.2120] | n/a (n/a) | n/a (n/a) |
| siim_vgg16_bce_dice | siim_vgg16_joint | complete | 17.6 | 0.7839±0.0252 | 0.8413 | 0.7987 | n/a | 0.7840 [0.7769, 0.7911] | 0.3745 [0.3618, 0.3872] | 0.193 (0.21) | 0.201 (0.15) |
| siim_vgg16_cls_only | siim_vgg16_joint | complete | 11.0 | 0.0064±0.0002 | 0.8312 | 0.7853 | n/a | 0.0064 [0.0060, 0.0068] | 0.0288 [0.0276, 0.0301] | n/a (n/a) | n/a (n/a) |
| siim_vgg16_focal_tversky | siim_vgg16_joint | complete | 18.2 | 0.7725±0.0160 | 0.8244 | 0.7856 | n/a | 0.7726 [0.7654, 0.7798] | 0.3840 [0.3723, 0.3963] | 0.200 (0.21) | 0.208 (0.07) |
| siim_vgg16_joint | None | complete | 9.6 | 0.7729±0.0049 | 0.8352 | 0.7909 | n/a | 0.7731 [0.7653, 0.7806] | 0.0779 [0.0711, 0.0851] | 0.274 (0.13) | 0.342 (0.05) |
| siim_vgg16_seg_only | siim_vgg16_joint | complete | 31.4 | 0.7908±0.0057 | 0.2228 | 0.1822 | n/a | 0.7908 [0.7836, 0.7980] | 0.2498 [0.2378, 0.2622] | n/a (n/a) | n/a (n/a) |
| tcga_mobilenet_v2_cls_only | tcga_mobilenet_v2_joint | complete | 6.4 | 0.0225±0.0022 | 0.9290 | 0.9216 | n/a | 0.0232 [0.0200, 0.0266] | 0.0665 [0.0601, 0.0728] | n/a (n/a) | n/a (n/a) |
| tcga_mobilenet_v2_joint | None | complete | 11.0 | 0.8803±0.0117 | 0.9486 | 0.9436 | n/a | 0.8761 [0.8578, 0.8927] | 0.6900 [0.6492, 0.7284] | 0.110 (0.25) | 0.090 (0.23) |
| tcga_mobilenet_v2_noskip | tcga_mobilenet_v2_joint | complete | 17.0 | 0.8564±0.0262 | 0.9519 | 0.9466 | n/a | 0.8513 [0.8322, 0.8673] | 0.6022 [0.5646, 0.6363] | 0.082 (0.30) | 0.042 (0.35) |
| tcga_mobilenet_v2_seg_only | tcga_mobilenet_v2_joint | complete | 38.4 | 0.8946±0.0185 | 0.3930 | 0.3735 | n/a | 0.8912 [0.8709, 0.9073] | 0.7688 [0.7372, 0.7967] | n/a (n/a) | n/a (n/a) |
| tcga_vgg16_cls_only | tcga_vgg16_joint | complete | 6.2 | 0.0137±0.0038 | 0.9245 | 0.9177 | n/a | 0.0141 [0.0120, 0.0164] | 0.0405 [0.0358, 0.0450] | n/a (n/a) | n/a (n/a) |
| tcga_vgg16_gradnorm_canon | tcga_vgg16_joint | complete | 14.8 | 0.8887±0.0193 | 0.9383 | 0.9320 | n/a | 0.8851 [0.8658, 0.9014] | 0.7498 [0.7116, 0.7822] | 0.184 (0.26) | 0.241 (0.28) |
| tcga_vgg16_gradnorm_param | tcga_vgg16_joint | complete | 17.4 | 0.8842±0.0157 | 0.9360 | 0.9294 | n/a | 0.8803 [0.8601, 0.8972] | 0.7573 [0.7220, 0.7884] | 0.180 (0.25) | 0.183 (0.25) |
| tcga_vgg16_joint | None | complete | 13.6 | 0.8773±0.0301 | 0.9365 | 0.9302 | n/a | 0.8752 [0.8536, 0.8934] | 0.7389 [0.6994, 0.7736] | 0.165 (0.30) | 0.176 (0.28) |
| tcga_vgg16_pcgrad | tcga_vgg16_joint | complete | 14.2 | 0.8792±0.0144 | 0.9420 | 0.9363 | n/a | 0.8752 [0.8509, 0.8953] | 0.7440 [0.6994, 0.7827] | 0.174 (0.29) | 0.187 (0.35) |
| tcga_vgg16_seg_only | tcga_vgg16_joint | complete | 38.8 | 0.8993±0.0287 | 0.3208 | 0.2437 | n/a | 0.8961 [0.8713, 0.9149] | 0.7676 [0.7276, 0.8009] | n/a (n/a) | n/a (n/a) |

### Paired comparisons vs declared controls

| arm | control | Δacc [95% CI] | McNemar p (mid-p) | Δdice_fg [95% CI] | Wilcoxon p (fg) | Δdice_empty1 [95% CI] | Wilcoxon p (e1) |
|---|---|---|---|---|---|---|---|
| panda_mobilenet_v2_256px | panda_mobilenet_v2_joint | 0.0477 [0.0377, 0.0579] | 2.15e-20 (b=1726, c=1224) | 0.0651 [0.0629, 0.0673] | 0.00e+00 | 0.0166 [0.0152, 0.0179] | 0.00e+00 |
| panda_mobilenet_v2_512px | panda_mobilenet_v2_256px | 0.0327 [0.0227, 0.0427] | 6.82e-11 (b=1561, c=1217) | 0.0666 [0.0644, 0.0687] | 0.00e+00 | 0.0146 [0.0132, 0.0161] | 0.00e+00 |
| panda_mobilenet_v2_cls_only | panda_mobilenet_v2_joint | -0.0109 [-0.0203, -0.0018] | 2.09e-02 (b=1172, c=1287) | -0.3664 [-0.3713, -0.3615] | 0.00e+00 | -0.6724 [-0.6765, -0.6682] | 0.00e+00 |
| panda_mobilenet_v2_macenko | panda_mobilenet_v2_joint | -0.0344 [-0.0448, -0.0242] | 8.78e-11 (b=1375, c=1737) | -0.0207 [-0.0228, -0.0186] | 5.52e-235 | -0.0063 [-0.0074, -0.0053] | 1.51e-243 |
| panda_mobilenet_v2_noskip | panda_mobilenet_v2_joint | -0.0061 [-0.0156, 0.0031] | 2.03e-01 (b=1211, c=1275) | -0.0943 [-0.0969, -0.0918] | 0.00e+00 | -0.0251 [-0.0261, -0.0242] | 0.00e+00 |
| panda_mobilenet_v2_seg_only | panda_mobilenet_v2_joint | -0.2306 [-0.2423, -0.2192] | 8.23e-314 (b=959, c=3384) | 0.0175 [0.0153, 0.0197] | 1.39e-251 | 0.0076 [0.0065, 0.0087] | 8.83e-259 |
| panda_vgg16_256px | panda_vgg16_joint | 0.0390 [0.0294, 0.0486] | 1.31e-15 (b=1522, c=1112) | 0.0676 [0.0656, 0.0696] | 0.00e+00 | 0.0180 [0.0167, 0.0192] | 0.00e+00 |
| panda_vgg16_512px | panda_vgg16_256px | 0.0227 [0.0127, 0.0326] | 7.42e-06 (b=1537, c=1298) | 0.0658 [0.0637, 0.0679] | 0.00e+00 | 0.0184 [0.0170, 0.0197] | 0.00e+00 |
| panda_vgg16_cls_only | panda_vgg16_joint | -0.0073 [-0.0166, 0.0019] | 1.23e-01 (b=1192, c=1269) | -0.4087 [-0.4134, -0.4040] | 0.00e+00 | -0.6519 [-0.6559, -0.6479] | 0.00e+00 |
| panda_vgg16_gradnorm_canon | panda_vgg16_joint | -0.0061 [-0.0144, 0.0023] | 1.60e-01 (b=988, c=1052) | -0.0053 [-0.0067, -0.0040] | 3.69e-136 | -0.0039 [-0.0046, -0.0031] | 8.93e-156 |
| panda_vgg16_gradnorm_param | panda_vgg16_joint | -0.0131 [-0.0217, -0.0047] | 2.98e-03 (b=1003, c=1141) | -0.0055 [-0.0072, -0.0038] | 1.76e-45 | -0.0033 [-0.0042, -0.0023] | 6.66e-48 |
| panda_vgg16_lambda_10_1 | panda_vgg16_joint | -0.0027 [-0.0115, 0.0062] | 5.62e-01 (b=1110, c=1138) | -0.0018 [-0.0034, -0.0001] | 3.28e-01 | 0.0006 [-0.0003, 0.0015] | 5.58e-01 |
| panda_vgg16_lambda_1_1 | panda_vgg16_joint | -0.0063 [-0.0150, 0.0026] | 1.65e-01 (b=1081, c=1147) | -0.0023 [-0.0038, -0.0009] | 1.12e-47 | -0.0031 [-0.0040, -0.0023] | 1.13e-56 |
| panda_vgg16_lambda_1_10 | panda_vgg16_joint | -0.0104 [-0.0196, -0.0013] | 2.91e-02 (b=1182, c=1291) | -0.0059 [-0.0074, -0.0044] | 2.73e-199 | -0.0050 [-0.0059, -0.0042] | 5.39e-224 |
| panda_vgg16_pcgrad | panda_vgg16_joint | 0.0095 [0.0009, 0.0181] | 3.49e-02 (b=1162, c=1062) | 0.0035 [0.0020, 0.0050] | 1.33e-28 | 0.0017 [0.0009, 0.0025] | 9.12e-22 |
| panda_vgg16_seg_only | panda_vgg16_joint | -0.2878 [-0.3004, -0.2757] | 0.00e+00 (b=1125, c=4151) | 0.0149 [0.0129, 0.0169] | 1.51e-250 | 0.0057 [0.0047, 0.0067] | 1.90e-215 |
| pannuke_mobilenet_v2_cls_only | pannuke_mobilenet_v2_joint | -0.0095 [-0.0129, -0.0062] | 2.48e-08 (b=54, c=129) | -0.5407 [-0.5452, -0.5362] | 0.00e+00 | -0.6772 [-0.6806, -0.6740] | 0.00e+00 |
| pannuke_mobilenet_v2_macenko | pannuke_mobilenet_v2_joint | -0.0296 [-0.0342, -0.0253] | 8.40e-43 (b=44, c=278) | -0.1606 [-0.1643, -0.1568] | 0.00e+00 | -0.0813 [-0.0842, -0.0783] | 0.00e+00 |
| pannuke_mobilenet_v2_seg_only | pannuke_mobilenet_v2_joint | -0.9248 [-0.9306, -0.9189] | 0.00e+00 (b=8, c=7315) | -0.0060 [-0.0084, -0.0035] | 1.70e-04 | 0.0023 [0.0000, 0.0045] | 4.77e-01 |
| pannuke_vgg16_cls_only | pannuke_vgg16_joint | -0.0110 [-0.0159, -0.0059] | 1.63e-05 (b=159, c=246) | -0.5523 [-0.5568, -0.5478] | 0.00e+00 | -0.7450 [-0.7482, -0.7417] | 0.00e+00 |
| pannuke_vgg16_seg_only | pannuke_vgg16_joint | -0.9295 [-0.9355, -0.9236] | 0.00e+00 (b=17, c=7361) | 0.0070 [0.0040, 0.0099] | 1.89e-15 | 0.0162 [0.0138, 0.0186] | 3.35e-41 |
| siim_mobilenet_v2_bce_dice | siim_mobilenet_v2_joint | 0.0067 [0.0011, 0.0125] | 2.31e-02 (b=531, c=459) | 0.3103 [0.2983, 0.3229] | 1.74e-248 | 0.0103 [0.0036, 0.0170] | 3.03e-01 |
| siim_mobilenet_v2_cls_only | siim_mobilenet_v2_joint | -0.0023 [-0.0082, 0.0036] | 4.45e-01 (b=502, c=527) | 0.0213 [0.0192, 0.0233] | 1.08e-301 | -0.7586 [-0.7668, -0.7504] | 0.00e+00 |
| siim_mobilenet_v2_focal_tversky | siim_mobilenet_v2_joint | 0.0081 [0.0022, 0.0140] | 8.88e-03 (b=577, c=491) | 0.3397 [0.3281, 0.3516] | 1.59e-281 | -0.0023 [-0.0095, 0.0050] | 3.16e-06 |
| siim_mobilenet_v2_seg_only | siim_mobilenet_v2_joint | -0.5444 [-0.5553, -0.5335] | 0.00e+00 (b=487, c=6298) | 0.1936 [0.1822, 0.2048] | 2.64e-171 | 0.0228 [0.0178, 0.0278] | 1.20e-15 |
| siim_vgg16_bce_dice | siim_vgg16_joint | 0.0061 [0.0001, 0.0120] | 4.29e-02 (b=540, c=475) | 0.2966 [0.2848, 0.3082] | 5.50e-260 | 0.0109 [0.0047, 0.0172] | 1.67e-02 |
| siim_vgg16_cls_only | siim_vgg16_joint | -0.0040 [-0.0102, 0.0022] | 2.07e-01 (b=545, c=588) | -0.0492 [-0.0561, -0.0424] | 7.36e-25 | -0.7666 [-0.7744, -0.7587] | 0.00e+00 |
| siim_vgg16_focal_tversky | siim_vgg16_joint | -0.0109 [-0.0169, -0.0050] | 4.16e-04 (b=478, c=594) | 0.3061 [0.2947, 0.3178] | 9.80e-271 | -0.0004 [-0.0069, 0.0061] | 2.02e-01 |
| siim_vgg16_seg_only | siim_vgg16_joint | -0.6125 [-0.6231, -0.6020] | 0.00e+00 (b=379, c=6917) | 0.1718 [0.1609, 0.1828] | 5.31e-160 | 0.0178 [0.0127, 0.0227] | 6.17e-21 |
| tcga_mobilenet_v2_cls_only | tcga_mobilenet_v2_joint | -0.0196 [-0.0289, -0.0113] | 1.22e-08 (b=54, c=131) | -0.6235 [-0.6601, -0.5843] | 1.10e-216 | -0.8529 [-0.8700, -0.8346] | 0.00e+00 |
| tcga_mobilenet_v2_noskip | tcga_mobilenet_v2_joint | 0.0033 [-0.0046, 0.0112] | 3.35e-01 (b=90, c=77) | -0.0878 [-0.1124, -0.0630] | 3.76e-89 | -0.0248 [-0.0345, -0.0154] | 8.56e-71 |
| tcga_mobilenet_v2_seg_only | tcga_mobilenet_v2_joint | -0.5551 [-0.5816, -0.5284] | 0.00e+00 (b=106, c=2287) | 0.0788 [0.0601, 0.0993] | 7.36e-110 | 0.0151 [0.0044, 0.0257] | 2.79e-71 |
| tcga_vgg16_cls_only | tcga_vgg16_joint | -0.0125 [-0.0281, 0.0014] | 2.86e-03 (b=108, c=157) | -0.6985 [-0.7321, -0.6604] | 4.22e-218 | -0.8610 [-0.8793, -0.8399] | 0.00e+00 |
| tcga_vgg16_gradnorm_canon | tcga_vgg16_joint | 0.0018 [-0.0062, 0.0099] | 5.83e-01 (b=73, c=66) | 0.0108 [-0.0041, 0.0282] | 9.45e-02 | 0.0099 [0.0011, 0.0193] | 8.93e-03 |
| tcga_vgg16_gradnorm_param | tcga_vgg16_joint | -0.0008 [-0.0106, 0.0093] | 8.44e-01 (b=79, c=82) | 0.0183 [0.0059, 0.0324] | 1.93e-03 | 0.0051 [-0.0041, 0.0145] | 1.18e-02 |
| tcga_vgg16_pcgrad | tcga_vgg16_joint | 0.0053 [-0.0034, 0.0146] | 1.20e-01 (b=97, c=76) | 0.0051 [-0.0204, 0.0308] | 5.57e-01 | -0.0000 [-0.0107, 0.0108] | 8.28e-01 |
| tcga_vgg16_seg_only | tcga_vgg16_joint | -0.6154 [-0.6424, -0.5878] | 0.00e+00 (b=126, c=2544) | 0.0286 [0.0075, 0.0508] | 1.08e-32 | 0.0209 [0.0099, 0.0322] | 1.75e-36 |

## Integrity
1046 input artifacts checksummed (sha256). Registry self-hash: `c6079d6c9f61e647b6bd8a00f15c3d68c1c3ad12639bdec556e2253e67334751`
