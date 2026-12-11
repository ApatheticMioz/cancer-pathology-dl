# All Dice, No Slice: Metric Degeneracy, Loss Conditioning, and Evaluation Pitfalls in Hard Parameter-Sharing Multi-Task Medical Imaging

[![Target Journal](https://img.shields.io/badge/Target%20Journal-Artificial%20Intelligence%20in%20Medicine-005a9c.svg)](https://www.sciencedirect.com/journal/artificial-intelligence-in-medicine)
[![Format](https://img.shields.io/badge/Format-Elsevier%20elsarticle%205p-blue.svg)](paper/all_dice_no_slice.pdf)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Codebase, checksummed result registry, spectral audit scripts, and manuscript sources for our controlled multi-task medical imaging benchmark submitted to *Artificial Intelligence in Medicine*.

## Overview

Hard parameter-sharing multi-task learning (MTL) networks pairing diagnostic classification with semantic segmentation are lightweight enough for resource-constrained clinical deployments, yet routine cohort-level evaluation obscures how they fail. This repository implements a leakage-audited factorial benchmark spanning **45 configurations** under five-fold nested cross-validation (**225 trained models** across **33,021 public clinical images**, **37 paired arm-versus-control comparisons**, and **10,000 cluster-bootstrap resamples**) over four public cohorts:

| Cohort | Modality | Images ($N$) | Split Granularity | Classes ($K$) | Mask Channels ($M$) | Negative Fraction ($\rho$) |
| :--- | :--- | ---: | :--- | ---: | :--- | ---: |
| **TCGA-LGG** | Brain FLAIR MRI | 3,929 | Patient-isolated (110 patients) | 2 | 1 (binary) | 65.05% |
| **SIIM-ACR** | Chest X-ray | 10,675 | Image ID (10,675; no vertical flip) | 2 | 1 (binary) | 77.71% |
| **PANDA** | Prostate H&E biopsy | 10,516 | Biopsy (5,456 Karolinska / 5,060 Radboud) | 6 | 6 (fg 1--5) | 0.04% |
| **PanNuke** | Pan-cancer H&E patches | 7,901 | Patch-level (disclosed boundary) | 19 | 6 (fg 0--4) | 0.00% |

## Key Empirical Findings

- **Empty-mask Dice degeneracy & gradient-dominance recovery (SIIM-ACR):** Under pixel-wise binary cross-entropy (Pixel BCE), shared-encoder classification-to-segmentation gradient ratios reach `95.71x` (MobileNetV2) and `119.96x` (VGG16), collapsing positive-case Dice to `0.68%` (MNV2) and `7.79%` (VGG16) while naive empty-credit Dice stays near the `77.71%` all-empty floor. Switching to batch-reduced **BCE+Dice** or **Focal-Tversky** reduces gradient ratios to `1.18x–2.68x` and lifts positive-case Dice to `31.71%–34.66%` (MNV2) and `37.45%–38.40%` (VGG16) while naive cohort Dice barely moves.
- **Gradient optimization vs. static weighting:** Once task losses are conditioned, PCGrad and bounded GradNorm yield regime-dependent refinements over Static 5:1 weighting without unbounded weight drift.
- **Spatial resolution & multi-center schema bias (PANDA):** Scaling PANDA tiles from `128x128` to `512x512` px raises MobileNetV2 accuracy by `+8.04 pp` (to `52.50%`), QWK to `0.695`, and foreground Dice by `+13.16 pp` (to `55.50%`), with VGG16 scaling comparably (`51.28%` accuracy). Center stratification exposes a `+30 pp` naive Dice inflation on Karolinska (`87.72%–88.21%`) over Radboud (`57.61%–59.11%`) caused by three absent Gleason mask channels despite higher grading QWK on Radboud (`0.683` vs. `0.616` on MNV2).
- **Macenko stain normalization spectral audit (`18,417` native image pairs):** Corpus-referenced Macenko normalization amplifies median Laplacian variance by `+274.9%` (PANDA Karolinska), `+846.1%` (PANDA Radboud), and `+2770.1%` (PanNuke), lowering MobileNetV2 accuracy (`-3.44 pp` on PANDA) and foreground Dice (`-2.07 pp` on PANDA) across both histopathology cohorts.

## Repository Structure

```text
cancer-pathology-dl/
├── src/                         # MultiTaskUNet, losses, GradNorm/PCGrad, training & datasets
├── scripts/
│   ├── build_paper.sh           # Compiles paper/all_dice_no_slice.pdf (elsarticle 5p)
│   ├── verify_manuscript_numbers.py  # Audits 52 citations, 5 highlights, 432 macros & 225 folds
│   ├── generate_paper_macros.py # Regenerates paper/macros_metrics.tex from final_registry.json
│   └── run_macenko_spectral_audit.py # Native-resolution spectral & GLCM texture audit
├── paper/
│   ├── all_dice_no_slice.tex    # Elsevier AIIM manuscript (elsarticle 5p two-column)
│   ├── all_dice_no_slice.pdf    # Compiled manuscript PDF
│   ├── highlights.tex           # Standalone Elsevier highlights file (5 bullets <= 85 chars)
│   ├── references.bib           # 52 verified BibTeX references
│   ├── macros_metrics.tex       # Auto-generated numeric macros synced to results/final_registry.json
│   └── figures_v2/              # Publication figure scripts + generated PDFs (fig1..fig9, graphical_abstract)
├── results/
│   └── final_registry.json      # Checksummed outer-test predictions & paired statistics
└── tests/                       # Unit and invariant tests
```

## Reproducing Figures, Verification, and Manuscript Build

```bash
# 1. Regenerate all publication figures and the standalone graphical abstract
venv/bin/python -m paper.figures_v2.build_all_v2

# 2. Verify all citations, highlights, style invariants, 432 macros, and 225 fold metrics
venv/bin/python scripts/verify_manuscript_numbers.py

# 3. Compile the Elsevier AIIM manuscript PDF
bash scripts/build_paper.sh
```

The standalone graphical abstract is generated at `paper/figures_v2/out/graphical_abstract.pdf`, and the standalone highlights file lives at `paper/highlights.tex`.

## Authors

- **Muhammad Abdullah Ali** — Department of Data Science, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan
- **Muhammad Abdullah Aamir** — Department of Data Science, FAST-NUCES, Islamabad, Pakistan
- **Muddassir Asghar** — Department of Data Science, FAST-NUCES, Islamabad, Pakistan
- **Muhammad Ibrahim Kiani** — Department of Data Science, FAST-NUCES, Islamabad, Pakistan
- **Qurat Ul Ain** (Corresponding author, `quratul.ain@isb.nu.edu.pk`) — Department of Data Science, FAST-NUCES, Islamabad, Pakistan

## Citation

```bibtex
@misc{ali2026cancerpathologydl,
  title={{All Dice, No Slice}: Codebase and Checksummed Result Registry for Multi-Task Medical Imaging},
  author={Ali, Muhammad Abdullah and Aamir, Muhammad Abdullah and Asghar, Muddassir and Kiani, Muhammad Ibrahim and Ain, Qurat Ul},
  year={2026},
  howpublished={\url{https://github.com/ApatheticMioz/cancer-pathology-dl}},
  note={{GitHub} Repository}
}
```
