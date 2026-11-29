"""CLI runner building all 10 AIIM/Elsevier publication figures into ``paper/figures_v2/out/``.

Usage::

    python -m paper.figures_v2.build_all_v2
    python -m paper.figures_v2.build_all_v2 --skip-qualitative
    python paper/figures_v2/build_all_v2.py fig2 fig5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import (
        fig1_architecture_protocol,
        fig2_empty_mask_illusion,
        fig3_mtl_transfer,
        fig4_gradient_optimization,
        fig5_panda_resolution_provider,
        fig6_panda_isup_profile,
        fig7_ablations_forest,
        fig8_macenko_spectral_audit,
        fig9_qualitative_overlays,
        graphical_abstract,
        style_aiim,
    )
else:
    from . import (
        fig1_architecture_protocol,
        fig2_empty_mask_illusion,
        fig3_mtl_transfer,
        fig4_gradient_optimization,
        fig5_panda_resolution_provider,
        fig6_panda_isup_profile,
        fig7_ablations_forest,
        fig8_macenko_spectral_audit,
        fig9_qualitative_overlays,
        graphical_abstract,
        style_aiim,
    )

_BUILDERS = [
    ("fig1", "Figure 1: Modular Architecture & Audit Protocol", fig1_architecture_protocol),
    ("fig2", "Figure 2: Empty-Mask Illusion & Gradient Restoration", fig2_empty_mask_illusion),
    ("fig3", "Figure 3: Block A Multi-Task Transfer & Fold Distributions", fig3_mtl_transfer),
    ("fig4", "Figure 4: Block C Gradient Optimization & Weight Dynamics", fig4_gradient_optimization),
    ("fig5", "Figure 5: PANDA Resolution Scaling & Provider Stratification", fig5_panda_resolution_provider),
    ("fig6", "Figure 6: PANDA Per-Class ISUP Grading & Center Gains", fig6_panda_isup_profile),
    ("fig7", "Figure 7: Block E Paired Ablations & Loss-Ratio Sensitivity", fig7_ablations_forest),
    ("fig8", "Figure 8: Native-Resolution Macenko Spectral & Texture Audit", fig8_macenko_spectral_audit),
    ("fig9", "Figure 9: Qualitative Outer-Test Overlays (CPU fold_0)", fig9_qualitative_overlays),
    ("ga", "Graphical Abstract: 2.5:1 Summary Banner", graphical_abstract),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build all AIIM/Elsevier publication figures (v2) into paper/figures_v2/out/."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Optional figure keys to build (e.g. fig1 fig2 ga). Builds all by default.",
    )
    parser.add_argument(
        "--skip-qualitative",
        action="store_true",
        help="Skip fig9 (qualitative CPU inference over fold_0/best.pt checkpoints).",
    )
    args = parser.parse_args(argv)

    style_aiim.apply_aiim_style()
    style_aiim.OUT_DIR.mkdir(parents=True, exist_ok=True)

    wanted = set(args.targets) if args.targets else {k for k, _, _ in _BUILDERS}
    if args.skip_qualitative:
        wanted.discard("fig9")

    unknown = wanted - {k for k, _, _ in _BUILDERS}
    if unknown:
        print(f"Unknown figure target(s): {sorted(unknown)}", file=sys.stderr)
        return 2

    all_paths: list[Path] = []
    for key, title, mod in _BUILDERS:
        if key not in wanted:
            continue
        print(f"==> Building {title}")
        paths = mod.build()
        for p in paths:
            size = p.stat().st_size if p.is_file() else 0
            print(f"    wrote {p} ({size:,} bytes)")
            all_paths.append(p)

    print(f"Done: {len(all_paths)} output artifact(s) in {style_aiim.OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
