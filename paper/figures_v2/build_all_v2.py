"""CLI runner building all 7 AIIM/Elsevier v2 figures into ``paper/figures_v2/out/``.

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
        fig3_mtl_transfer_and_gradopt,
        fig4_panda_resolution_provider,
        fig5_ablations_and_macenko,
        fig6_qualitative_overlays,
        graphical_abstract,
        style_aiim,
    )
else:
    from . import (
        fig1_architecture_protocol,
        fig2_empty_mask_illusion,
        fig3_mtl_transfer_and_gradopt,
        fig4_panda_resolution_provider,
        fig5_ablations_and_macenko,
        fig6_qualitative_overlays,
        graphical_abstract,
        style_aiim,
    )

_BUILDERS = [
    ("fig1", "Figure 1: Modular Architecture & Audit Protocol", fig1_architecture_protocol),
    ("fig2", "Figure 2: Empty-Mask Illusion & Gradient Restoration", fig2_empty_mask_illusion),
    ("fig3", "Figure 3: Paired MTL Transfer & Gradient Optimization", fig3_mtl_transfer_and_gradopt),
    ("fig4", "Figure 4: PANDA Resolution Scaling & Provider Stratification", fig4_panda_resolution_provider),
    ("fig5", "Figure 5: Block E Ablations & Macenko Spectral Audit", fig5_ablations_and_macenko),
    ("fig6", "Figure 6: Qualitative Outer-Test Overlays (CPU fold_0)", fig6_qualitative_overlays),
    ("ga", "Graphical Abstract: AIIM 2.5:1 Banner", graphical_abstract),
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
        help="Skip fig6 (qualitative CPU inference over fold_0/best.pt checkpoints).",
    )
    args = parser.parse_args(argv)

    style_aiim.apply_aiim_style()
    style_aiim.OUT_DIR.mkdir(parents=True, exist_ok=True)

    wanted = set(args.targets) if args.targets else {k for k, _, _ in _BUILDERS}
    if args.skip_qualitative:
        wanted.discard("fig6")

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
