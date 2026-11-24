#!/usr/bin/env python3
"""generate_campaign2_launcher.py -- (re)generate scripts/run_campaign2_gpu.sh.

Data-driven so the 45-config / 225-fold matrix cannot drift: every (dataset,
encoder, task-mode, seg-loss, grad-method, img-size, batch/grad-accum,
save-best-pt, control-id) tuple is declared here, expanded to the exact
"venv/bin/python main.py ..." command line, and emitted as a bash launcher
with per-fold skip-if-done checks and dynamic job-count limits
(MAX_JOBS_STD=3 for 128-256px, MAX_JOBS_512=1 for 512px).

Run:
    venv/bin/python scripts/generate_campaign2_launcher.py          # write
    venv/bin/python scripts/generate_campaign2_launcher.py --check  # verify only
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "scripts" / "run_campaign2_gpu.sh"
PYTHON = "venv/bin/python"

EPOCHS = 40
PATIENCE = 8
LR = 1e-4
SEED = 42

# WSL hardening env exports (set in the generated launcher):
#   NO_ALBUMENTATIONS_UPDATE=1 -- stop albumentations probing PyPI for new
#     releases on import (added ~10-15s of network latency to every run).
#   HF_HUB_OFFLINE=1           -- enforce the offline HuggingFace cache; ONLY
#     emitted when both SMP encoder weight sets (vgg16.imagenet and
#     mobilenet_v2.imagenet) have been verified present in ~/.cache/huggingface
#     via a CPU instantiation check (smp.Unet(..., encoder_weights='imagenet')
#     under HF_HUB_OFFLINE=1). Flipped to False if that check fails, so an
#     uncached first run can still download weights instead of crashing.
HF_OFFLINE_OK = False

# ---------------------------------------------------------------------------
# config matrix: 45 configs, 225 folds
# ---------------------------------------------------------------------------

def _a_configs() -> list[dict]:
    out = []
    for ds in ("tcga", "siim", "panda", "pannuke"):
        for enc in ("mobilenet_v2", "vgg16"):
            for mode in ("joint", "cls_only", "seg_only"):
                out.append({
                    "block": "A", "dataset": ds, "encoder": enc, "task_mode": mode,
                    "seg_loss": "default", "grad_method": "static", "img_size": None,
                    "batch_size": 32, "grad_accum": 1,
                    "no_macenko": ds in ("tcga", "panda", "pannuke"),
                    "save_best_pt": mode == "joint",
                    "run_id": f"{ds}_{enc}_{mode}",
                    "control_id": (f"{ds}_{enc}_joint" if mode != "joint" else None),
                })
    return out


def _b_configs() -> list[dict]:
    out = []
    for enc in ("mobilenet_v2", "vgg16"):
        for loss in ("bce_dice", "focal_tversky"):
            out.append({
                "block": "B", "dataset": "siim", "encoder": enc, "task_mode": "joint",
                "seg_loss": loss, "grad_method": "static", "img_size": None,
                "batch_size": 32, "grad_accum": 1, "no_macenko": False,
                "save_best_pt": True,
                "run_id": f"siim_{enc}_{loss}",
                "control_id": f"siim_{enc}_joint",
            })
    return out


def _c_configs() -> list[dict]:
    out = []
    for ds in ("panda", "tcga"):
        for gm in ("gradnorm_param", "gradnorm_canon", "pcgrad"):
            out.append({
                "block": "C", "dataset": ds, "encoder": "vgg16", "task_mode": "joint",
                "seg_loss": "default", "grad_method": gm, "img_size": None,
                "batch_size": 32, "grad_accum": 1, "no_macenko": True,
                "save_best_pt": False,
                "run_id": f"{ds}_vgg16_{gm}",
                "control_id": f"{ds}_vgg16_joint",
            })
    return out


def _d_configs() -> list[dict]:
    out = []
    for enc in ("mobilenet_v2", "vgg16"):
        for size in (256, 512):
            out.append({
                "block": "D", "dataset": "panda", "encoder": enc, "task_mode": "joint",
                "seg_loss": "default", "grad_method": "static", "img_size": size,
                "batch_size": (16 if size == 512 else 32),
                "grad_accum": (2 if size == 512 else 1),
                "no_macenko": True, "save_best_pt": False,
                "run_id": f"panda_{enc}_{size}px",
                # 256px is the size-ablation baseline -> compare vs its encoder's
                # Block-A joint (256px); 512px compares vs that 256px arm (the
                # chained 512->256->joint control resolves cleanly at registry
                # time since both 256px and the joint arm are registered runs).
                "control_id": (f"panda_{enc}_256px" if size == 512
                               else f"panda_{enc}_joint"),
            })
    return out


def _e_configs() -> list[dict]:
    """Block E: 7 targeted ablations (Macenko, no-skip, loss-ratio lambdas)."""
    specs = [
        ("panda_mobilenet_v2_macenko", "panda", "mobilenet_v2", False, False, None, None, "panda_mobilenet_v2_joint"),
        ("pannuke_mobilenet_v2_macenko", "pannuke", "mobilenet_v2", False, False, None, None, "pannuke_mobilenet_v2_joint"),
        ("tcga_mobilenet_v2_noskip", "tcga", "mobilenet_v2", True, True, None, None, "tcga_mobilenet_v2_joint"),
        ("panda_mobilenet_v2_noskip", "panda", "mobilenet_v2", True, True, None, None, "panda_mobilenet_v2_joint"),
        ("panda_vgg16_lambda_1_1", "panda", "vgg16", True, False, 1.0, 1.0, "panda_vgg16_joint"),
        ("panda_vgg16_lambda_10_1", "panda", "vgg16", True, False, 10.0, 1.0, "panda_vgg16_joint"),
        ("panda_vgg16_lambda_1_10", "panda", "vgg16", True, False, 1.0, 10.0, "panda_vgg16_joint"),
    ]
    return [
        {
            "block": "E",
            "dataset": ds,
            "encoder": enc,
            "task_mode": "joint",
            "seg_loss": "default",
            "grad_method": "static",
            "img_size": None,
            "batch_size": 32,
            "grad_accum": 1,
            "no_macenko": no_mac,
            "no_skip_connections": no_skip,
            "lambda_seg": l_seg,
            "lambda_cls": l_cls,
            "save_best_pt": False,
            "run_id": rid,
            "control_id": cid,
        }
        for rid, ds, enc, no_mac, no_skip, l_seg, l_cls, cid in specs
    ]


def all_configs() -> list[dict]:
    return _a_configs() + _b_configs() + _c_configs() + _d_configs() + _e_configs()


# smoke-test representatives (fold 0, --epochs 2, --smoke-test)
SMOKE_RUN_IDS = [
    "tcga_vgg16_joint",         # Block A baseline
    "siim_vgg16_focal_tversky", # Block B loss ablation
    "panda_vgg16_pcgrad",       # Block C gradient-method ablation
    "panda_vgg16_512px",        # Block D 512px (bs16 x ga2)
]

# ---------------------------------------------------------------------------
# command-line builders
# ---------------------------------------------------------------------------

def base_args(c: dict, fold: int | None = None, smoke: bool = False) -> list[str]:
    a: list[str] = [
        "--phase", "v2.1",
        "--datasets", c["dataset"],
        "--encoders", c["encoder"],
        "--matrix", "cartesian",
        "--k-folds", "5",
    ]
    if fold is not None:
        a += ["--fold", str(fold)]
    a += [
        "--epochs", str(2 if smoke else EPOCHS),
        "--patience", str(PATIENCE),
        "--batch-size", str(c["batch_size"]),
        "--grad-accum", str(c["grad_accum"]),
        # WSL RAM: pin the DataLoader at 2 workers everywhere (MAX_JOBS<=2
        # concurrent runs x 2 workers stays well inside the available RAM).
        "--num-workers", "2",
        "--lr", repr(LR),
        "--seed", str(SEED),
        "--task-mode", c["task_mode"],
        "--seg-loss", c["seg_loss"],
        "--grad-method", c["grad_method"],
    ]
    # Note: gradnorm_param/gradnorm_canon self-enable the GradNorm engine via
    # main.py's --grad-method mapping; pcgrad is standalone (5:1 static weights).
    if c["img_size"] is not None:
        a += ["--img-size", str(c["img_size"])]
    if c.get("lambda_seg") is not None:
        val = float(c["lambda_seg"])
        a += ["--lambda-seg", str(int(val)) if val.is_integer() else repr(val)]
    if c.get("lambda_cls") is not None:
        val = float(c["lambda_cls"])
        a += ["--lambda-cls", str(int(val)) if val.is_integer() else repr(val)]
    if c.get("no_skip_connections"):
        a.append("--no-skip-connections")
    if c["no_macenko"]:
        a.append("--no-macenko")
    a += ["--eval-protocol", "inner_val_outer_test",
          "--deterministic", "--no-resume"]
    if c["save_best_pt"]:
        a.append("--save-best-pt")
    # smoke runs are quarantined into their own campaign dir so 2-epoch
    # artifacts can never contaminate results/campaign2_controlled/ or trip
    # the production skip-if-done check.
    if smoke:
        a.append("--smoke-test")
    return a


def run_cmd(c: dict, fold: int | None, smoke: bool = False) -> list[str]:
    a = base_args(c, fold, smoke)
    camp = "results/campaign2_smoke_test" if smoke else "results/campaign2_controlled"
    a += ["--campaign-dir", camp, "--run-id", c["run_id"]]
    if c["control_id"]:
        a += ["--control-id", c["control_id"]]
    fold_tag = f"fold_{fold}" if fold is not None else "all_folds"
    a += ["--summary-out", f"{camp}/{c['run_id']}/{fold_tag}/main_summary.json"]
    return a


# ---------------------------------------------------------------------------
# bash generation
# ---------------------------------------------------------------------------

def sh_list(xs: list[str]) -> str:
    return " ".join(f'"{x}"' if " " in x else x for x in xs)


def audit_table(cfgs: list[dict]) -> list[str]:
    """Compact 45-line audit table, embedded as a comment in the launcher."""
    hdr = (f"{'run_id':<28}{'control_id':<28}{'blk':<4}{'dataset':<9}{'encoder':<15}"
           f"{'task_mode':<10}{'seg_loss':<15}{'grad_method':<16}"
           f"{'size':>6}{'bs':>4}{'ga':>4}{'lr':>8}{'no_mac':>7}{'noskip':>7}"
           f"{'lam_s':>6}{'lam_c':>6}{'best_pt':>8}")
    rows = [f"# {hdr}"]
    for c in cfgs:
        rows.append("# " + (
            f"{c['run_id']:<28}{str(c['control_id'] or '-'):<28}{c['block']:<4}"
            f"{c['dataset']:<9}{c['encoder']:<15}{c['task_mode']:<10}"
            f"{c['seg_loss']:<15}{c['grad_method']:<16}"
            f"{(c['img_size'] or '-')!s:>6}{c['batch_size']:>4}{c['grad_accum']:>4}"
            f"{LR!s:>8}{int(c['no_macenko']):>7}{int(bool(c.get('no_skip_connections'))):>7}"
            f"{(c.get('lambda_seg') if c.get('lambda_seg') is not None else '-')!s:>6}"
            f"{(c.get('lambda_cls') if c.get('lambda_cls') is not None else '-')!s:>6}"
            f"{int(c['save_best_pt']):>8}"))
    return rows


def fold_queue_lines(configs: list[dict], lim_expr: str) -> list[str]:
    """Emit fold-level background job queue with skip-if-done and slot limiting."""
    lines: list[str] = []
    for c in configs:
        for k in range(5):
            metrics = f"results/campaign2_controlled/{c['run_id']}/fold_{k}/fold_metrics.json"
            lines.append(f'  if [ ! -f "{metrics}" ]; then')
            lines.append(
                f'    while [ $(jobs -rp | wc -l) -ge "{lim_expr}" ]; do wait -n || FAIL=1; done'
            )
            lines.append(f'    echo "== {c["run_id"]} fold_{k} (max_jobs={lim_expr})"')
            lines.append(f"    {PYTHON} main.py {sh_list(run_cmd(c, k))} &")
            lines.append("    PIDS+=($!)")
            lines.append("  else")
            lines.append(f'    echo "[skip] {c["run_id"]} fold_{k} already done"')
            lines.append("  fi")
    return lines


def smoke_job(c: dict) -> list[str]:
    # Quarantine: smoke artifacts live in results/campaign2_smoke_test, never
    # results/campaign2_controlled (so production skip-if-done is unaffected).
    lines = ['  if [ -f "results/campaign2_smoke_test/%s/fold_0/fold_metrics.json" ]; then' % c["run_id"]]
    lines.append(f'    echo "[skip-smoke] {c["run_id"]} fold_0 already done"')
    lines.append("  else")
    lines.append(f"    {PYTHON} main.py {sh_list(run_cmd(c, 0, smoke=True))} || exit 1")
    lines.append("  fi")
    return lines


def generate(check: bool = False) -> int:
    cfgs = all_configs()
    # ---- self-audit before emitting ----
    assert len(cfgs) == 45, f"expected 45 configs, got {len(cfgs)}"
    assert len(cfgs) * 5 == 225
    assert len({c["run_id"] for c in cfgs}) == 45, "run_ids must be unique"
    for c in cfgs:
        assert c["batch_size"] * c["grad_accum"] == 32, \
            f"{c['run_id']}: effective batch != 32"
    for rid in SMOKE_RUN_IDS:
        assert any(c["run_id"] == rid for c in cfgs), f"smoke run {rid} missing"
    ids = {c["run_id"] for c in cfgs}
    for c in cfgs:
        if c["control_id"] is not None:
            assert c["control_id"] != c["run_id"], f"self-control: {c['run_id']}"
            assert c["control_id"] in ids, f"unknown control {c['control_id']} for {c['run_id']}"
    # zero duplicate config signatures -- the 45 arms must be distinct experiments
    sigs = [
        (
            c["dataset"],
            c["encoder"],
            c["task_mode"],
            c["seg_loss"],
            c["grad_method"],
            c["img_size"],
            c["no_macenko"],
            bool(c.get("no_skip_connections", False)),
            c.get("lambda_seg"),
            c.get("lambda_cls"),
        )
        for c in cfgs
    ]
    assert len(set(sigs)) == len(cfgs), (
        "duplicate (ds,enc,mode,loss,gm,size,mac,noskip,lambda_seg,lambda_cls) config"
    )
    # Raw-image vs Macenko guard: *_macenko arms must have no_macenko=False, while
    # raw arms (A, C, D, noskip, lambda_*) must have no_macenko=True.
    for c in cfgs:
        if c["run_id"].endswith("_macenko"):
            assert not c["no_macenko"], f"{c['run_id']}: *_macenko arm must have no_macenko=False"
        elif c["block"] in ("A", "C", "D") and c["dataset"] in ("tcga", "panda", "pannuke"):
            assert c["no_macenko"], f"{c['run_id']}: raw arm must be --no-macenko"
        elif c["run_id"].endswith(("_noskip", "_lambda_1_1", "_lambda_10_1", "_lambda_1_10")):
            assert c["no_macenko"], f"{c['run_id']}: raw arm must be --no-macenko"

    # ---- main.py CLI alignment: every flag we emit must exist in main.py ----
    sys.path.insert(0, str(ROOT))  # main.py imports `src.*`
    spec = importlib.util.spec_from_file_location("main", ROOT / "main.py")
    mainmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mainmod)
    parser = mainmod.build_arg_parser()
    allowed: set[str] = set()
    for a in parser._actions:
        allowed.update(a.option_strings)
    used: set[str] = set()
    for c in cfgs:
        used.update(x for x in run_cmd(c, 0) if x.startswith("-"))
        used.update(x for x in run_cmd(c, 0, smoke=True) if x.startswith("-"))
    unknown = {u for u in used if u not in allowed}
    assert not unknown, f"flags not in main.py CLI: {sorted(unknown)}"
    print(f"[gen] main.py CLI alignment OK: {len(used)} distinct flags, "
          f"0 unknown (checked against build_arg_parser())")
    # also parse one command per config through the real parser (validates
    # every choices value, not just flag names)
    for c in cfgs:
        parser.parse_args(run_cmd(c, 0, smoke=True))
    print(f"[gen] parse check OK: {len(cfgs)} command lines parsed cleanly")

    # ---- WSL offline-cache gate: HF_HUB_OFFLINE=1 only if BOTH SMP encoder
    # weight sets load from the local HF cache (CPU, offline, timed). ----
    _probe = r'''
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import segmentation_models_pytorch as smp
for enc in ("vgg16", "mobilenet_v2"):
    smp.Unet(enc, in_channels=3, out_channels=1, encoder_weights="imagenet")
print("OK")
'''
    try:
        import os as _os
        r = subprocess.run(
            [str(ROOT / "venv" / "bin" / "python"), "-c", _probe],
            capture_output=True, text=True, timeout=30,
            env={**_os.environ, "HF_HUB_OFFLINE": "1",
                 "NO_ALBUMENTATIONS_UPDATE": "1", "CUDA_VISIBLE_DEVICES": ""},
        )
        HF_OFFLINE_OK = (r.returncode == 0 and "OK" in r.stdout)
    except Exception as ex:  # timeout / missing venv -> treat as cache miss
        print(f"[gen] HF offline cache probe error: {ex}")
        HF_OFFLINE_OK = False
    if HF_OFFLINE_OK:
        print("[gen] HF offline cache OK: vgg16.imagenet + mobilenet_v2.imagenet "
              "instantiated offline -> exporting HF_HUB_OFFLINE=1")
    else:
        print("[gen] HF offline cache MISS (vgg16/mobilenet_v2 .imagenet not "
              "cached locally) -> HF_HUB_OFFLINE=1 NOT exported; first run "
              "will download weights (needs network)")

    L: list[str] = []
    L.append("#!/usr/bin/env bash")
    L.append("# run_campaign2_gpu.sh -- Campaign II: 45 configs x 5 folds = 225 runs")
    L.append("#")
    L.append("# GENERATED by scripts/generate_campaign2_launcher.py -- do not edit")
    L.append("# by hand; regenerate instead. Every flag is audited against")
    L.append("# main.py build_arg_parser() / --help at generation time.")
    L.append("#")
    L.append("# Blocks:  A: {tcga,siim,panda,pannuke} x {mobilenet_v2,vgg16} x")
    L.append("#          {joint,cls_only,seg_only}          (24 configs / 120 folds)")
    L.append("#          B: siim x {mobilenet_v2,vgg16} x {bce_dice,focal_tversky}")
    L.append("#                                        (4  configs / 20 folds)")
    L.append("#          C: {panda,tcga} x vgg16 x {gradnorm_param,gradnorm_canon,")
    L.append("#             pcgrad}                          (6  configs / 30 folds)")
    L.append("#          D: panda x {mobilenet_v2,vgg16} x {256px,512px}")
    L.append("#                                        (4  configs / 20 folds;")
    L.append("#             512px = --batch-size 16 --grad-accum 2)")
    L.append("#          E: targeted ablations (Macenko on PANDA/PanNuke mobilenet_v2,")
    L.append("#             noskip on TCGA/PANDA mobilenet_v2, loss ratios 1:1 / 10:1 / 1:10")
    L.append("#             on PANDA vgg16)                  (7  configs / 35 folds)")
    L.append("#")
    L.append("# Protocol: lr=1e-4, epochs=40, patience=8, static 5:1")
    L.append("# (lambda-seg/cls from phase v2.1 unless overridden in Block E),")
    L.append("# --eval-protocol inner_val_outer_test, --deterministic, seed=42.")
    L.append("# Raw arms use --no-macenko; Block E *_macenko arms omit it.")
    L.append("# --save-best-pt on the 8 Block-A joint baselines + Block B.")
    L.append("#")
    L.append("# Usage:")
    L.append("#   bash scripts/run_campaign2_gpu.sh smoke     # 4 representative runs,")
    L.append("#                                              #   --epochs 2 --fold 0 --smoke-test")
    L.append("#                                              #   -> results/campaign2_smoke_test (quarantined)")
    L.append("#   bash scripts/run_campaign2_gpu.sh A|B|C|D|E # one block")
    L.append("#   bash scripts/run_campaign2_gpu.sh all       # everything (default)")
    L.append("#")
    L.append("# WSL hardening: NO_ALBUMENTATIONS_UPDATE=1 (no PyPI probe at import);")
    L.append("# --num-workers 2 on every run. Dynamic concurrency limits via")
    L.append("# MAX_JOBS_STD (default 3) and MAX_JOBS_512 (default 1).")
    L.append("export NO_ALBUMENTATIONS_UPDATE=1")
    if HF_OFFLINE_OK:
        L.append("export HF_HUB_OFFLINE=1")
    L.append('MAX_JOBS_STD="${MAX_JOBS_STD:-3}"')
    L.append('MAX_JOBS_512="${MAX_JOBS_512:-1}"')
    L.append("")
    L.append("# 45-config audit table (1=no/true):")
    L += audit_table(cfgs)
    L.append("")
    L.append("# Job limits: MAX_JOBS_STD concurrent jobs for 128-256px blocks, MAX_JOBS_512 for 512px.")
    L.append("# Re-runs are safe: each fold is skipped if its fold_metrics.json exists.")
    L.append("set -u")
    L.append("cd \"$(dirname \"${BASH_SOURCE[0]}\")/..\"")
    L.append("")
    for block_fn, configs, use_dynamic_512 in (
        ("block_A", _a_configs(), False),
        ("block_B", _b_configs(), False),
        ("block_C", _c_configs(), False),
        ("block_D", _d_configs(), True),
        ("block_E", _e_configs(), False),
    ):
        L.append(f"{block_fn}() {{")
        L.append(f"  # block {block_fn[-1]}")
        L.append("  local FAIL=0 PIDS=()")
        if use_dynamic_512:
            cfgs_256 = [c for c in configs if c["img_size"] == 256]
            cfgs_512 = [c for c in configs if c["img_size"] == 512]
            L += fold_queue_lines(cfgs_256, "${MAX_JOBS_STD}")
            L.append('  for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done; PIDS=()')
            L += fold_queue_lines(cfgs_512, "${MAX_JOBS_512}")
            L.append('  for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done')
        else:
            L += fold_queue_lines(configs, "${MAX_JOBS_STD}")
            L.append('  for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done')
        L.append(
            f'  if [ "$FAIL" -eq 1 ]; then'
            f' echo "block {block_fn[-1]}: one or more background jobs FAILED" >&2;'
            f' return 1; fi'
        )
        L.append("}")
        L.append("")
    L.append("smoke() {")
    L.append("  # 4 representative runs: --epochs 2 --fold 0 --smoke-test")
    L.append(
        '  trap \'trap - RETURN; if [ "${KEEP_SMOKE_DIR:-0}" != "1" ]; then '
        'rm -rf results/campaign2_smoke_test/; fi\' RETURN'
    )
    L.append("  local FAIL=0 PIDS=()")
    smoke_cfgs = [c for c in cfgs if c["run_id"] in SMOKE_RUN_IDS]
    for c in smoke_cfgs:
        L.append('  while [ $(jobs -rp | wc -l) -ge "${MAX_JOBS_STD}" ]; do wait -n || FAIL=1; done')
        L.append(f"  echo \"== SMOKE: {c['run_id']}\"")
        L.append("  (")
        L += [f"    {l}" for l in smoke_job(c)]
        L.append("  ) &")
        L.append("  PIDS+=($!)")
    L.append('  for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done')
    L.append(
        '  if [ "$FAIL" -eq 1 ]; then'
        ' echo "smoke: one or more background jobs FAILED" >&2; return 1; fi'
    )
    L.append("}")
    L.append("")
    L.append("case \"${1:-all}\" in")
    L.append("  smoke) smoke || exit 1 ;;")
    L.append("  A|a)   block_A || exit 1 ;;")
    L.append("  B|b)   block_B || exit 1 ;;")
    L.append("  C|c)   block_C || exit 1 ;;")
    L.append("  D|d)   block_D || exit 1 ;;")
    L.append("  E|e)   block_E || exit 1 ;;")
    L.append("  all)   block_A || exit 1; block_B || exit 1; block_C || exit 1; block_D || exit 1; block_E || exit 1 ;;")
    L.append("  *) echo \"usage: $0 {smoke|A|B|C|D|E|all}\" >&2; exit 2 ;;")
    L.append("esac")
    L.append("")

    text = "\n".join(L)
    if check:
        print(f"[gen] check mode: would write {len(L)} lines to {OUT}")
        return 0
    OUT.write_text(text)
    # bash syntax gate
    r = subprocess.run(["bash", "-n", str(OUT)], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[gen] bash -n FAILED:\n{r.stderr}")
        return 1
    print(f"[gen] wrote {OUT} ({len(L)} lines); bash -n OK; "
          f"fold jobs referenced: {text.count('fold_metrics.json')}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    raise SystemExit(generate(check=ap.parse_args().check))
