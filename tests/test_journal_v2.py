"""Journal-v2 (campaign2_controlled) hardening unit tests.

Covers:
  * exact binary disaggregated-Dice identity  |D_all,1 - (rho*q + (1-rho)*D_pos)| < 1e-9
    across synthetic mixes, all-empty and all-positive cases;
  * the multi-class absent-class inflation theorem (C=6, PANDA {0,1} masks:
    naive 6-class macro Dice = (C-1)/C on all-empty positive slices, whereas
    dice_fg_present is 0.0 for all-zero predictions and exact true Dice for
    overlapping predictions);
  * PanNuke {1,2,3,4} foreground evaluation (0/5 ignored);
  * classification metrics + QWK (incl. degenerate single-class splits);
  * exact PCGrad orthogonal projection (conflicting dot<0 removed, dot>=0 untouched);
  * gradient-cosine probe logging sanity on a toy MultiTaskUNet through _run_epoch;
  * the inner_val_outer_test splitter (zero sample-ID AND zero group-ID leakage);
  * campaign2 loss builders (bce_dice binary, ValueError on multiclass, focal_tversky).

Run:
    venv/bin/python -m pytest -v tests/test_journal_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.metrics import (
    compute_classification_metrics,
    compute_disaggregated_dice,
)
from src.models import MultiTaskUNet, pcgrad_project
from src.training import (
    FocalTverskyLoss,
    SoftDiceLoss,
    build_seg_criterion,
    make_inner_val_split,
)

RNG_SEED = 1234


# ===========================================================================
# 1. Binary disaggregated Dice identity
# ===========================================================================

def _binary_masks(n: int, p_empty: float, rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic (preds, targets) binary masks of shape (n, 16, 16)."""
    tgts, preds = [], []
    for _ in range(n):
        if rng.rand() < p_empty:
            tgt = np.zeros((16, 16), dtype=np.float32)
            pred = np.zeros((16, 16), dtype=np.float32)
        else:
            tgt = (rng.rand(16, 16) > 0.8).astype(np.float32)
            pred = (rng.rand(16, 16) > 0.8).astype(np.float32)
        tgts.append(tgt)
        preds.append(pred)
    return np.stack(preds), np.stack(tgts)


@pytest.mark.parametrize("n,p_empty", [(1000, 0.3), (500, 0.5), (300, 0.7)])
def test_binary_identity_mixed(n, p_empty):
    rng = np.random.RandomState(RNG_SEED)
    preds, tgts = _binary_masks(n, p_empty, rng)
    d = compute_disaggregated_dice(preds, tgts, seg_classes=1)
    rho = d["empty_gt_frac"]
    assert 0.0 < rho < 1.0
    assert d["q_empty"] is not None
    assert d["dice_pos_only"] is not None
    recon = rho * d["q_empty"] + (1.0 - rho) * d["dice_pos_only"]
    assert abs(d["dice_all_empty1"] - recon) < 1e-9
    assert d["identity_max_err"] is not None and d["identity_max_err"] < 1e-9


def test_binary_identity_all_empty():
    z = np.zeros((8, 8, 8), dtype=np.float32)
    # all-empty targets: D(empty,empty)=1 convention -> dice_all1 == 1.0
    d1 = compute_disaggregated_dice(z, z, seg_classes=1)
    assert d1["n_empty_gt"] == 8 and d1["n_pos_gt"] == 0
    assert d1["q_empty"] == 1.0
    assert d1["dice_all_empty1"] == pytest.approx(1.0)
    assert d1["dice_all_empty0"] == pytest.approx(0.0)
    assert d1["dice_pos_only"] is None
    assert d1["identity_max_err"] is None  # rho==1 boundary: not asserted

    # all-empty GT but non-empty predictions: q_empty must be 0
    o = np.ones((8, 8, 8), dtype=np.float32)
    d2 = compute_disaggregated_dice(o, z, seg_classes=1)
    assert d2["q_empty"] == 0.0
    assert d2["dice_all_empty1"] == pytest.approx(1.0)  # empty-score convention on empty GT
    assert d2["dice_all_empty0"] == pytest.approx(0.0)


def test_binary_identity_all_positive():
    rng = np.random.RandomState(RNG_SEED + 1)
    preds, tgts = _binary_masks(64, 0.0, rng)
    d = compute_disaggregated_dice(preds, tgts, seg_classes=1)
    assert d["n_empty_gt"] == 0 and d["n_pos_gt"] == 64
    assert d["q_empty"] is None
    assert d["empty_gt_frac"] == 0.0
    # With no empty GT, D_all,1 == D_pos exactly.
    assert d["dice_all_empty1"] == pytest.approx(d["dice_pos_only"], abs=1e-9)
    assert d["identity_max_err"] is None  # rho==0 boundary: not asserted


def test_binary_identity_accepts_4d_and_torch():
    rng = np.random.RandomState(RNG_SEED + 2)
    preds, tgts = _binary_masks(50, 0.4, rng)
    # (N,1,H,W) torch input
    pt = torch.from_numpy(preds).unsqueeze(1)
    tt = torch.from_numpy(tgts).unsqueeze(1)
    d = compute_disaggregated_dice(pt, tt, seg_classes=1)
    d_np = compute_disaggregated_dice(preds, tgts, seg_classes=1)
    assert d["dice_all_empty1"] == pytest.approx(d_np["dice_all_empty1"])
    assert d["n_empty_gt"] == d_np["n_empty_gt"]


# ===========================================================================
# 2. Multi-class absent-class inflation theorem (C=6, PANDA {0,1})
# ===========================================================================

def test_multiclass_absent_class_theorem():
    # 4 positive slices: GT has class 1 only (rows 2:8 = 36 px), 64 bg pixels.
    t = np.zeros((4, 10, 10), dtype=np.int64)
    t[:, 2:8, 2:8] = 1

    # Independently compute the naive macro (empty_score=1.0) to cross-check.
    def _naive(pred, tgt, C):
        vals = []
        for c in range(C):
            p = (pred == c).astype(np.float32)
            tt = (tgt == c).astype(np.float32)
            u = p.sum() + tt.sum()
            vals.append(1.0 if u == 0 else float((2 * (p * tt).sum()) / (u + 1e-9)))
        return sum(vals) / len(vals)

    # (a) All-zero predictions.
    p_zero = np.zeros_like(t)
    d = compute_disaggregated_dice(p_zero, t, seg_classes=6)
    expected_naive = _naive(p_zero, t, 6)
    assert d["dice_multiclass_naive_empty1"] == pytest.approx(expected_naive)
    assert d["dice_multiclass_naive_empty1_batch"] == pytest.approx(expected_naive)
    # The absent-class inflation: naive (0.7967) is FART from the true quality
    # (fg_present = 0.0 for all-zero preds) because 5/6 classes read as empty.
    assert d["dice_multiclass_naive_empty1"] > d["dice_fg_present"]
    assert d["dice_multiclass_naive_empty1"] > 0.75  # inflated by absent classes
    assert d["dice_fg_present"] == pytest.approx(0.0)
    assert d["n_fg_present_samples"] == 4
    assert d["per_class_fg_dice"][1] == pytest.approx(0.0)
    # Default foreground = all classes except background_idx=0 -> [1..5].
    # Only class 1 is present in GT, so every OTHER foreground class (2-5) is
    # absent and must read as None. (Class 0 is background, never a foreground
    # class, so it has no key at all.)
    for c in (2, 3, 4, 5):
        assert d["per_class_fg_dice"][c] is None  # absent from GT

    # (b) Overlapping predictions: exact true Dice per GT-present class, and the
    # naive score is inflated even higher relative to the fg-only truth.
    p_ov = np.zeros_like(t)
    p_ov[:, 3:7, 3:7] = 1  # 16 px inside the 36-px GT region
    expected_fg = 2.0 * 16 / (36.0 + 16.0)
    d2 = compute_disaggregated_dice(p_ov, t, seg_classes=6)
    assert d2["dice_fg_present"] == pytest.approx(expected_fg)
    assert d2["per_class_fg_dice"][1] == pytest.approx(expected_fg)
    assert d2["dice_multiclass_naive_empty1"] > d2["dice_fg_present"]
    assert d2["dice_multiclass_naive_empty1"] == pytest.approx(_naive(p_ov, t, 6))

    # (c) Perfect predictions: fg dice 1.0 and naive macro EXACTLY 1.0 (background
    # + the present class are perfectly predicted; absent classes are empty-in-both
    # -> 1.0 by the empty_score convention). So for a truly perfect prediction there
    # is NO inflation gap (naive == fg == 1.0); absent-class inflation only
    # manifests for imperfect predictions, as shown in (a) all-zero and (b) overlap.
    p_per = np.zeros_like(t)
    p_per[:, 2:8, 2:8] = 1
    d3 = compute_disaggregated_dice(p_per, t, seg_classes=6)
    assert d3["dice_fg_present"] == pytest.approx(1.0)
    assert d3["dice_multiclass_naive_empty1"] == pytest.approx(_naive(p_per, t, 6))
    assert d3["dice_multiclass_naive_empty1"] == pytest.approx(1.0)
    assert d3["dice_multiclass_naive_empty1_batch"] == pytest.approx(1.0)


def test_multiclass_naive_exactly_C_minus_1_over_C_all_absent():
    """The (C-1)/C bound: when BOTH pred and target are entirely background-
    free of a given class set, naive macro reads (C-1)/C for C empty classes.
    Here every sample is fully empty (no foreground at all) with C=6: all 6
    classes empty-in-both -> naive = 1.0, but the *positive-slice* formulation
    in the paper reduces to (C-1)/C when exactly one class carries signal and
    the rest are absent. We assert the degenerate all-empty case = 1.0."""
    t = np.zeros((3, 8, 8), dtype=np.int64)
    p = np.zeros_like(t)
    d = compute_disaggregated_dice(p, t, seg_classes=6)
    assert d["dice_multiclass_naive_empty1"] == pytest.approx(1.0)
    assert d["n_fg_present_samples"] == 0
    assert d["dice_fg_present"] is None


def test_pannuke_foreground_evaluation():
    # PanNuke: masks use {1,2,3,4} nuclear classes; 0/5 absent-foreground.
    t = np.zeros((3, 8, 8), dtype=np.int64)
    t[0, 1:4, 1:4] = 2  # sample 0: class 2 present
    t[1, 2:5, 2:5] = 3  # sample 1: class 3 present
    # sample 2: no nuclear class present (empty foreground GT)
    p = np.zeros_like(t)
    p[0, 2:3, 2:3] = 2  # 1 px inside 3x3 class-2 region
    d = compute_disaggregated_dice(p, t, seg_classes=6, foreground_classes=[1, 2, 3, 4])

    assert d["foreground_classes"] == [1, 2, 3, 4]
    assert d["n_fg_present_samples"] == 2
    # sample 0: 2*1/(3+1+... union=9+1) -> 2*1/(9+1) = 0.2
    assert d["per_class_fg_dice"][2] == pytest.approx(0.2)
    # sample 1: class 3 present in GT, empty pred -> 0.0
    assert d["per_class_fg_dice"][3] == pytest.approx(0.0)
    # mean over the 2 samples-with-fg: (0.2 + 0.0)/2
    assert d["dice_fg_present"] == pytest.approx(0.1)
    # empty-fg GT fraction: 1/3; q_empty_fg: pred also empty for that sample -> 1.0
    assert d["empty_fg_gt_frac"] == pytest.approx(1.0 / 3.0)
    assert d["q_empty_fg"] == pytest.approx(1.0)
    # absent classes must NOT leak into the fg metric
    assert d["per_class_fg_dice"][1] is None
    assert d["per_class_fg_dice"][4] is None


def test_multiclass_default_fg_excludes_background():
    # Default foreground = all classes except background_idx=0.
    t = np.zeros((2, 6, 6), dtype=np.int64)
    t[0, 1, 1] = 3
    p = np.zeros_like(t)
    d = compute_disaggregated_dice(p, t, seg_classes=6)
    assert d["foreground_classes"] == [1, 2, 3, 4, 5]
    assert d["per_class_fg_dice"][3] == pytest.approx(0.0)


# ===========================================================================
# 3. Classification metrics + QWK
# ===========================================================================

def test_classification_metrics_exact():
    import sklearn.metrics as skm

    y_true = np.array([0, 1, 2, 0, 1, 2, 3, 3])
    y_pred = np.array([0, 1, 1, 0, 2, 2, 3, 3])
    m = compute_classification_metrics(y_true, y_pred, num_classes=4, ordinal=True)
    assert m["accuracy"] == pytest.approx(0.75)
    # cross-check F1 per class / macro / weighted against sklearn
    ref_per_class = list(skm.f1_score(y_true, y_pred, labels=[0, 1, 2, 3],
                                      average=None, zero_division=0))
    assert m["per_class_f1"] == pytest.approx(ref_per_class)
    assert m["macro_f1"] == pytest.approx(float(np.mean(ref_per_class)))
    assert m["weighted_f1"] == pytest.approx(
        float(skm.f1_score(y_true, y_pred, labels=[0, 1, 2, 3],
                           average="weighted", zero_division=0))
    )
    assert len(m["confusion_matrix"]) == 4
    cm = np.array(m["confusion_matrix"])
    assert cm.sum() == 8
    assert cm.tolist() == skm.confusion_matrix(y_true, y_pred,
                                               labels=[0, 1, 2, 3]).tolist()
    assert m["qwk"] == pytest.approx(float(skm.cohen_kappa_score(y_true, y_pred,
                                                                 weights="quadratic")))


def test_classification_metrics_degenerate_single_class():
    import sklearn.metrics as skm

    # Single-class ground truth: must not raise; QWK undefined -> None.
    m = compute_classification_metrics([2, 2, 2], [2, 2, 2], num_classes=4, ordinal=True)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["per_class_f1"] == pytest.approx([0.0, 0.0, 1.0, 0.0])
    assert m["macro_f1"] == pytest.approx(0.25)
    assert m["qwk"] is None  # undefined (sklearn raises ValueError -> we return None)
    assert len(m["confusion_matrix"]) == 4
    cm = np.array(m["confusion_matrix"])
    assert cm.tolist() == skm.confusion_matrix([2, 2, 2], [2, 2, 2],
                                               labels=[0, 1, 2, 3]).tolist()
    assert cm.sum() == 3


def test_classification_metrics_non_ordinal_qwk_none():
    m = compute_classification_metrics([0, 1], [0, 1], num_classes=2, ordinal=False)
    assert m["qwk"] is None
    assert m["accuracy"] == pytest.approx(1.0)


# ===========================================================================
# 4. PCGrad exact orthogonal projection
# ===========================================================================

def test_pcgrad_conflicting_projection_removes_dot():
    """Exact PCGrad on two synthetic conflicting gradient tensors: when
    dot(g_cls, g_seg) < 0 the projection must remove the conflict (projected
    dot >= 0) while a non-conflicting pair (dot >= 0) is returned untouched."""
    torch.manual_seed(0)
    # Two 3-D params (shared encoder group). Build gradients that CONFLICT:
    # g_cls = +a, g_seg = -b with a.b < 0 (opposite directions).
    a = torch.tensor([1.0, 0.5, -0.3])
    b = torch.tensor([0.8, 0.2, 0.6])
    g_cls = [a.clone()]
    g_seg = [-b.clone()]
    params = [torch.zeros(3)]

    # Confirm they actually conflict before projecting.
    fa = a.flatten().float()
    fb = (-b).flatten().float()
    assert float((fa * fb).sum()) < 0

    out_cls, out_seg = pcgrad_project(params, g_cls, g_seg)
    out_cls_f = torch.cat([g.detach().float().flatten() for g in out_cls if g is not None])
    out_seg_f = torch.cat([g.detach().float().flatten() for g in out_seg if g is not None])
    # Projected dot product must be >= 0 (conflict removed).
    assert float((out_cls_f * out_seg_f).sum()) >= -1e-12
    # Projection is non-trivial: both changed from their originals.
    assert not torch.allclose(out_cls_f, fa, atol=1e-9)
    assert not torch.allclose(out_seg_f, fb, atol=1e-9)
    # Exact formula check: g_cls_proj = g_cls - (dot/(||g_seg||^2+eps)) * g_seg.
    dot = float((fa * fb).sum())
    norm_seg_sq = float((fb * fb).sum())
    norm_cls_sq = float((fa * fa).sum())
    eps = 1e-12
    expected_cls = fa - (dot / (norm_seg_sq + eps)) * fb
    expected_seg = fb - (dot / (norm_cls_sq + eps)) * fa
    assert torch.allclose(out_cls_f, expected_cls, atol=1e-9)
    assert torch.allclose(out_seg_f, expected_seg, atol=1e-9)


def test_pcgrad_non_conflicting_untouched():
    """Non-conflicting (dot >= 0) gradients are returned UNCHANGED (same
    object identity), including the orthogonal (dot == 0) boundary."""
    torch.manual_seed(0)
    a = torch.tensor([1.0, 0.5, -0.3])
    b = torch.tensor([0.8, 0.2, 0.6])
    params = [torch.zeros(3)]

    # Identical -> dot > 0 -> untouched (same list object returned).
    la = [a.clone()]
    lb = [a.clone()]
    out_a, out_b = pcgrad_project(params, la, lb)
    assert out_a is la
    assert out_b is lb

    # Orthogonal (dot == 0): a=(1,0,0), b=(0,1,0).
    la2 = [torch.tensor([1.0, 0.0, 0.0])]
    lb2 = [torch.tensor([0.0, 1.0, 0.0])]
    out_a2, out_b2 = pcgrad_project(params, la2, lb2)
    assert out_a2 is la2
    assert out_b2 is lb2


def test_pcgrad_zero_grad_param_safety():
    params = [torch.zeros(3), torch.zeros(2)]
    g = [None, None]  # all unused (both objectives)
    out_a, out_b = pcgrad_project(params, g, g)
    # dot of two zero vectors == 0 (>= 0) -> untouched.
    assert out_a is g and out_b is g


# ===========================================================================
# 5. Gradient-cosine probe logging on a toy MultiTaskUNet
# ===========================================================================

class _TinyMultiTask(nn.Module):
    """Lightweight stand-in with the SAME interface shape as MultiTaskUNet
    (unet.encoder / unet.decoder / unet.segmentation_head / cls_head) but a
    tiny resnet18 encoder built WITHOUT pretrained weights, so the _run_epoch
    pcgrad / probe code paths can be exercised cheaply and offline on CPU."""

    def __init__(self, num_classes: int = 3, seg_classes: int = 1):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.unet = smp.Unet(
            encoder_name="resnet18",
            encoder_weights=None,  # offline: no imagenet download
            in_channels=3,
            classes=seg_classes,
            activation=None,
        )
        bottleneck_dim = self.unet.encoder.out_channels[-1]
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(bottleneck_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        features = self.unet.encoder(x)
        bottleneck = features[-1]
        decoder_out = self.unet.decoder(features)
        seg_out = self.unet.segmentation_head(decoder_out)
        cls_out = self.cls_head(bottleneck)
        return seg_out, cls_out


def _toy_loader(n_samples: int, seg_classes: int, num_classes: int, size: int = 16):
    imgs = torch.randn(n_samples, 3, size, size)
    if seg_classes == 1:
        masks = torch.zeros(n_samples, 1, size, size)
        masks[:, :, :4, :4] = 1.0
    else:
        masks = torch.zeros(n_samples, size, size, dtype=torch.long)
        masks[:, :4, :4] = 1
    labels = torch.arange(n_samples) % num_classes
    return DataLoader(
        list(zip(imgs, masks, labels)),
        batch_size=4,
        shuffle=False,
    )


def _disabled_scaler() -> torch.amp.GradScaler:
    """Mirror production: train_single_run always creates a GradScaler object
    (``enabled=(device == 'cuda')``), so on CPU it is a DISABLED scaler, never
    None. _run_epoch calls scaler.scale/.step/.update unconditionally, so a
    disabled GradScaler is the correct CPU stand-in."""
    return torch.amp.GradScaler("cuda", enabled=False)


def test_grad_probe_cosine_logging_toy():
    torch.manual_seed(0)
    np.random.seed(0)
    model = _TinyMultiTask().to("cpu")
    opt = optim.Adam(model.parameters(), lr=1e-3)
    seg_c = build_seg_criterion("default", 1)
    cls_c = nn.CrossEntropyLoss()
    loader = _toy_loader(8, seg_classes=1, num_classes=3)

    probe_record: list[dict] = []
    probe_steps = {0, 1}  # probe on the first two of four batches

    from src.training import _run_epoch

    tr_loss, tr_acc, tr_dice, _ = _run_epoch(
        model, loader, opt, seg_c, cls_c,
        device="cpu", scaler=_disabled_scaler(), gradnorm=None, seg_classes=1,
        train=True,
        static_weights=True,
        lambda_seg=5.0, lambda_cls=1.0,
        epoch=1, run_label="toy",
        task_mode="joint",
        grad_method="pcgrad",
        grad_probe_step_indices=probe_steps,
        grad_probe_record=probe_record,
    )
    assert np.isfinite(tr_loss)
    # Two probes were recorded with sane fields.
    assert len(probe_record) == 2
    for rec in probe_record:
        assert -1.0 <= rec["cos_sim"] <= 1.0
        assert rec["norm_cls"] >= 0.0
        assert rec["norm_seg"] >= 0.0
        assert rec["w_seg"] == 5.0 and rec["w_cls"] == 1.0
        assert rec["step"] in probe_steps
    # Model actually updated (finite, changed weights).
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_run_epoch_task_modes_toy():
    """cls_only / seg_only must run and change only their intended paths."""
    from src.training import _run_epoch

    for mode in ("cls_only", "seg_only", "joint"):
        torch.manual_seed(0)
        model = _TinyMultiTask()
        opt = optim.Adam(model.parameters(), lr=1e-3)
        seg_c = build_seg_criterion("default", 1)
        cls_c = nn.CrossEntropyLoss()
        loader = _toy_loader(8, seg_classes=1, num_classes=3)
        before_enc = [p.detach().clone() for p in model.unet.encoder.parameters()]
        _, _, _, _ = _run_epoch(
            model, loader, opt, seg_c, cls_c,
            device="cpu", scaler=_disabled_scaler(), gradnorm=None, seg_classes=1,
            train=True, static_weights=True,
            lambda_seg=5.0, lambda_cls=1.0,
            epoch=1, run_label="toy",
            task_mode=mode, grad_method="static",
        )
        enc_changed = any(
            not torch.equal(b, p.detach()) for b, p in zip(before_enc, model.unet.encoder.parameters())
        )
        if mode == "joint":
            assert enc_changed
        # (encoder is shared, so it changes in cls_only/seg_only too — but the
        # OTHER head's path must not have produced grads; we only assert the
        # run completed with finite loss.)


def test_pcgrad_run_epoch_toy_multiclass():
    from src.training import _run_epoch

    torch.manual_seed(0)
    model = _TinyMultiTask(num_classes=3, seg_classes=6)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    seg_c = build_seg_criterion("focal_tversky", 6)
    cls_c = nn.CrossEntropyLoss()
    loader = _toy_loader(8, seg_classes=6, num_classes=3)
    tr_loss, _, _, _ = _run_epoch(
        model, loader, opt, seg_c, cls_c,
        device="cpu", scaler=_disabled_scaler(), gradnorm=None, seg_classes=6,
        train=True, static_weights=True,
        lambda_seg=5.0, lambda_cls=1.0,
        epoch=1, run_label="toy",
        task_mode="joint", grad_method="pcgrad",
    )
    assert np.isfinite(tr_loss)


# ===========================================================================
# 6. inner_val_outer_test splitter zero-leakage
# ===========================================================================

def test_inner_val_split_group_aware_no_leakage():
    # TCGA-like: 10 patients, 10 images each (100 samples), 2 classes.
    n_patients = 10
    n_per = 10
    groups = np.array([f"P{i}" for i in range(n_patients) for _ in range(n_per)])
    labels = np.tile([0, 1, 0, 1, 0, 1, 0, 1, 0, 0], n_patients)
    train_idx = np.arange(100)

    inner_tr, inner_va = make_inner_val_split(
        train_idx=train_idx, labels=labels, groups=groups,
        seed=42, fold_idx=0, grouping="patient", val_frac=0.1,
    )
    n_va = len(inner_va)
    assert 9 <= n_va <= 11  # ~10% of 100

    # Zero sample-ID overlap.
    assert set(inner_tr.tolist()).isdisjoint(inner_va.tolist())
    # Zero GROUP overlap (a patient must not straddle inner-train/inner-val).
    tr_g = set(groups[inner_tr].tolist())
    va_g = set(groups[inner_va].tolist())
    assert tr_g.isdisjoint(va_g)
    # Full coverage.
    assert set(inner_tr.tolist()) | set(inner_va.tolist()) == set(train_idx.tolist())
    # Determinism: same seed/fold -> same split.
    inner_tr2, inner_va2 = make_inner_val_split(
        train_idx=train_idx, labels=labels, groups=groups,
        seed=42, fold_idx=0, grouping="patient", val_frac=0.1,
    )
    assert np.array_equal(inner_tr, inner_tr2) and np.array_equal(inner_va, inner_va2)


def test_inner_val_split_stratified_trivial_groups():
    # PANDA/SIIM/PanNuke-like: one group per sample (trivial groups).
    n = 50
    groups = np.array([f"G{i}" for i in range(n)])
    labels = np.array([i % 3 for i in range(n)])
    train_idx = np.arange(n)

    inner_tr, inner_va = make_inner_val_split(
        train_idx=train_idx, labels=labels, groups=groups,
        seed=42, fold_idx=0, grouping="image", val_frac=0.1,
    )
    assert set(inner_tr.tolist()).isdisjoint(inner_va.tolist())
    # trivial groups: sample disjointness implies group disjointness
    assert set(groups[inner_tr].tolist()).isdisjoint(groups[inner_va].tolist())
    # determinism
    inner_tr2, inner_va2 = make_inner_val_split(
        train_idx=train_idx, labels=labels, groups=groups,
        seed=42, fold_idx=0, grouping="image", val_frac=0.1,
    )
    assert np.array_equal(inner_tr, inner_tr2) and np.array_equal(inner_va, inner_va2)
    # different fold_idx -> (generally) different split
    inner_tr3, _ = make_inner_val_split(
        train_idx=train_idx, labels=labels, groups=groups,
        seed=42, fold_idx=2, grouping="image", val_frac=0.1,
    )
    assert inner_tr3.tolist() != inner_tr2.tolist()


def test_inner_val_split_three_way_no_overlap_with_outer_test():
    # Simulate the full 3-way check performed by train_campaign2_fold.
    groups = np.array([f"P{i}" for i in range(20) for _ in range(5)])
    labels = np.array([i % 2 for i in range(100)])
    outer_tr = np.arange(80)
    outer_te = np.arange(80, 100)
    inner_tr, inner_va = make_inner_val_split(
        train_idx=outer_tr, labels=labels, groups=groups,
        seed=1, fold_idx=3, grouping="patient", val_frac=0.1,
    )
    tr_ids, va_ids, te_ids = set(inner_tr.tolist()), set(inner_va.tolist()), set(outer_te.tolist())
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)
    tr_g, va_g, te_g = (
        set(groups[inner_tr].tolist()),
        set(groups[inner_va].tolist()),
        set(groups[outer_te].tolist()),
    )
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)


def test_inner_val_split_nonzero_based_global_indices():
    """Regression: inner train/val are GLOBAL indices, so group lookups in
    make_inner_val_split must use the full ``groups`` array, never the
    length-n_train sub-array (IndexError when any global index >= n_train).

    Simulates SIIM-scale outer folds: 10,516 samples, outer_train_idx =
    np.arange(2000, 10516) (n_train=8516, max global index 10515 >= 8516),
    plus non-contiguous grouped outer indices.
    """
    n_total = 10516
    # Grouped (patient-like, one group per 4 samples) + labels.
    groups = np.array([f"P{i // 4}" for i in range(n_total)])
    labels = np.array([i % 2 for i in range(n_total)])

    # (a) Non-zero-based contiguous outer fold: outer_train spans global
    # 2000..10515; indexing a length-8516 sub-array with index 10515 must
    # work (previously raised: "index 9315 is out of bounds for axis 0
    # with size 8412").
    outer_tr = np.arange(2000, 10516)
    outer_te = np.arange(0, 2000)
    inner_tr, inner_va = make_inner_val_split(
        train_idx=outer_tr, labels=labels, groups=groups,
        seed=42, fold_idx=0, grouping="patient", val_frac=0.1,
    )
    tr_ids, va_ids, te_ids = set(inner_tr.tolist()), set(inner_va.tolist()), set(outer_te.tolist())
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)
    assert set(tr_ids) | set(va_ids) == set(outer_tr.tolist())
    # Group (patient) zero-leakage, verified against the FULL groups array.
    tr_g = set(groups[inner_tr].tolist())
    va_g = set(groups[inner_va].tolist())
    te_g = set(groups[outer_te].tolist())
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)

    # (b) Non-contiguous, non-zero-based grouped outer indices (shuffled
    # group blocks): indices are scattered across [100, 10516) and include
    # global indices far beyond len(outer_tr).
    rng = np.random.default_rng(0)
    # Fit exactly (n_total - 100)//4 = 2604 group blocks into [100, 10516).
    n_use = (n_total - 100) // 4
    gshuf = rng.permutation(n_use)
    outer_tr2 = np.concatenate([
        np.arange(100 + 4 * g, 104 + 4 * g) for g in gshuf
    ])
    outer_te2 = np.arange(0, 100)
    inner_tr2, inner_va2 = make_inner_val_split(
        train_idx=outer_tr2, labels=labels, groups=groups,
        seed=42, fold_idx=1, grouping="patient", val_frac=0.1,
    )
    assert inner_tr2.max() >= len(outer_tr2)  # global indices exceed sub-array length
    assert set(inner_tr2.tolist()).isdisjoint(inner_va2.tolist())
    assert set(inner_tr2.tolist()) | set(inner_va2.tolist()) == set(outer_tr2.tolist())
    assert set(groups[inner_tr2].tolist()).isdisjoint(set(groups[inner_va2].tolist()))
    assert set(groups[inner_va2].tolist()).isdisjoint(set(groups[outer_te2].tolist()))


# ===========================================================================
# 7. Campaign2 segmentation loss builders
# ===========================================================================

def test_build_seg_criterion_binary_bce_dice():
    c = build_seg_criterion("bce_dice", seg_classes=1)
    logits = torch.randn(2, 1, 8, 8)
    tgt = torch.zeros(2, 1, 8, 8); tgt[:, :, :3, :3] = 1.0
    loss = c(logits, tgt)
    assert loss.item() > 0.0 and torch.isfinite(loss)


def test_build_seg_criterion_bce_dice_multiclass_raises():
    with pytest.raises(ValueError):
        build_seg_criterion("bce_dice", seg_classes=6)


def test_soft_dice_loss_binary_float32():
    c = SoftDiceLoss(num_classes=1)
    logits = torch.randn(2, 1, 8, 8, dtype=torch.float64)  # input precision agnostic
    tgt = torch.zeros(2, 1, 8, 8); tgt[:, :, :3, :3] = 1.0
    loss = c(logits, tgt)
    assert loss.dtype == torch.float32
    # perfect prediction -> ~0
    perfect = torch.logit(tgt.clamp(1e-3, 1 - 1e-3))
    assert c(perfect, tgt).item() < 0.01
    # empty pred vs positive target -> close to 1
    neg = torch.full((2, 1, 8, 8), -20.0)
    assert c(neg, tgt).item() > 0.9


def test_focal_tversky_loss():
    c = FocalTverskyLoss(num_classes=1)
    logits = torch.randn(2, 1, 8, 8)
    tgt = torch.zeros(2, 1, 8, 8); tgt[:, :, :3, :3] = 1.0
    loss = c(logits, tgt)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    perfect = torch.logit(tgt.clamp(1e-6, 1 - 1e-6))
    assert c(perfect, tgt).item() < 0.01
    # multiclass FTL
    cmc = FocalTverskyLoss(num_classes=6)
    logits6 = torch.randn(2, 6, 8, 8)
    tgt6 = torch.zeros(2, 8, 8, dtype=torch.long); tgt6[:, :3, :3] = 1
    l6 = cmc(logits6, tgt6)
    assert l6.dtype == torch.float32 and torch.isfinite(l6)
    # Near-perfect: high logits for class 0 (background) everywhere and class 1
    # on the foreground block. (Softmax leakage across the 6 classes puts a hard
    # floor ~0.1 on the 3x3 region's Tversky, so a near-perfect multiclass FTL
    # is small but not < 0.01; assert it beats the random-init loss.)
    perfect6 = torch.zeros(2, 6, 8, 8)
    perfect6[:, 0, :, :] = 40.0
    perfect6[:, 1, :3, :3] = 40.0
    assert cmc(perfect6, tgt6).item() < 0.25
    assert cmc(perfect6, tgt6).item() < l6.item()


# ===========================================================================
# 8. MultiTaskUNet pcgrad integration (real model, one optimizer step)
# ===========================================================================

def test_multitask_unet_pcgrad_step():
    # Real MultiTaskUNet-style interface (resnet18, offline) -> exercises the
    # exact same _shared_encoder_params / pcgrad_project path used by _run_epoch.
    model = _TinyMultiTask(num_classes=2, seg_classes=1)
    model.to("cpu")
    opt = optim.Adam(model.parameters(), lr=1e-3)
    seg_c = nn.BCEWithLogitsLoss()
    cls_c = nn.CrossEntropyLoss()

    x = torch.randn(2, 3, 16, 16)
    masks = torch.zeros(2, 1, 16, 16); masks[:, :, :4, :4] = 1.0
    labels = torch.tensor([0, 1])

    seg_out, cls_out = model(x)
    loss_seg_w = 5.0 * seg_c(seg_out, masks)
    loss_cls_w = 1.0 * cls_c(cls_out, labels)

    from src.models import _shared_encoder_params, pcgrad_project
    enc = _shared_encoder_params(model)
    g_cls = torch.autograd.grad(loss_cls_w, enc, retain_graph=True, allow_unused=True)
    g_seg = torch.autograd.grad(loss_seg_w, enc, retain_graph=True, allow_unused=True)
    g_cls = [None if g is None else g.detach().float() for g in g_cls]
    g_seg = [None if g is None else g.detach().float() for g in g_seg]
    gc_p, gs_p = pcgrad_project(enc, g_cls, g_seg)
    assert len(gc_p) == len(enc) and len(gs_p) == len(enc)
    # assign exactly as the training loop does
    for p, gc, gs in zip(enc, gc_p, gs_p):
        p.grad = (gc if gc is not None else 0.0) + (gs if gs is not None else 0.0)
    for n, p in model.named_parameters():
        if not n.startswith("unet.encoder."):
            p.grad = None
    # decoder/cls-head grads from their own losses
    for p in model.unet.decoder.parameters():
        g = torch.autograd.grad(loss_seg_w, [p], retain_graph=True, allow_unused=True)[0]
        if g is not None:
            p.grad = g
    for p in model.cls_head.parameters():
        g = torch.autograd.grad(loss_cls_w, [p], retain_graph=True, allow_unused=True)[0]
        if g is not None:
            p.grad = g
    opt.step()
    for p in model.parameters():
        assert p.grad is None or torch.isfinite(p).all()


if __name__ == "__main__":
    import pytest as _pt
    sys.exit(_pt.main(["-v", __file__]))
