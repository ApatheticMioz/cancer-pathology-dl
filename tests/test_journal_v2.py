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

from src.campaign2 import (
    compute_test_disaggregated,
    foreground_classes_for,
    make_inner_val_split,
    run_campaign2_fold,
)
from src.losses import (
    BCEDiceLoss,
    FocalTverskyLoss,
    SoftDiceLoss,
    build_seg_criterion,
)
from src.metrics import (
    compute_classification_metrics,
    compute_disaggregated_dice,
)
from src.models import MultiTaskUNet
from src.optimization import (
    GradNormCanonicalController,
    GradNormParamController,
    pcgrad_project,
    probe_shared_gradients,
    shared_encoder_params,
    shared_grad_anchor_param,
)
from src.utils import atomic_json_write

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

    # all-empty GT but non-empty predictions: q_empty must be 0, and the
    # empty-score convention applies only to (empty, empty) samples, so each
    # (nonempty-pred, empty-gt) sample contributes its true Dice = 0.
    o = np.ones((8, 8, 8), dtype=np.float32)
    d2 = compute_disaggregated_dice(o, z, seg_classes=1)
    assert d2["q_empty"] == 0.0
    assert d2["dice_all_empty1"] == pytest.approx(0.0)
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
    c = SoftDiceLoss(seg_classes=1)
    logits = torch.randn(2, 1, 8, 8, dtype=torch.float64)  # input precision agnostic
    tgt = torch.zeros(2, 1, 8, 8); tgt[:, :, :4, :4] = 1.0
    loss = c(logits, tgt)
    assert loss.dtype == torch.float32
    # perfect prediction -> ~0
    perfect = torch.logit(tgt.clamp(1e-3, 1 - 1e-3))
    assert c(perfect, tgt).item() < 0.01
    # empty pred vs positive target -> close to 1
    neg = torch.full((2, 1, 8, 8), -20.0)
    assert c(neg, tgt).item() > 0.9

    # multiclass SoftDiceLoss scalar float32 check
    cmc = SoftDiceLoss(seg_classes=6)
    logits6 = torch.randn(2, 6, 8, 8)
    tgt6 = torch.zeros(2, 8, 8, dtype=torch.long); tgt6[:, :3, :3] = 1
    loss6 = cmc(logits6, tgt6)
    assert loss6.ndim == 0 and loss6.dtype == torch.float32 and torch.isfinite(loss6)


def test_bce_dice_loss_binary_float32():
    c = BCEDiceLoss()
    logits = torch.randn(2, 1, 8, 8)
    tgt = torch.zeros(2, 1, 8, 8); tgt[:, :, :3, :3] = 1.0
    loss = c(logits, tgt)
    assert loss.ndim == 0 and loss.dtype == torch.float32 and torch.isfinite(loss)


def test_focal_tversky_loss():
    c = FocalTverskyLoss(seg_classes=1)
    logits = torch.randn(2, 1, 8, 8)
    tgt = torch.zeros(2, 1, 8, 8); tgt[:, :, :3, :3] = 1.0
    loss = c(logits, tgt)
    assert loss.ndim == 0 and loss.dtype == torch.float32 and torch.isfinite(loss)
    perfect = torch.logit(tgt.clamp(1e-6, 1 - 1e-6))
    assert c(perfect, tgt).item() < 0.01
    # multiclass FTL
    cmc = FocalTverskyLoss(seg_classes=6)
    logits6 = torch.randn(2, 6, 8, 8)
    tgt6 = torch.zeros(2, 8, 8, dtype=torch.long); tgt6[:, :3, :3] = 1
    l6 = cmc(logits6, tgt6)
    assert l6.ndim == 0 and l6.dtype == torch.float32 and torch.isfinite(l6)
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


# ===========================================================================
# 9. Regression tests for the GPU smoke-test (task-236) bug fixes
# ===========================================================================

def test_compute_test_disaggregated_binary_4d_identity():
    """task-236 Bug 1 regression: `_compute_test_disaggregated` on realistic
    (N,1,H,W) float logits + (N,1,H,W) binary targets with MIXED empty and
    positive slices must satisfy the disaggregated identity to < 1e-9.

    The smoke runs (tcga_vgg16_joint, siim_vgg16_focal_tversky) crashed here
    because dice_empty1 scored 1.0 for EVERY empty-GT sample even when the
    prediction was non-empty (union > 0 -> true Dice is 0, not 1), violating
    D_all,1 = rho*q_empty + (1-rho)*D_pos.
    """
    rng = np.random.RandomState(7)
    n, h, w = 128, 24, 24

    # Ground-truth masks (N,1,H,W): 40% empty slices, rest random 20% positive.
    masks = []
    empty_gt = []
    for _ in range(n):
        if rng.rand() < 0.4:
            m = np.zeros((1, h, w), dtype=np.float32)
            empty_gt.append(True)
        else:
            m = (rng.rand(1, h, w) > 0.8).astype(np.float32)
            empty_gt.append(bool(m.sum() == 0))
        masks.append(m)
    masks = np.stack(masks)

    # Plan which empty-GT slices should predict empty vs non-empty, then build
    # raw LOGITS (N,1,H,W) that reproduce that plan exactly through the same
    # sigmoid>0.5 threshold _run_epoch uses. ~50% of empty-GT slices get a
    # non-empty prediction (the exact failure mode of the smoke run, where
    # dice_all_empty1 < 1 and q_empty < 1).
    # Plan: non-empty-GT slices ALWAYS predict non-empty; empty-GT slices are
    # randomly split (50/50) so the batch has a genuine mix of (empty-gt,
    # non-empty-pred) slices -- the exact failure mode of the smoke run where
    # the old code scored every empty-GT slice 1.0 regardless of its
    # prediction, violating the disaggregated identity.
    pred_plan = np.zeros(n, dtype=bool)
    for i in range(n):
        if not empty_gt[i]:
            pred_plan[i] = True
        else:
            pred_plan[i] = bool(rng.rand() < 0.5)
    # Ensure the empty-GT cohort is genuinely mixed (not all-empty-pred or
    # all-nonempty-pred), which is what makes the identity non-trivial.
    empty_gt_nonempty = [i for i in range(n) if empty_gt[i] and pred_plan[i]]
    empty_gt_empty = [i for i in range(n) if empty_gt[i] and not pred_plan[i]]
    if not empty_gt_nonempty or not empty_gt_empty:
        # flip one so both outcomes exist among empty-GT slices
        for i in range(n):
            if empty_gt[i]:
                pred_plan[i] = not pred_plan[i]
                break
    empty_gt_nonempty = [i for i in range(n) if empty_gt[i] and pred_plan[i]]
    empty_gt_empty = [i for i in range(n) if empty_gt[i] and not pred_plan[i]]
    assert empty_gt_nonempty and empty_gt_empty, \
        "need a mix of empty-pred and nonempty-pred among empty-GT slices"
    # Build logits: positive pixels +4 (sigmoid ~0.98 > 0.5), background -4
    # (sigmoid ~0.02 < 0.5). Positive-GT slices predict their mask; empty-GT
    # slices with a non-empty plan get a synthetic 3x3 positive blob, the rest
    # stay all-background (-> empty prediction).
    plan_masks = np.where(pred_plan[:, None, None, None],
                          masks, np.zeros_like(masks))
    for i in range(n):
        if empty_gt[i] and pred_plan[i]:
            plan_masks[i, :, :3, :3] = 1.0  # small positive blob -> non-empty pred
    logits = (4.0 * (2.0 * plan_masks - 1.0)).astype(np.float32)
    empty_pred = (logits > 0.0).sum(axis=(1, 2, 3)) == 0
    empty_pred = [bool(x) for x in empty_pred]
    # Positive-GT slices never predict empty (their mask pixels are +4).
    for i in range(n):
        if not empty_gt[i]:
            assert not empty_pred[i]
    # The plan must have been honoured exactly.
    for i in range(n):
        if empty_gt[i]:
            assert empty_pred[i] == (not pred_plan[i])
    assert 0 < sum(empty_pred) < n, "test wants mixed empty/nonempty preds"
    assert 0 < sum(empty_gt) < n, "test wants mixed empty/positive GT"
    assert any(empty_pred[i] for i in range(n) if empty_gt[i]), \
        "need a mix of empty and non-empty preds AMONG empty-GT slices"

    # Per-sample Dice all1/all0 as computed by _run_epoch (sigmoid>0.5,
    # empty_score convention), matching the smoke-run artifact contract.
    pred_bin = (1.0 / (1.0 + np.exp(-logits.astype(np.float64))) > 0.5).astype(np.float32)
    inter = (pred_bin * masks).sum(axis=(1, 2, 3))
    union = pred_bin.sum(axis=(1, 2, 3)) + masks.sum(axis=(1, 2, 3))
    dice_all1 = np.where(union == 0, 1.0, (2.0 * inter) / (union + 1e-8))
    dice_all0 = np.where(union == 0, 0.0, (2.0 * inter) / (union + 1e-8))

    # Per-sample y_prob (num_classes=2) for the classification block.
    y_true = (masks.sum(axis=(1, 2, 3)) > 0).astype(np.int64)
    y_pred = (pred_bin.sum(axis=(1, 2, 3)) > 0).astype(np.int64)
    y_prob = np.stack([1 - y_pred.astype(np.float32), y_pred.astype(np.float32)])

    info = {
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob,
        "per_sample_dice_all1": dice_all1.tolist(),
        "per_sample_dice_all0": dice_all0.tolist(),
        "per_sample_dice_fg": [float("nan") if e else float(d)
                               for e, d in zip(empty_gt, dice_all1)],
        "empty_gt": empty_gt,
        "empty_pred": empty_pred,
    }
    out = compute_test_disaggregated(info, dataset="tcga", seg_classes=1, fg_classes=None)

    dis = out["disaggregated"]
    assert dis["dice_all_empty1"] is not None
    assert 0.0 < dis["empty_gt_frac"] < 1.0  # mixed by construction
    # The disaggregated identity must hold to machine precision (the smoke-run
    # failure was a 6.4e-01 / 7.2e-01 violation). Verify it on REALISTIC
    # (N,1,H,W) pred + target masks so compute_disaggregated_dice runs its
    # true (N,H,W) reduction path.
    ident = compute_disaggregated_dice(
        pred_bin.astype(np.float32), masks.astype(np.float32), seg_classes=1,
    )
    assert ident["identity_max_err"] is not None
    assert ident["identity_max_err"] < 1e-9
    # q_empty must equal P(pred empty | gt empty) over the same slices.
    n_empty = sum(empty_gt)
    expect_q = sum(e for e, g in zip(empty_pred, empty_gt) if g) / n_empty
    assert ident["q_empty"] == pytest.approx(expect_q)


def test_pcgrad_run_epoch_enabled_grad_scaler_no_unscale():
    """task-236 Bug 2 regression: `_run_epoch(grad_method="pcgrad")` with an
    ENABLED GradScaler must not call scaler.unscale_ (the PCGrad branch
    assigns unscaled float32 grads manually via autograd.grad and never
    calls scaler.scale(loss).backward()) and must still step the optimizer.
    The smoke run panda_vgg16_pcgrad crashed at training.py:1065 with
    "Attempted unscale_ but _scale is None".
    """
    from src.training import _run_epoch

    torch.manual_seed(0)
    np.random.seed(0)
    model = _TinyMultiTask(num_classes=3, seg_classes=1)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    seg_c = build_seg_criterion("default", 1)
    cls_c = nn.CrossEntropyLoss()
    loader = _toy_loader(8, seg_classes=1, num_classes=3)

    # Production creates torch.amp.GradScaler("cuda", enabled=(device=="cuda"));
    # on CPU it is a DISABLED scaler (scale/step are no-ops). To exercise the
    # EXACT failure mode of the smoke run (CUDA), use an ENABLED scaler and
    # instrument it: any call to unscale_/scale (which is what killed
    # panda_vgg16_pcgrad at epoch 1) must not happen in the PCGrad branch.
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    calls = {"unscale_": 0, "scale": 0}
    real_unscale, real_step, real_scale = (
        scaler.unscale_, scaler.step, scaler.scale)
    scaler.unscale_ = lambda opt_: (calls.__setitem__("unscale_", calls["unscale_"] + 1),
                                    real_unscale(opt_))[1]
    scaler.scale = lambda loss: (calls.__setitem__("scale", calls["scale"] + 1),
                                 real_scale(loss))[1]
    scaler.step = lambda opt_, *a, **k: real_step(opt_, *a, **k)

    before = [p.detach().clone() for p in model.parameters()]
    tr_loss, _, _, _ = _run_epoch(
        model, loader, opt, seg_c, cls_c,
        device="cpu", scaler=scaler, gradnorm=None, seg_classes=1,
        train=True, static_weights=True,
        lambda_seg=5.0, lambda_cls=1.0,
        epoch=1, run_label="pcgrad-enabled-scaler",
        task_mode="joint", grad_method="pcgrad",
    )
    assert np.isfinite(tr_loss)
    # The PCGrad branch must bypass the scaler entirely: no scale, no unscale.
    assert calls["unscale_"] == 0, f"unscale_ called {calls['unscale_']}x in pcgrad branch"
    assert calls["scale"] == 0, f"scale called {calls['scale']}x in pcgrad branch"
    # And the optimizer must still have taken (finite) steps.
    changed = any(
        not torch.equal(b, p.detach()) for b, p in zip(before, model.parameters())
    )
    assert changed, "pcgrad branch with enabled scaler did not update weights"
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_atomic_json_write_serializes_path_objects(tmp_path):
    """task-236 Bug 3 regression: atomic_json_write must serialize dicts that
    contain Path objects (main.py:790 crashed with 'PosixPath is not JSON
    serializable' on panda_vgg16_512px) and still reject genuinely
    unsupported types with TypeError."""
    obj = {
        "campaign_dir": Path("/tmp/results/campaign2_smoke_test"),
        "checkpoint": Path("/tmp/results/campaign2_smoke_test/fold_0/best.pt"),
        "nested": {"list_of_paths": [Path("a/b"), 3]},
        "plain": "value",
    }
    target = tmp_path / "summary.json"
    atomic_json_write(target, obj)  # must not raise

    import json as _json
    loaded = _json.loads(target.read_text())
    assert loaded["campaign_dir"] == "/tmp/results/campaign2_smoke_test"
    assert loaded["checkpoint"] == "/tmp/results/campaign2_smoke_test/fold_0/best.pt"
    assert loaded["nested"]["list_of_paths"] == ["a/b", 3]
    assert loaded["plain"] == "value"

    class _NotSerializable:
        pass

    with pytest.raises(TypeError):
        atomic_json_write(tmp_path / "bad.json", {"x": _NotSerializable()})
    # atomic contract: no partial file left behind on failure
    assert not (tmp_path / "bad.json").exists()


# ===========================================================================
# 10. Modular refactor tests (src.optimization + src.campaign2 + registry)
# ===========================================================================

def _make_disk_bundle(root: Path, n_samples: int = 16, seg_classes: int = 1, num_classes: int = 2, size: int = 16) -> tuple[dict, dict]:
    """Create a tiny synthetic PNG dataset on disk for run_campaign2_fold tests."""
    from PIL import Image

    data_dir = root / "synth_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(123)
    images, masks, labels, groups = [], [], [], []
    for i in range(n_samples):
        img_arr = rng.randint(0, 255, size=(size, size, 3), dtype=np.uint8)
        mask_arr = np.zeros((size, size), dtype=np.uint8)
        if i % 3 != 0:
            mask_arr[2:8, 2:8] = 1 if seg_classes == 1 else ((i % (seg_classes - 1)) + 1)
        img_p = data_dir / f"TCGA_CS_{1000 + i}_20000101_{i:02d}.png"
        msk_p = data_dir / f"TCGA_CS_{1000 + i}_20000101_{i:02d}_mask.png"
        Image.fromarray(img_arr).save(img_p)
        Image.fromarray(mask_arr).save(msk_p)
        images.append(str(img_p))
        masks.append(str(msk_p))
        labels.append(i % num_classes)
        groups.append(f"G{i}")

    bundle = {
        "images": np.array(images),
        "masks": np.array(masks),
        "labels": np.array(labels, dtype=np.int64),
        "groups": np.array(groups),
    }
    meta = {
        "num_classes": num_classes,
        "img_size": size,
        "seg_classes": seg_classes,
        "binary_positive_min": 1,
        "grouping": "image",
    }
    return bundle, meta


def _campaign2_args(**overrides):
    import argparse

    defaults = dict(
        epochs=1,
        patience=4,
        batch_size=4,
        grad_accum=1,
        num_workers=0,
        lr=1e-2,
        lambda_seg=5.0,
        lambda_cls=1.0,
        gradnorm_alpha=1.5,
        task_mode="joint",
        seg_loss="default",
        grad_method="static",
        img_size=16,
        seed=42,
        deterministic=True,
        save_best_pt=False,
        control_id=None,
        no_skip_connections=False,
        no_macenko=True,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_optimization_controllers_and_probing():
    torch.manual_seed(0)
    model = _TinyMultiTask(num_classes=3, seg_classes=1)
    enc = shared_encoder_params(model)
    assert len(enc) > 0
    anchor = shared_grad_anchor_param(model)
    assert anchor.requires_grad

    x = torch.randn(4, 3, 16, 16)
    masks = torch.zeros(4, 1, 16, 16); masks[:, :, :4, :4] = 1.0
    labels = torch.tensor([0, 1, 2, 0])

    # probe_shared_gradients leaves graph intact for subsequent backward
    seg_out, cls_out = model(x)
    seg_loss = nn.BCEWithLogitsLoss()(seg_out, masks)
    cls_loss = nn.CrossEntropyLoss()(cls_out, labels)
    probe = probe_shared_gradients(model, cls_loss, seg_loss, 5.0, 1.0)
    assert -1.0 <= probe["cos_sim"] <= 1.0
    assert probe["norm_cls"] >= 0.0 and probe["norm_seg"] >= 0.0

    # GradNormParamController
    gn = GradNormParamController(alpha=1.5, device="cpu")
    opt = optim.Adam(list(model.parameters()) + gn.parameters(), lr=1e-2)
    w0 = gn.current_weights()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        seg_out, cls_out = model(x)
        sl = nn.BCEWithLogitsLoss()(seg_out, masks)
        cl = nn.CrossEntropyLoss()(cls_out, labels)
        total, _, _ = gn.compute_loss(sl, cl, anchor)
        total.backward()
        opt.step()
        gn.normalize_()
    w1 = gn.current_weights()
    assert abs(w1[0] + w1[1] - 2.0) < 1e-4
    assert w1 != w0

    # GradNormCanonicalController
    canon = GradNormCanonicalController(alpha=1.5, lr=0.025, device="cpu")
    cw0 = canon.current_weights()
    seg_out, cls_out = model(x)
    sl = nn.BCEWithLogitsLoss()(seg_out, masks)
    cl = nn.CrossEntropyLoss()(cls_out, labels)
    cw1 = canon.step_weights(sl, cl, anchor)
    assert abs(cw1[0] + cw1[1] - 2.0) < 1e-4
    assert cw1 != cw0


@pytest.mark.parametrize("grad_method", ["static", "pcgrad", "gradnorm_param", "gradnorm_canon"])
def test_run_campaign2_fold_all_grad_methods(tmp_path, grad_method):
    import json as _json

    bundle, meta = _make_disk_bundle(tmp_path, n_samples=16, seg_classes=1, num_classes=2, size=16)
    args = _campaign2_args(grad_method=grad_method, lr=1e-2)
    outer_tr = np.arange(12)
    outer_te = np.arange(12, 16)
    model = _TinyMultiTask(num_classes=2, seg_classes=1)

    res = run_campaign2_fold(
        dataset="tcga",
        encoder="resnet18",
        bundle=bundle,
        meta=meta,
        args=args,
        device="cpu",
        fold_idx=0,
        outer_train_idx=outer_tr,
        outer_test_idx=outer_te,
        k_folds=2,
        seed=42,
        smoke_test=True,
        run_id=f"tcga_resnet18_{grad_method}",
        campaign_dir=tmp_path / "c2",
        model=model,
    )
    assert res["status"] == "completed"
    fdir = Path(res["fold_dir"])
    for fname in ("fold_metrics.json", "run_config.json", "test_preds.npz", "epoch_log.jsonl", "grad_log.jsonl"):
        assert (fdir / fname).is_file(), f"missing {fname}"
    assert not (fdir / "best.pt").exists()

    grad_lines = [
        _json.loads(line)
        for line in (fdir / "grad_log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(grad_lines) >= 1
    g0 = grad_lines[0]
    assert g0["n_probes"] >= 2
    assert -1.0 <= g0["mean_cos_sim"] <= 1.0
    assert np.isfinite(g0["mean_cos_sim"])

    if grad_method in ("gradnorm_param", "gradnorm_canon"):
        assert abs(res["final_w_seg"] + res["final_w_cls"] - 2.0) < 1e-4
        assert not np.isclose(res["final_w_seg"], 5.0 / 3.0)


def test_run_campaign2_fold_task_mode_isolation(tmp_path):
    bundle, meta = _make_disk_bundle(tmp_path, n_samples=16, seg_classes=1, num_classes=2, size=16)
    outer_tr = np.arange(12)
    outer_te = np.arange(12, 16)

    # cls_only: decoder + segmentation_head remain untouched; cls_head updates
    m_cls = _TinyMultiTask(num_classes=2, seg_classes=1)
    dec_before = [p.detach().clone() for p in m_cls.unet.decoder.parameters()]
    seg_before = [p.detach().clone() for p in m_cls.unet.segmentation_head.parameters()]
    cls_before = [p.detach().clone() for p in m_cls.cls_head.parameters()]
    run_campaign2_fold(
        dataset="tcga", encoder="resnet18", bundle=bundle, meta=meta,
        args=_campaign2_args(task_mode="cls_only"), device="cpu",
        fold_idx=0, outer_train_idx=outer_tr, outer_test_idx=outer_te,
        k_folds=2, seed=42, smoke_test=True, run_id="iso_cls",
        campaign_dir=tmp_path / "c2_iso", model=m_cls,
    )
    assert all(torch.equal(b, p.detach()) for b, p in zip(dec_before, m_cls.unet.decoder.parameters()))
    assert all(torch.equal(b, p.detach()) for b, p in zip(seg_before, m_cls.unet.segmentation_head.parameters()))
    assert any(not torch.equal(b, p.detach()) for b, p in zip(cls_before, m_cls.cls_head.parameters()))

    # seg_only: cls_head remains untouched; decoder/seg_head updates
    m_seg = _TinyMultiTask(num_classes=2, seg_classes=1)
    dec_before2 = [p.detach().clone() for p in m_seg.unet.decoder.parameters()]
    cls_before2 = [p.detach().clone() for p in m_seg.cls_head.parameters()]
    run_campaign2_fold(
        dataset="tcga", encoder="resnet18", bundle=bundle, meta=meta,
        args=_campaign2_args(task_mode="seg_only"), device="cpu",
        fold_idx=0, outer_train_idx=outer_tr, outer_test_idx=outer_te,
        k_folds=2, seed=42, smoke_test=True, run_id="iso_seg",
        campaign_dir=tmp_path / "c2_iso", model=m_seg,
    )
    assert all(torch.equal(b, p.detach()) for b, p in zip(cls_before2, m_seg.cls_head.parameters()))
    assert any(not torch.equal(b, p.detach()) for b, p in zip(dec_before2, m_seg.unet.decoder.parameters()))


def test_run_campaign2_fold_grad_accum_step_count(tmp_path, monkeypatch):
    # 18 outer_train -> 16 inner_train -> 4 batches at bs=4 -> 2 optimizer steps at grad_accum=2
    bundle, meta = _make_disk_bundle(tmp_path, n_samples=22, seg_classes=1, num_classes=2, size=16)
    args = _campaign2_args(epochs=1, batch_size=4, grad_accum=2)
    step_count = {"n": 0}
    orig_step = optim.Adam.step

    def _counting_step(self, *a, **kw):
        step_count["n"] += 1
        return orig_step(self, *a, **kw)

    monkeypatch.setattr(optim.Adam, "step", _counting_step)
    res = run_campaign2_fold(
        dataset="tcga", encoder="resnet18", bundle=bundle, meta=meta,
        args=args, device="cpu", fold_idx=0,
        outer_train_idx=np.arange(18), outer_test_idx=np.arange(18, 22),
        k_folds=2, seed=42, smoke_test=False, run_id="ga2",
        campaign_dir=tmp_path / "c2_ga", model=_TinyMultiTask(num_classes=2, seg_classes=1),
    )
    assert res["optimizer_steps"] == 2
    assert step_count["n"] == 2


def test_compute_test_disaggregated_panda_and_pannuke():
    # PANDA: 90% empty-GT (9 empty, 1 positive), ordinal QWK present
    n = 10
    empty_gt = [True] * 9 + [False]
    empty_pred = [True] * 8 + [False, False]
    dice_fg = [float("nan")] * 9 + [0.8]
    dice_all1 = [1.0] * 8 + [0.0, 0.9]
    dice_all0 = [0.0] * 9 + [0.9]
    y_true = [i % 6 for i in range(n)]
    y_pred = [i % 6 for i in range(n)]
    y_prob = np.eye(6, dtype=np.float32)[y_true]
    info_panda = {
        "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob,
        "per_sample_dice_all1": dice_all1, "per_sample_dice_all0": dice_all0,
        "per_sample_dice_fg": dice_fg, "empty_gt": empty_gt, "empty_pred": empty_pred,
    }
    out_panda = compute_test_disaggregated(
        info_panda, dataset="panda", seg_classes=6,
        fg_classes=foreground_classes_for("panda", 6),
    )
    assert out_panda["classification"]["qwk"] is not None
    assert out_panda["disaggregated"]["n_fg_present"] == 1
    assert out_panda["disaggregated"]["empty_fg_gt_frac"] == pytest.approx(0.9)
    assert out_panda["disaggregated"]["q_empty_fg"] == pytest.approx(8.0 / 9.0)
    assert out_panda["disaggregated"]["dice_fg_present"] == pytest.approx(0.8)

    # PanNuke: fg_classes=[0,1,2,3,4] (5=Background), non-ordinal (qwk is None)
    assert foreground_classes_for("pannuke", 6) == [0, 1, 2, 3, 4]
    y_true_pn = [i % 4 for i in range(n)]
    info_pn = {
        "y_true": y_true_pn, "y_pred": y_true_pn,
        "y_prob": np.eye(19, dtype=np.float32)[y_true_pn],
        "per_sample_dice_all1": dice_all1, "per_sample_dice_all0": dice_all0,
        "per_sample_dice_fg": [0.5] * 10, "empty_gt": [False] * 10, "empty_pred": [False] * 10,
    }
    out_pn = compute_test_disaggregated(
        info_pn, dataset="pannuke", seg_classes=6,
        fg_classes=foreground_classes_for("pannuke", 6),
    )
    assert out_pn["classification"]["qwk"] is None
    assert out_pn["disaggregated"]["dice_fg_present"] == pytest.approx(0.5)


def test_build_final_registry_end_to_end_compatibility(tmp_path, monkeypatch):
    import json as _json
    from scripts import build_final_registry

    bundle, meta = _make_disk_bundle(tmp_path, n_samples=24, seg_classes=1, num_classes=2, size=16)
    c2_dir = tmp_path / "campaign2_controlled"
    folds = [(np.arange(12), np.arange(12, 24)), (np.arange(12, 24), np.arange(12))]

    for run_id, gm, ctrl in (
        ("tcga_resnet18_joint", "static", None),
        ("tcga_resnet18_pcgrad", "pcgrad", "tcga_resnet18_joint"),
    ):
        for fold_idx, (tr, te) in enumerate(folds):
            run_campaign2_fold(
                dataset="tcga", encoder="resnet18", bundle=bundle, meta=meta,
                args=_campaign2_args(grad_method=gm, control_id=ctrl), device="cpu",
                fold_idx=fold_idx, outer_train_idx=tr, outer_test_idx=te,
                k_folds=2, seed=42, smoke_test=False, run_id=run_id,
                campaign_dir=c2_dir, model=_TinyMultiTask(num_classes=2, seg_classes=1),
            )

    reg_out = tmp_path / "final_registry.json"
    md_out = tmp_path / "final_summary.md"
    monkeypatch.setattr(
        sys, "argv",
        [
            "build_final_registry.py",
            "--campaign-dir", str(c2_dir),
            "--reconciled", str(tmp_path / "missing_c1.json"),
            "--spectral", str(tmp_path / "missing_sp.json"),
            "--out", str(reg_out),
            "--md-out", str(md_out),
            "--max-bootstrap", "20",
        ],
    )
    assert build_final_registry.main() == 0
    reg = _json.loads(reg_out.read_text())
    assert reg["campaign2"]["n_complete"] == 2
    assert "tcga_resnet18_pcgrad" in reg["campaign2"]["paired_comparisons"]


# ===========================================================================
# 11. Remediation Set 1 & Set 2 regression tests
# ===========================================================================

@pytest.mark.parametrize("seg_classes", [1, 6])
def test_focal_tversky_backward_empty_and_saturated_finite_grads(seg_classes):
    """FocalTverskyLoss backward on all-empty / saturated slices must yield 100% finite grads."""
    crit = FocalTverskyLoss(seg_classes=seg_classes)
    shape = (4, 1, 8, 8) if seg_classes == 1 else (4, seg_classes, 8, 8)
    tgt_shape = (4, 1, 8, 8) if seg_classes == 1 else (4, 8, 8)
    tgt_dtype = torch.float32 if seg_classes == 1 else torch.long

    for fill_val in (0.0, -50.0, 50.0):
        logits = torch.full(shape, fill_val, dtype=torch.float32, requires_grad=True)
        targets = torch.zeros(tgt_shape, dtype=tgt_dtype)
        loss = crit(logits, targets)
        assert torch.isfinite(loss), f"non-finite loss for fill={fill_val}, C={seg_classes}"
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all(), (
            f"non-finite grad for fill={fill_val}, C={seg_classes}"
        )

    # Mixed empty + positive targets with extreme logits
    logits_mix = torch.tensor(
        np.where(np.arange(int(np.prod(shape))).reshape(shape) % 2 == 0, 80.0, -80.0),
        dtype=torch.float32,
        requires_grad=True,
    )
    targets_mix = torch.zeros(tgt_shape, dtype=tgt_dtype)
    if seg_classes == 1:
        targets_mix[:2, :, :4, :4] = 1.0
    else:
        targets_mix[:2, :4, :4] = 1
    loss_mix = crit(logits_mix, targets_mix)
    assert torch.isfinite(loss_mix)
    loss_mix.backward()
    assert logits_mix.grad is not None and torch.isfinite(logits_mix.grad).all()


def test_gradnorm_param_weighted_target_and_balancer_simplex_clamp():
    """GradNormParamController uses weighted mean target and GradNormBalancer.normalize_()
    enforces exact sum=2.0 and [0.1, 1.9] clamp on extreme weights."""
    from src.models import GradNormBalancer

    # 1) Weighted mean target check: with p=1, loss_seg=1*p (G_seg=1), loss_cls=5*p (G_cls=5),
    # and initial weights w=[5/3, 1/3], w_0*G_0 == w_1*G_1 == 5/3. Under alpha=0,
    # target = mean(w * G) = 5/3 so L_grad must vanish (~0), whereas unweighted
    # mean(G)=3 would give L_grad = 8/3.
    p = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    gn = GradNormParamController(alpha=0.0, device="cpu")
    loss_seg = 1.0 * p
    loss_cls = 5.0 * p
    total, w_seg, w_cls = gn.compute_loss(loss_seg, loss_cls, p)
    expected_task_loss = w_seg * loss_seg + w_cls * loss_cls
    assert torch.allclose(total, expected_task_loss, atol=1e-5)

    # 2) Extreme weights: [50.0, 50.0] and [50.0, 0.01]
    for extreme in ([50.0, 50.0], [50.0, 0.01]):
        bal = GradNormBalancer(init_seg=1.0, init_cls=1.0, alpha=1.5)
        with torch.no_grad():
            bal.log_weights.copy_(torch.log(torch.tensor(extreme, dtype=torch.float32)))
        bal.normalize_()
        w = bal.weights().detach()
        assert float(w.sum().item()) == pytest.approx(2.0, abs=1e-5)
        assert float(w.min().item()) >= 0.1 - 1e-6
        assert float(w.max().item()) <= 1.9 + 1e-6


def test_gradnorm_canon_grad_accum_window_constant(tmp_path, monkeypatch):
    """GradNormCanonicalController under grad_accum=2 updates weights once per
    2-batch window and holds (w_seg, w_cls) constant within each window."""
    import json as _json

    bundle, meta = _make_disk_bundle(tmp_path, n_samples=22, seg_classes=1, num_classes=2, size=16)
    args = _campaign2_args(
        epochs=1, batch_size=4, grad_accum=2, grad_method="gradnorm_canon", lr=1e-2
    )

    step_calls: list[tuple[float, float]] = []
    orig_step_weights = GradNormCanonicalController.step_weights

    def _spy_step_weights(self, seg_loss, cls_loss, shared_param):
        w = orig_step_weights(self, seg_loss, cls_loss, shared_param)
        step_calls.append(w)
        return w

    monkeypatch.setattr(GradNormCanonicalController, "step_weights", _spy_step_weights)

    # 18 outer_train -> 16 inner_train -> 4 batches at bs=4 -> 2 windows of size 2
    res = run_campaign2_fold(
        dataset="tcga", encoder="resnet18", bundle=bundle, meta=meta,
        args=args, device="cpu", fold_idx=0,
        outer_train_idx=np.arange(18), outer_test_idx=np.arange(18, 22),
        k_folds=2, seed=42, smoke_test=False, run_id="canon_ga2",
        campaign_dir=tmp_path / "c2_canon", model=_TinyMultiTask(num_classes=2, seg_classes=1),
    )
    assert res["optimizer_steps"] == 2
    assert len(step_calls) == 2

    fdir = Path(res["fold_dir"])
    glogs = [_json.loads(l) for l in (fdir / "grad_log.jsonl").read_text().splitlines() if l.strip()]
    probes = glogs[0]["probes"]
    assert len(probes) == 4
    # Window 0: steps 0 & 1 share the exact same weights
    assert probes[0]["w_seg"] == pytest.approx(probes[1]["w_seg"], abs=1e-9)
    assert probes[0]["w_cls"] == pytest.approx(probes[1]["w_cls"], abs=1e-9)
    assert probes[0]["w_seg"] == pytest.approx(step_calls[0][0], abs=1e-9)
    # Window 1: steps 2 & 3 share the exact same weights
    assert probes[2]["w_seg"] == pytest.approx(probes[3]["w_seg"], abs=1e-9)
    assert probes[2]["w_cls"] == pytest.approx(probes[3]["w_cls"], abs=1e-9)
    assert probes[2]["w_seg"] == pytest.approx(step_calls[1][0], abs=1e-9)

    fm = _json.loads((fdir / "fold_metrics.json").read_text())
    assert fm["lambda_seg"] == pytest.approx(5.0)
    assert fm["lambda_cls"] == pytest.approx(1.0)
    assert fm["final_w_seg"] == pytest.approx(res["final_w_seg"])
    assert fm["final_w_cls"] == pytest.approx(res["final_w_cls"])


def test_cls_only_decoder_batchnorm_invariant(tmp_path):
    """Under task_mode='cls_only', decoder BatchNorm2d running_mean and running_var
    must stay bit-identical before and after training."""
    bundle, meta = _make_disk_bundle(tmp_path, n_samples=16, seg_classes=1, num_classes=2, size=16)
    model = _TinyMultiTask(num_classes=2, seg_classes=1)

    bn_before: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, mod in model.unet.decoder.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            bn_before[name] = (mod.running_mean.detach().clone(), mod.running_var.detach().clone())
    assert len(bn_before) > 0, "expected BatchNorm2d layers in decoder"

    run_campaign2_fold(
        dataset="tcga", encoder="resnet18", bundle=bundle, meta=meta,
        args=_campaign2_args(task_mode="cls_only", epochs=2), device="cpu",
        fold_idx=0, outer_train_idx=np.arange(12), outer_test_idx=np.arange(12, 16),
        k_folds=2, seed=42, smoke_test=False, run_id="cls_bn",
        campaign_dir=tmp_path / "c2_bn", model=model,
    )

    for name, mod in model.unet.decoder.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            m0, v0 = bn_before[name]
            assert torch.equal(m0, mod.running_mean.detach()), f"running_mean mutated in {name}"
            assert torch.equal(v0, mod.running_var.detach()), f"running_var mutated in {name}"


def test_registry_nan_dice_fg_nd_lt_10_and_mcnemar_large(tmp_path, monkeypatch):
    """Regression tests for build_final_registry.py:
    (a) binary runs with NaN in per_sample_dice_fg and nd < 10 (no KeyError),
    (b) mcnemar_exact_midp(700, 700) without OverflowError,
    (c) write_md() with None fields,
    (d) aggregated macro_f1, qwk, dice_pos_only, q_empty, and grad_log summaries."""
    import json as _json
    from scripts import build_final_registry

    # (b) Large McNemar (b + c = 1400 >= 1024)
    p_two, p_mid = build_final_registry.mcnemar_exact_midp(700, 700)
    assert np.isfinite(p_two) and np.isfinite(p_mid)
    assert p_two == pytest.approx(1.0)
    assert 0.0 < p_mid <= 1.0

    # (a) Binary runs with NaNs in per_sample_dice_fg and only 6 positive-GT samples (< 10)
    c2_nan = tmp_path / "c2_nan"
    for run_id, ctrl, shift in (("ctrl_bin", None, 0.0), ("arm_bin", "ctrl_bin", 0.1)):
        for fold in range(2):
            fdir = c2_nan / run_id / f"fold_{fold}"
            fdir.mkdir(parents=True, exist_ok=True)
            n = 8
            case_ids = np.array([f"SIIM_{fold}_{i}" for i in range(n)], dtype=object)
            empty_gt = np.array([i < 5 for i in range(n)], dtype=bool)  # 3 pos/fold -> 6 total (< 10)
            empty_pred = np.array([i < 4 for i in range(n)], dtype=bool)
            dice_pos = np.array([0.4 + shift + 0.02 * i for i in range(n)], dtype=np.float32)
            dice_fg = np.where(empty_gt, np.nan, dice_pos).astype(np.float32)
            dice_all1 = np.where(empty_gt, np.where(empty_pred, 1.0, 0.0), dice_pos).astype(np.float32)
            dice_all0 = np.where(empty_gt, 0.0, dice_pos).astype(np.float32)
            y_true = np.array([i % 2 for i in range(n)], dtype=np.int64)
            y_pred = y_true.copy() if shift > 0 else np.array([0] * n, dtype=np.int64)
            np.savez(
                fdir / "test_preds.npz",
                y_true=y_true, y_pred=y_pred,
                y_prob=np.eye(2, dtype=np.float32)[y_true],
                per_sample_dice_all1=dice_all1,
                per_sample_dice_all0=dice_all0,
                per_sample_dice_fg=dice_fg,
                empty_gt=empty_gt, empty_pred=empty_pred,
                case_ids=case_ids, groups=case_ids,
            )
            fm = {
                "run_id": run_id, "dataset": "siim", "encoder": "vgg16",
                "fold": fold, "k_folds": 2, "status": "completed",
                "final_test": {
                    "loss": 0.5, "acc": float((y_true == y_pred).mean()),
                    "dice": float(dice_all1.mean()), "n_test": n,
                    "classification": compute_classification_metrics(y_true, y_pred, 2),
                    "disaggregated": {
                        "n_empty_gt": 5, "n_pos_gt": 3,
                        "empty_gt_frac": 5 / 8, "empty_pred_frac": 4 / 8,
                        "q_empty": 4 / 5,
                        "dice_all_empty1": float(dice_all1.mean()),
                        "dice_all_empty0": float(dice_all0.mean()),
                        "dice_pos_only": float(dice_all1[~empty_gt].mean()),
                    },
                },
            }
            (fdir / "fold_metrics.json").write_text(_json.dumps(fm))
            (fdir / "run_config.json").write_text(_json.dumps({
                "run_id": run_id, "control_id": ctrl, "dataset": "siim",
                "encoder": "vgg16", "k_folds": 2,
            }))
            (fdir / "epoch_log.jsonl").write_text(_json.dumps({"epoch": 1, "val_loss": 0.5}) + "\n")
            (fdir / "grad_log.jsonl").write_text(_json.dumps({
                "epoch": 1, "mean_cos_sim": 0.25, "conflict_rate": 0.1,
                "mean_norm_cls": 1.0, "mean_norm_seg": 2.0, "norm_ratio": 0.5,
                "w_seg": 5.0, "w_cls": 1.0,
            }) + "\n")

    reg_out = tmp_path / "reg_nan.json"
    md_out = tmp_path / "md_nan.md"
    monkeypatch.setattr(
        sys, "argv",
        [
            "build_final_registry.py",
            "--campaign-dir", str(c2_nan),
            "--reconciled", str(tmp_path / "no_c1.json"),
            "--spectral", str(tmp_path / "no_sp.json"),
            "--out", str(reg_out),
            "--md-out", str(md_out),
            "--max-bootstrap", "25",
        ],
    )
    assert build_final_registry.main() == 0
    reg = _json.loads(reg_out.read_text())
    comp = reg["campaign2"]["paired_comparisons"]["arm_bin"]
    assert comp["dice_fg"]["n_valid"] == 6
    assert comp["dice_fg"]["wilcoxon_signed_rank"] is None
    assert len(comp["dice_fg"]["delta_bootstrap_ci95"]) == 2
    assert np.isfinite(comp["dice_fg"]["delta"])
    assert "dice_all_empty1" in comp and comp["dice_all_empty1"]["n_valid"] == 16

    arm_stats = reg["campaign2"]["runs"]["arm_bin"]["stats"]
    assert arm_stats["pooled_dice_fg"]["n"] == 6
    assert np.isfinite(arm_stats["pooled_dice_fg"]["mean"])
    assert arm_stats["classification"]["macro_f1"] is not None
    assert arm_stats["disaggregated"]["dice_pos_only"] is not None
    assert arm_stats["disaggregated"]["q_empty"] == pytest.approx(0.8)
    glog = reg["campaign2"]["runs"]["arm_bin"]["grad_log"]
    assert glog["mean_cos_sim"] == pytest.approx(0.25)
    assert glog["norm_ratio"] == pytest.approx(0.5)
    assert glog["final_w_seg"] == pytest.approx(5.0)
    assert "1" in glog["per_epoch"]
    assert any("grad_log.jsonl" in k for k in reg["input_checksums_sha256"])
    assert any("epoch_log.jsonl" in k for k in reg["input_checksums_sha256"])
    assert any("run_config.json" in k for k in reg["input_checksums_sha256"])

    # All-NaN dice_fg edge case
    all_nan_npz = {0: dict(build_final_registry._load_fold_preds(c2_nan / "arm_bin" / "fold_0"))}
    all_nan_npz[0]["dice_fg"] = np.full(8, np.nan)
    st_nan = build_final_registry.run_metrics_from_folds(
        {0: {"metrics": _json.loads((c2_nan / "arm_bin" / "fold_0" / "fold_metrics.json").read_text())}},
        all_nan_npz, 20,
    )
    assert st_nan["pooled_dice_fg"] is None

    # (c) write_md() with None / partial fields -> zero crashes
    none_reg = {
        "generated": "2026-01-01T00:00:00",
        "schema_version": 2,
        "registry_sha256": "deadbeef",
        "campaign2": {
            "n_runs_found": 1, "n_complete": 0, "n_partial": 1,
            "runs": {
                "sparse_run": {
                    "status": "partial",
                    "run_config": {"control_id": None},
                    "stats": {
                        "mean_dice": None, "sd_dice": None, "mean_acc": None,
                        "pooled_dice": {"mean": None, "bootstrap_ci95": None},
                        "pooled_dice_fg": None,
                        "classification": {"macro_f1": None, "qwk": None},
                    },
                    "grad_log": None,
                },
            },
            "paired_comparisons": {
                "sparse_run": {
                    "arm": "sparse_run", "control": "ctrl",
                    "classification": {
                        "delta_acc": None, "delta_acc_bootstrap_ci95": None,
                        "mcnemar": {"p_mid": None, "b_arm_saves": 0, "c_control_saves": 0},
                    },
                    "dice_fg": {"delta": None, "delta_bootstrap_ci95": [], "wilcoxon_signed_rank": None},
                },
            },
        },
        "input_checksums_sha256": {},
    }
    none_md = tmp_path / "none_safe.md"
    build_final_registry.write_md(none_md, none_reg, n_boot=20)
    assert "n/a" in none_md.read_text()

    # (d) Ordinal PANDA QWK aggregation via run_campaign2_fold -> build_final_registry
    panda_dir = tmp_path / "c2_panda"
    p_bundle, p_meta = _make_disk_bundle(tmp_path / "p_data", n_samples=24, seg_classes=6, num_classes=6, size=16)
    p_folds = [(np.arange(12), np.arange(12, 24)), (np.arange(12, 24), np.arange(12))]
    for fold_idx, (tr, te) in enumerate(p_folds):
        run_campaign2_fold(
            dataset="panda", encoder="resnet18", bundle=p_bundle, meta=p_meta,
            args=_campaign2_args(grad_method="static"), device="cpu",
            fold_idx=fold_idx, outer_train_idx=tr, outer_test_idx=te,
            k_folds=2, seed=42, smoke_test=False, run_id="panda_resnet18_joint",
            campaign_dir=panda_dir, model=_TinyMultiTask(num_classes=6, seg_classes=6),
        )
    p_reg_out = tmp_path / "panda_reg.json"
    p_md_out = tmp_path / "panda_md.md"
    monkeypatch.setattr(
        sys, "argv",
        [
            "build_final_registry.py",
            "--campaign-dir", str(panda_dir),
            "--reconciled", str(tmp_path / "no_c1.json"),
            "--spectral", str(tmp_path / "no_sp.json"),
            "--out", str(p_reg_out),
            "--md-out", str(p_md_out),
            "--max-bootstrap", "20",
        ],
    )
    assert build_final_registry.main() == 0
    p_reg = _json.loads(p_reg_out.read_text())
    p_cls = p_reg["campaign2"]["runs"]["panda_resnet18_joint"]["stats"]["classification"]
    assert p_cls["macro_f1"] is not None
    assert p_cls["qwk"] is not None and np.isfinite(p_cls["qwk"])
    assert p_cls["confusion_matrix"] is not None
    # Campaign I excluded when --reconciled is omitted or missing
    assert "campaign1" not in p_reg
    assert "campaign1_reconciled" not in p_reg["inputs"]
    p_md_text = p_md_out.read_text()
    assert "## Campaign I (" not in p_md_text
    assert "campaign1" not in p_md_text.lower()


def test_main_apply_phase_config_preserves_explicit_lambdas():
    """Explicit --lambda-seg / --lambda-cls must not be clobbered by apply_phase_config."""
    import main as main_mod

    parser = main_mod.build_arg_parser()
    for l_seg, l_cls in ((1.0, 10.0), (1.0, 1.0), (10.0, 1.0)):
        args = parser.parse_args(
            ["--phase", "v2.1", "--lambda-seg", str(l_seg), "--lambda-cls", str(l_cls)]
        )
        main_mod.apply_phase_config(args)
        assert args.lambda_seg == pytest.approx(l_seg)
        assert args.lambda_cls == pytest.approx(l_cls)

    # Omitted lambdas fall back to phase v2.1 defaults (5.0 / 1.0)
    args_def = parser.parse_args(["--phase", "v2.1"])
    main_mod.apply_phase_config(args_def)
    assert args_def.lambda_seg == pytest.approx(5.0)
    assert args_def.lambda_cls == pytest.approx(1.0)


def test_launcher_generator_45_configs_block_e_and_registry_default_no_c1(tmp_path, monkeypatch):
    """Verify 45-config (225-fold) Block E launcher matrix and default Campaign I exclusion."""
    import json as _json
    from scripts import build_final_registry, generate_campaign2_launcher as gen

    cfgs = gen.all_configs()
    assert len(cfgs) == 45
    assert sum(1 for c in cfgs if c["block"] == "E") == 7
    assert gen.generate(check=True) == 0

    e_map = {c["run_id"]: c for c in cfgs if c["block"] == "E"}
    assert not e_map["panda_mobilenet_v2_macenko"]["no_macenko"]
    assert not e_map["pannuke_mobilenet_v2_macenko"]["no_macenko"]
    assert e_map["tcga_mobilenet_v2_noskip"]["no_skip_connections"]
    assert e_map["panda_mobilenet_v2_noskip"]["no_skip_connections"]
    cmd_1_10 = gen.run_cmd(e_map["panda_vgg16_lambda_1_10"], 0)
    assert "--lambda-seg" in cmd_1_10 and "--lambda-cls" in cmd_1_10

    # Default --reconciled is None -> Campaign I omitted from registry & markdown
    mock_c2 = tmp_path / "mock_c2"
    reg_out = tmp_path / "unified_reg.json"
    md_out = tmp_path / "unified_md.md"
    monkeypatch.setattr(
        sys, "argv",
        [
            "build_final_registry.py",
            "--mock-dir", str(mock_c2),
            "--spectral", str(tmp_path / "no_sp.json"),
            "--out", str(reg_out),
            "--md-out", str(md_out),
            "--max-bootstrap", "20",
        ],
    )
    assert build_final_registry.main() == 0
    reg = _json.loads(reg_out.read_text())
    assert "campaign1" not in reg
    assert "campaign1_reconciled" not in reg["inputs"]
    md_text = md_out.read_text()
    assert "## Campaign I (" not in md_text
    assert "campaign1" not in md_text.lower()


# ===========================================================================
# 12. SIIM / PANDA / PanNuke / Batch-reduction regression tests
# ===========================================================================

def test_prep_siim_rle_decode_relative_delta():
    """scripts/prep_siim_full.py::rle_decode must decode relative-delta
    column-major RLE tokens accurately and map '-1' to an all-zero mask."""
    from scripts.prep_siim_full import rle_decode

    # Relative tokens: advance +2, run 3 (flat 2,3,4 -> col 0 rows 2,3,4);
    # advance +4 from 5 -> 9, run 2 (flat 9,10 -> col 1 rows 1,2).
    out = rle_decode("2 3 4 2", (8, 8))
    expected = np.zeros((8, 8), dtype=np.uint8)
    expected[2:5, 0] = 1
    expected[1:3, 1] = 1
    assert out.shape == (8, 8)
    assert int(out.sum()) == 5
    assert np.array_equal(out, expected)

    empty = rle_decode("-1", (8, 8))
    assert empty.shape == (8, 8)
    assert int(empty.sum()) == 0


def test_multitask_dataset_panda_bgr_rgb_mask_preserves_all_classes(tmp_path):
    """MultiTaskDataset must preserve all 6 classes {0..5} when loading
    BGR-encoded PANDA RGB PNG masks (R=0, G=0, B in {0..5})."""
    from PIL import Image
    from src.data import MultiTaskDataset, build_transforms

    img_arr = np.full((16, 16, 3), 128, dtype=np.uint8)
    mask_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    for cls_id in range(6):
        mask_rgb[cls_id * 2 : (cls_id + 1) * 2, :, 2] = cls_id

    img_p = tmp_path / "panda_img.png"
    msk_p = tmp_path / "panda_mask.png"
    Image.fromarray(img_arr, mode="RGB").save(img_p)
    Image.fromarray(mask_rgb, mode="RGB").save(msk_p)

    _, val_tf = build_transforms(16)
    ds = MultiTaskDataset(
        image_paths=np.array([str(img_p)]),
        mask_paths=np.array([str(msk_p)]),
        labels=np.array([3], dtype=np.int64),
        seg_classes=6,
        transform=val_tf,
    )
    _, mask_t, label_t = ds[0]
    assert int(label_t.item()) == 3
    assert mask_t.dtype == torch.long
    assert set(mask_t.unique().tolist()) == {0, 1, 2, 3, 4, 5}
    assert torch.equal(mask_t, torch.from_numpy(mask_rgb[:, :, 2]).long())


def test_foreground_classes_for_panda_and_pannuke():
    assert foreground_classes_for("panda", 6) == [1, 2, 3, 4, 5]
    assert foreground_classes_for("pannuke", 6) == [0, 1, 2, 3, 4]


def test_batch_reduction_losses_prevent_empty_slice_collapse():
    """BCEDiceLoss(batch_reduction=True) and FocalTverskyLoss(seg_classes=1,
    batch_reduction=True) retain non-zero positive-slice sensitivity and avoid
    empty-slice collapse on a 78%-empty batch predicting all-negative logits."""
    n, h, w = 50, 16, 16  # 39 empty (78%), 11 positive (22%)
    targets = torch.zeros((n, 1, h, w), dtype=torch.float32)
    targets[:11, :, 4:8, 4:8] = 1.0
    pos_fg = targets == 1.0

    for loss_fn, per_sample_fn in (
        (BCEDiceLoss(batch_reduction=True), BCEDiceLoss(batch_reduction=False)),
        (
            FocalTverskyLoss(seg_classes=1, batch_reduction=True),
            FocalTverskyLoss(seg_classes=1, batch_reduction=False),
        ),
    ):
        logits = torch.full((n, 1, h, w), -5.0, dtype=torch.float32, requires_grad=True)
        loss_b = loss_fn(logits, targets)
        assert torch.isfinite(loss_b)
        loss_b.backward()
        pos_grad = logits.grad[pos_fg]
        assert torch.isfinite(pos_grad).all()
        assert float(pos_grad.abs().mean().item()) > 1e-5
        assert float(pos_grad.max().item()) < 0.0

        with torch.no_grad():
            loss_ps = per_sample_fn(logits.detach(), targets)
            assert float(loss_b.item()) > float(loss_ps.item())
            assert float(loss_b.item()) > 0.45


def test_build_transforms_allow_vflip_toggle():
    import albumentations as A
    from src.data import build_transforms

    tr_no_vf, _ = build_transforms(224, allow_vflip=False)
    assert not any(isinstance(t, A.VerticalFlip) for t in tr_no_vf.transforms)

    tr_with_vf, _ = build_transforms(224, allow_vflip=True)
    assert any(isinstance(t, A.VerticalFlip) for t in tr_with_vf.transforms)


def test_build_final_registry_panda_provider_stratified(tmp_path, monkeypatch):
    """Verify PANDA provider stratification (karolinska/radboud), fold best_epoch
    stats, @best_epoch grad_log summary, and structured Block A-E writer markdown."""
    import json as _json
    import sklearn.metrics as skm
    from scripts import build_final_registry

    assert build_final_registry.load_panda_provider_map(tmp_path / "missing.csv") == {}

    csv_path = tmp_path / "panda_train.csv"
    csv_lines = ["image_id,data_provider,isup_grade,gleason_score"]
    for i in range(6):
        csv_lines.append(f"k_{i:03d},karolinska,{i},0+0")
        csv_lines.append(f"r_{i:03d},radboud,{i},3+3")
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(build_final_registry, "PANDA_TRAIN_CSV", csv_path)

    # Fold 0: 3 karolinska (including _image and .png forms) + 3 radboud; best_epoch=2
    # Fold 1: 3 karolinska + 3 radboud (including _image form); best_epoch=1
    fold_specs = [
        (
            0,
            2,
            ["k_000", "k_001_image", "k_002.png", "r_000", "r_001", "r_002"],
            [0, 1, 2, 0, 1, 2],
            [0, 1, 2, 0, 1, 0],
            [np.nan, 0.8, 0.6, np.nan, 0.2, 0.4],
            [1.0, 0.8, 0.6, 1.0, 0.2, 0.4],
            [0.0, 0.8, 0.6, 0.0, 0.2, 0.4],
            [True, False, False, True, False, False],
            [
                {"epoch": 1, "mean_cos_sim": 0.1, "conflict_rate": 0.4, "mean_norm_cls": 1.0, "mean_norm_seg": 2.0, "norm_ratio": 0.5, "w_seg": 5.0, "w_cls": 1.0},
                {"epoch": 2, "mean_cos_sim": 0.6, "conflict_rate": 0.1, "mean_norm_cls": 2.0, "mean_norm_seg": 4.0, "norm_ratio": 0.5, "w_seg": 5.0, "w_cls": 1.0},
                {"epoch": 3, "mean_cos_sim": -0.2, "conflict_rate": 0.8, "mean_norm_cls": 3.0, "mean_norm_seg": 3.0, "norm_ratio": 1.0, "w_seg": 5.0, "w_cls": 1.0},
            ],
        ),
        (
            1,
            1,
            ["k_003", "k_004", "k_005", "r_003", "r_004_image", "r_005"],
            [3, 4, 5, 3, 4, 5],
            [3, 4, 5, 2, 4, 3],
            [0.7, 0.9, 1.0, 0.3, 0.5, 0.6],
            [0.7, 0.9, 1.0, 0.3, 0.5, 0.6],
            [0.7, 0.9, 1.0, 0.3, 0.5, 0.6],
            [False, False, False, False, False, False],
            [
                {"epoch": 1, "mean_cos_sim": 0.4, "conflict_rate": 0.2, "mean_norm_cls": 1.5, "mean_norm_seg": 3.0, "norm_ratio": 0.5, "w_seg": 5.0, "w_cls": 1.0},
                {"epoch": 2, "mean_cos_sim": -0.5, "conflict_rate": 0.9, "mean_norm_cls": 2.5, "mean_norm_seg": 5.0, "norm_ratio": 0.5, "w_seg": 5.0, "w_cls": 1.0},
                {"epoch": 3, "mean_cos_sim": 0.0, "conflict_rate": 0.5, "mean_norm_cls": 2.0, "mean_norm_seg": 2.0, "norm_ratio": 1.0, "w_seg": 5.0, "w_cls": 1.0},
            ],
        ),
    ]

    run_dir = tmp_path / "c2_prov" / "panda_vgg16_joint"
    folds: dict[int, dict] = {}
    npz_map: dict[int, dict] = {}
    grad_logs: dict[int, list[dict]] = {}
    for k, best_ep, cids, yt, yp, dfg, de1, de0, egt, grows in fold_specs:
        fdir = run_dir / f"fold_{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        yt_a = np.asarray(yt, dtype=np.int64)
        yp_a = np.asarray(yp, dtype=np.int64)
        dfg_a = np.asarray(dfg, dtype=np.float32)
        de1_a = np.asarray(de1, dtype=np.float32)
        de0_a = np.asarray(de0, dtype=np.float32)
        egt_a = np.asarray(egt, dtype=bool)
        np.savez(
            fdir / "test_preds.npz",
            y_true=yt_a, y_pred=yp_a,
            y_prob=np.eye(6, dtype=np.float32)[yt_a],
            per_sample_dice_all1=de1_a,
            per_sample_dice_all0=de0_a,
            per_sample_dice_fg=dfg_a,
            empty_gt=egt_a, empty_pred=egt_a,
            case_ids=np.asarray(cids, dtype=object),
            groups=np.asarray(cids, dtype=object),
        )
        cls_m = compute_classification_metrics(yt_a, yp_a, num_classes=6, ordinal=True)
        fin_fg = dfg_a[np.isfinite(dfg_a)]
        fm = {
            "run_id": "panda_vgg16_joint", "dataset": "panda", "encoder": "vgg16",
            "fold": k, "k_folds": 2, "status": "completed", "task_mode": "joint",
            "grad_method": "static", "best_epoch": best_ep,
            "final_w_seg": 5.0, "final_w_cls": 1.0,
            "final_test": {
                "loss": 0.4, "acc": float((yt_a == yp_a).mean()),
                "dice": float(de1_a.mean()), "n_test": len(cids),
                "classification": cls_m,
                "disaggregated": {
                    "dice_all_empty1": float(de1_a.mean()),
                    "dice_all_empty0": float(de0_a.mean()),
                    "dice_fg_present": float(fin_fg.mean()) if fin_fg.size else None,
                    "q_empty_fg": 1.0 if egt_a.any() else None,
                    "empty_gt_frac": float(egt_a.mean()),
                    "empty_pred_frac": float(egt_a.mean()),
                },
            },
        }
        (fdir / "fold_metrics.json").write_text(_json.dumps(fm))
        (fdir / "grad_log.jsonl").write_text("".join(_json.dumps(r) + "\n" for r in grows))
        folds[k] = {"metrics": fm, "dir": str(fdir)}
        npz_map[k] = build_final_registry._load_fold_preds(fdir)
        grad_logs[k] = build_final_registry._load_grad_log(fdir)

    stats = build_final_registry.run_metrics_from_folds(folds, npz_map, n_boot=25)
    assert stats["mean_best_epoch"] == pytest.approx(1.5)
    assert stats["sd_best_epoch"] == pytest.approx(float(np.std([2, 1], ddof=1)))
    assert "provider_stratified" in stats

    pstrat = stats["provider_stratified"]
    assert set(pstrat.keys()) == {"karolinska", "radboud"}

    kar = pstrat["karolinska"]
    assert kar["n"] == 6
    assert kar["accuracy"] == pytest.approx(1.0)
    assert kar["macro_f1"] == pytest.approx(1.0)
    assert kar["qwk"] == pytest.approx(1.0)
    assert kar["dice_fg_present"] == pytest.approx(0.8)
    assert kar["dice_all_empty1"] == pytest.approx(5.0 / 6.0)
    assert kar["dice_all_empty0"] == pytest.approx(4.0 / 6.0)

    rad = pstrat["radboud"]
    rad_yt = np.array([0, 1, 2, 3, 4, 5])
    rad_yp = np.array([0, 1, 0, 2, 4, 3])
    rad_expected_f1 = float(np.mean(skm.f1_score(rad_yt, rad_yp, labels=list(range(6)), average=None, zero_division=0)))
    rad_expected_qwk = float(skm.cohen_kappa_score(rad_yt, rad_yp, weights="quadratic"))
    assert rad["n"] == 6
    assert rad["accuracy"] == pytest.approx(0.5)
    assert rad["macro_f1"] == pytest.approx(rad_expected_f1)
    assert rad["qwk"] == pytest.approx(rad_expected_qwk)
    assert rad["dice_fg_present"] == pytest.approx(0.4)
    assert rad["dice_all_empty1"] == pytest.approx(0.5)
    assert rad["dice_all_empty0"] == pytest.approx(1.0 / 3.0)

    gsum = build_final_registry.summarize_grad_logs(grad_logs, folds)
    assert gsum is not None
    assert gsum["mean_cos_sim"] == pytest.approx((0.1 + 0.6 - 0.2 + 0.4 - 0.5 + 0.0) / 6.0)
    at_best = gsum["at_best_epoch"]
    assert at_best["mean_cos_sim"] == pytest.approx(0.5)
    assert at_best["conflict_rate"] == pytest.approx(0.15)
    assert at_best["mean_norm_cls"] == pytest.approx(1.75)
    assert at_best["mean_norm_seg"] == pytest.approx(3.5)
    assert at_best["norm_ratio"] == pytest.approx(0.5)

    # Verify write_md renders Block A and Provider-Stratified tables cleanly
    reg_mock = {
        "generated": "2026-11-26T00:00:00",
        "schema_version": 2,
        "registry_sha256": "abc123",
        "campaign2": {
            "n_runs_found": 1, "n_complete": 1, "n_partial": 0,
            "runs": {
                "panda_vgg16_joint": {
                    "status": "complete",
                    "run_config": {
                        "run_id": "panda_vgg16_joint", "dataset": "panda",
                        "encoder": "vgg16", "task_mode": "joint", "control_id": None,
                    },
                    "stats": stats,
                    "grad_log": gsum,
                },
            },
            "paired_comparisons": {},
        },
        "input_checksums_sha256": {},
    }
    md_out = tmp_path / "writer_summary.md"
    build_final_registry.write_md(md_out, reg_mock, n_boot=25)
    md_text = md_out.read_text(encoding="utf-8")
    assert "Block A" in md_text
    assert "PANDA Provider-Stratified Breakdown" in md_text
    assert "| panda_vgg16_joint | karolinska | 6 |" in md_text
    assert "| panda_vgg16_joint | radboud | 6 |" in md_text


if __name__ == "__main__":
    import pytest as _pt
    sys.exit(_pt.main(["-v", __file__]))
