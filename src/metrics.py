"""
Evaluation metrics for 3D aneurysm segmentation.

Two distinct notions of "correct" matter for this task, and conflating them is
a common mistake (and a common interview question):

- Voxel-level metrics: precision/recall/F1/Dice computed over every individual
  voxel in the volume. Rewards precise boundary delineation, but a model can
  score reasonably here while still completely missing a whole small aneurysm
  if it gets the boundary of a *different* structure slightly right/wrong.

- Lesion-level metrics: is each individual aneurysm (as a whole connected
  region) detected at all, regardless of how precisely its boundary is
  segmented? A predicted blob that overlaps a true aneurysm at all counts as
  a detection; a predicted blob far away that overlaps nothing is a false
  positive. This is closer to the clinical question ("did we catch this
  aneurysm"), whereas voxel-level Dice is closer to a segmentation-quality
  question ("how precisely did we outline it").

We report both, and use connected-component analysis to (a) support lesion-level
matching and (b) post-process predictions by removing tiny spurious
false-positive blobs.

This module operates purely on numpy arrays / torch tensors -- it has no
knowledge of file paths or dataset structure, so it never needs to change once
the real dataset is wired in.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from scipy import ndimage


# ---------------------------------------------------------------------------
# Voxel-level metrics
# ---------------------------------------------------------------------------


def voxel_confusion_counts(
    pred_mask: np.ndarray, true_mask: np.ndarray
) -> Tuple[int, int, int, int]:
    """Returns (TP, FP, FN, TN) voxel counts for binary masks of the same shape."""
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)

    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    tn = int(np.sum(~pred & ~true))
    return tp, fp, fn, tn


def voxel_precision_recall_f1(
    pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-8
) -> dict:
    tp, fp, fn, _ = voxel_confusion_counts(pred_mask, true_mask)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return {"voxel_precision": precision, "voxel_recall": recall, "voxel_f1": f1}


def voxel_dice(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-8) -> float:
    """
    Dice coefficient at the voxel level. Mathematically equivalent to F1 for
    binary masks (2*TP / (2*TP + FP + FN) == 2*precision*recall/(precision+recall)),
    kept as a separate function since "Dice" is the standard term used in the
    medical imaging literature specifically.
    """
    tp, fp, fn, _ = voxel_confusion_counts(pred_mask, true_mask)
    return (2 * tp + eps) / (2 * tp + fp + fn + eps)


def voxel_iou(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-8) -> float:
    """Intersection over Union, aka Jaccard index. Related to Dice by IoU = Dice / (2 - Dice)."""
    tp, fp, fn, _ = voxel_confusion_counts(pred_mask, true_mask)
    return (tp + eps) / (tp + fp + fn + eps)


# ---------------------------------------------------------------------------
# Connected component utilities (used for both post-processing and lesion-level matching)
# ---------------------------------------------------------------------------


def get_connected_components(mask: np.ndarray, min_voxel_size: int = 1):
    """
    Labels connected regions in a binary mask. Returns (labeled_array, num_components,
    list of component sizes in voxels), filtering out components smaller than
    min_voxel_size.

    Uses 26-connectivity (full 3x3x3 neighborhood) since aneurysm shapes are
    irregular blobs, not axis-aligned -- 6-connectivity (face-only) can
    incorrectly split one connected lesion into multiple components.
    """
    structure = np.ones((3, 3, 3), dtype=int)  # 26-connectivity
    labeled, num_components = ndimage.label(mask, structure=structure)

    sizes = ndimage.sum(mask, labeled, range(1, num_components + 1))
    keep_labels = [i + 1 for i, s in enumerate(sizes) if s >= min_voxel_size]

    filtered = np.isin(labeled, keep_labels).astype(mask.dtype)
    # Relabel after filtering so labels are contiguous again
    filtered_labeled, filtered_num = ndimage.label(filtered, structure=structure)
    filtered_sizes = ndimage.sum(filtered, filtered_labeled, range(1, filtered_num + 1))

    return filtered_labeled, filtered_num, filtered_sizes.tolist()


def remove_small_components(mask: np.ndarray, min_voxel_size: int = 5) -> np.ndarray:
    """
    Post-processing step: drops small spurious predicted blobs below
    min_voxel_size voxels, which are typically noise rather than true
    aneurysms (real aneurysms, even small ones, span more than a few voxels
    at typical TOF-MRA resolution).
    """
    labeled, num_components, _ = get_connected_components(mask, min_voxel_size=min_voxel_size)
    return (labeled > 0).astype(mask.dtype)


# ---------------------------------------------------------------------------
# Lesion-level metrics
# ---------------------------------------------------------------------------


@dataclass
class LesionLevelResult:
    num_true_lesions: int
    num_pred_lesions: int
    num_detected: int  # true lesions that overlap at least one predicted component
    num_false_positive_lesions: int  # predicted components with no overlap to any true lesion
    sensitivity: float  # aka recall at lesion level: detected / total true lesions
    precision: float  # detected / total predicted lesions (approximation, see note below)


def lesion_level_evaluation(
    pred_mask: np.ndarray, true_mask: np.ndarray, min_voxel_size: int = 1
) -> LesionLevelResult:
    """
    Evaluates detection at the level of individual lesions (connected components),
    rather than individual voxels.

    A true lesion counts as "detected" if it has ANY voxel overlap with any
    predicted component. A predicted component counts as a "false positive
    lesion" if it has NO overlap with any true lesion.

    Note: this is a standard, simple overlap-based matching scheme (used e.g. in
    the ADAM challenge methodology). It does not handle the edge case of one
    predicted blob spanning multiple true lesions or vice-versa with more
    sophisticated matching (e.g. Hungarian algorithm on IoU) -- flagged here as
    a known simplification, worth mentioning if asked about matching edge cases.
    """
    true_labeled, num_true, _ = get_connected_components(true_mask, min_voxel_size=min_voxel_size)
    pred_labeled, num_pred, _ = get_connected_components(pred_mask, min_voxel_size=min_voxel_size)

    detected_true_labels = set()
    matched_pred_labels = set()

    for true_label in range(1, num_true + 1):
        true_component = true_labeled == true_label
        overlapping_pred_labels = np.unique(pred_labeled[true_component])
        overlapping_pred_labels = overlapping_pred_labels[overlapping_pred_labels != 0]
        if len(overlapping_pred_labels) > 0:
            detected_true_labels.add(true_label)
            matched_pred_labels.update(overlapping_pred_labels.tolist())

    num_detected = len(detected_true_labels)
    num_false_positive_lesions = num_pred - len(matched_pred_labels)

    sensitivity = num_detected / num_true if num_true > 0 else float("nan")
    precision = len(matched_pred_labels) / num_pred if num_pred > 0 else float("nan")

    return LesionLevelResult(
        num_true_lesions=num_true,
        num_pred_lesions=num_pred,
        num_detected=num_detected,
        num_false_positive_lesions=num_false_positive_lesions,
        sensitivity=sensitivity,
        precision=precision,
    )


# ---------------------------------------------------------------------------
# Convenience wrapper combining everything for one prediction/ground-truth pair
# ---------------------------------------------------------------------------


def evaluate_prediction(
    pred_logits_or_mask, true_mask: np.ndarray, threshold: float = 0.5,
    remove_small: bool = True, min_component_size: int = 5,
) -> dict:
    """
    Full evaluation pipeline for one volume: thresholds predictions (if given
    as probabilities/logits), optionally removes small spurious components,
    then computes both voxel-level and lesion-level metrics.

    Accepts either a torch.Tensor (logits or probabilities) or a numpy array
    (already-binary mask) for pred_logits_or_mask, to be usable both right
    after model inference and when re-loading saved prediction files.
    """
    if isinstance(pred_logits_or_mask, torch.Tensor):
        probs = torch.sigmoid(pred_logits_or_mask) if pred_logits_or_mask.dtype.is_floating_point else pred_logits_or_mask
        pred_mask = (probs > threshold).cpu().numpy().astype(np.uint8)
    else:
        pred_mask = pred_logits_or_mask.astype(np.uint8)

    pred_mask = np.squeeze(pred_mask)
    true_mask = np.squeeze(true_mask).astype(np.uint8)

    if remove_small:
        pred_mask = remove_small_components(pred_mask, min_voxel_size=min_component_size)

    voxel_metrics = voxel_precision_recall_f1(pred_mask, true_mask)
    voxel_metrics["voxel_dice"] = voxel_dice(pred_mask, true_mask)
    voxel_metrics["voxel_iou"] = voxel_iou(pred_mask, true_mask)

    lesion_result = lesion_level_evaluation(pred_mask, true_mask)

    return {
        **voxel_metrics,
        "lesion_sensitivity": lesion_result.sensitivity,
        "lesion_precision": lesion_result.precision,
        "num_true_lesions": lesion_result.num_true_lesions,
        "num_pred_lesions": lesion_result.num_pred_lesions,
        "num_detected_lesions": lesion_result.num_detected,
        "num_false_positive_lesions": lesion_result.num_false_positive_lesions,
    }


if __name__ == "__main__":
    # Sanity checks on synthetic 3D volumes with known, hand-constructed overlap.
    print("Running metrics sanity checks on synthetic volumes...\n")

    shape = (32, 32, 32)

    # --- Test 1: perfect prediction ---
    true_mask = np.zeros(shape, dtype=np.uint8)
    true_mask[10:14, 10:14, 10:14] = 1  # one small "lesion"
    pred_mask = true_mask.copy()

    metrics = evaluate_prediction(pred_mask, true_mask, remove_small=False)
    print("Test 1: perfect prediction (single lesion, exact match)")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    assert abs(metrics["voxel_dice"] - 1.0) < 1e-6, "Expected perfect Dice=1.0"
    assert metrics["lesion_sensitivity"] == 1.0, "Expected 100% lesion sensitivity"
    assert metrics["num_false_positive_lesions"] == 0, "Expected zero false positive lesions"
    print("  PASSED\n")

    # --- Test 2: model completely misses the lesion, predicts a blob elsewhere ---
    pred_mask_miss = np.zeros(shape, dtype=np.uint8)
    pred_mask_miss[20:24, 20:24, 20:24] = 1  # false positive, no overlap with true lesion

    metrics2 = evaluate_prediction(pred_mask_miss, true_mask, remove_small=False)
    print("Test 2: complete miss (false positive elsewhere, true lesion undetected)")
    for k, v in metrics2.items():
        print(f"  {k}: {v}")
    assert metrics2["lesion_sensitivity"] == 0.0, "Expected 0% lesion sensitivity (missed the lesion)"
    assert metrics2["num_false_positive_lesions"] == 1, "Expected exactly 1 false positive lesion"
    print("  PASSED\n")

    # --- Test 3: partial voxel overlap still counts as lesion-level detection ---
    pred_mask_partial = np.zeros(shape, dtype=np.uint8)
    pred_mask_partial[12:16, 12:16, 12:16] = 1  # overlaps true_mask[10:14,...] only partially

    metrics3 = evaluate_prediction(pred_mask_partial, true_mask, remove_small=False)
    print("Test 3: partial overlap (imprecise boundary, but same lesion)")
    for k, v in metrics3.items():
        print(f"  {k}: {v}")
    assert metrics3["lesion_sensitivity"] == 1.0, "Partial overlap should still count as detected at lesion level"
    assert metrics3["voxel_dice"] < 1.0, "Voxel Dice should be imperfect here, unlike lesion sensitivity"
    print("  PASSED (this is exactly the voxel-vs-lesion metric divergence to discuss in interviews)\n")

    # --- Test 4: small spurious component gets removed by post-processing ---
    pred_mask_noisy = true_mask.copy()
    pred_mask_noisy[0:2, 0:2, 0:2] = 1  # tiny 8-voxel noise blob elsewhere

    metrics_no_removal = evaluate_prediction(pred_mask_noisy, true_mask, remove_small=False)
    metrics_with_removal = evaluate_prediction(
        pred_mask_noisy, true_mask, remove_small=True, min_component_size=10
    )
    print("Test 4: small spurious component, before/after post-processing")
    print(f"  False positive lesions (no removal):   {metrics_no_removal['num_false_positive_lesions']}")
    print(f"  False positive lesions (with removal): {metrics_with_removal['num_false_positive_lesions']}")
    assert metrics_no_removal["num_false_positive_lesions"] == 1
    assert metrics_with_removal["num_false_positive_lesions"] == 0
    print("  PASSED\n")

    print("All metrics sanity checks passed.")
