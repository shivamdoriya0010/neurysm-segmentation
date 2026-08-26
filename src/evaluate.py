"""
Real evaluation script -- run this AFTER training finishes.

Loads the best saved checkpoint, runs proper sliding-window inference
(infer.py) on the held-out validation subjects' FULL volumes (not the fast
patch-based proxy used during training), and computes real voxel-level and
lesion-level metrics (metrics.py) -- these are the numbers that should
actually go in your README/resume, not the per-epoch val_dice printed during
training.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from dataset import build_subject_index, get_val_transforms, DATASET_ROOT
from model import UNet3D
from infer import InferenceConfig, SlidingWindowPredictor, load_model_from_checkpoint, run_inference_on_subject
from metrics import evaluate_prediction
from run_training import patient_level_split

import nibabel as nib
import numpy as np


CHECKPOINT_PATH = "/kaggle/working/checkpoints/baseline_focaldice_patch64_best.pth"


def main():
    print("Building subject index...")
    records = build_subject_index(DATASET_ROOT)

    # Reuse the EXACT SAME split as training (same seed) so we evaluate on
    # the true held-out val set, not accidentally on training subjects.
    _, val_records = patient_level_split(records, val_fraction=0.2, seed=42)
    print(f"Evaluating on {len(val_records)} held-out validation subjects.\n")

    model = UNet3D(in_channels=1, out_channels=1, base_filters=16, depth=4)
    model = load_model_from_checkpoint(CHECKPOINT_PATH, model)

    infer_config = InferenceConfig(
        patch_size=(64, 64, 64),
        sw_batch_size=4,
        overlap=0.5,
        threshold=0.5,
        remove_small=True,
        min_component_size=5,
        use_amp=True,
    )
    predictor = SlidingWindowPredictor(model, infer_config)
    val_transforms = get_val_transforms()

    all_results = []
    for record in val_records:
        print(f"Running inference on {record.subject_id}...")

        result = run_inference_on_subject(predictor, record.scan_path, val_transforms)

        # Load the true mask (merged, same logic as training) to compare against
        mask_img = nib.load(record.mask_paths[0])
        true_mask = np.zeros(mask_img.shape, dtype=np.uint8)
        for mask_path in record.mask_paths:
            m = nib.load(mask_path).get_fdata()
            true_mask = np.logical_or(true_mask, m > 0).astype(np.uint8)

        metrics = evaluate_prediction(
            result["binary_mask"], true_mask, remove_small=False,  # already removed in predict_volume
        )
        metrics["subject_id"] = record.subject_id
        metrics["inference_time_sec"] = result["inference_time_sec"]
        all_results.append(metrics)

        print(f"  voxel_f1={metrics['voxel_f1']:.4f}  "
              f"lesion_sensitivity={metrics['lesion_sensitivity']:.4f}  "
              f"time={metrics['inference_time_sec']:.1f}s\n")

    # Aggregate across all validation subjects
    print("=" * 60)
    print("FINAL EVALUATION RESULTS (mean across held-out val subjects)")
    print("=" * 60)
    for key in ["voxel_f1", "voxel_dice", "voxel_precision", "voxel_recall",
                "voxel_iou", "lesion_sensitivity", "lesion_precision"]:
        values = [r[key] for r in all_results if not np.isnan(r[key])]
        if values:
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"  {key}: {mean_val:.4f} +/- {std_val:.4f}")

    total_fp_lesions = sum(r["num_false_positive_lesions"] for r in all_results)
    total_true_lesions = sum(r["num_true_lesions"] for r in all_results)
    total_detected = sum(r["num_detected_lesions"] for r in all_results)
    print(f"\n  Total true lesions across val set: {total_true_lesions}")
    print(f"  Total detected: {total_detected}")
    print(f"  Total false positive lesions: {total_fp_lesions}")

    avg_time = np.mean([r["inference_time_sec"] for r in all_results])
    print(f"\n  Average inference time per volume: {avg_time:.2f}s")

    # Save results to a file for later reference / README writing
    import json
    output_path = "/kaggle/working/evaluation_results.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nFull per-subject results saved to: {output_path}")


if __name__ == "__main__":
    main()
