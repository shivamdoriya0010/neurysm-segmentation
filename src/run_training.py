"""
Training launch script -- run this inside the Kaggle notebook (GPU enabled)
after cloning/pulling the repo and installing monai + wandb.

Ties together every module built so far:
  dataset.py -> real subject index, patient-level split, transforms
  model.py   -> UNet3D
  losses.py  -> FocalDiceLoss
  train.py   -> the actual training loop

This is intentionally a standalone script (not itself imported by anything
else) so it can be copy-pasted directly into a Kaggle notebook cell, or run
as `!python src/run_training.py` if the repo is cloned there.
"""

import os
import random
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import (
    DATASET_ROOT,
    AneurysmDataset,
    build_subject_index,
    get_train_transforms,
    get_val_patch_transforms,
    get_val_transforms,
)
from losses import FocalDiceLoss
from model import UNet3D
from train import TrainConfig, train


def patient_level_split(records, val_fraction=0.2, seed=42):
    """
    Splits subject records into train/val sets. Since each SubjectRecord
    already represents exactly one patient (one session per patient, per
    our earlier dataset.py design), a simple random split over records is
    already patient-level-safe -- there is no risk of the same patient
    appearing in both splits, because there is only ever one record per
    patient in the first place. Explicitly asserted below rather than just
    assumed, since silently relying on this without checking would be a
    fragile, easy-to-break assumption if dataset.py's logic ever changed to
    allow multiple sessions per patient in the future.
    """
    subject_ids = [r.subject_id for r in records]
    assert len(subject_ids) == len(set(subject_ids)), (
        "Duplicate subject_id found across records -- patient-level split "
        "assumption (one record per patient) is violated. Fix dataset.py "
        "before proceeding, or this split will leak patient data."
    )

    rng = random.Random(seed)
    shuffled = records.copy()
    rng.shuffle(shuffled)

    num_val = max(1, int(len(shuffled) * val_fraction))
    val_records = shuffled[:num_val]
    train_records = shuffled[num_val:]

    print(
        f"Patient-level split: {len(train_records)} train, {len(val_records)} val "
        f"(seed={seed}, no patient overlap by construction)"
    )
    return train_records, val_records


def main():
    # -----------------------------------------------------------------
    # 1. Build subject index from the real dataset
    # -----------------------------------------------------------------
    print("Building subject index...")
    records = build_subject_index(DATASET_ROOT)

    if len(records) == 0:
        raise RuntimeError(
            "No usable subjects found. Check DATASET_ROOT in dataset.py "
            "matches the actual attached Kaggle dataset path."
        )

    # -----------------------------------------------------------------
    # 2. Patient-level train/val split
    # -----------------------------------------------------------------
    train_records, val_records = patient_level_split(
        records, val_fraction=0.2, seed=42
    )

    # -----------------------------------------------------------------
    # 3. Build datasets + dataloaders
    # -----------------------------------------------------------------
    patch_size = (64, 64, 64)

    train_dataset = AneurysmDataset(
        train_records,
        get_train_transforms(
            patch_size=patch_size, pos=2, neg=1, num_samples=1
        ),
    )

    val_dataset = AneurysmDataset(
        val_records,
        get_val_patch_transforms(patch_size=patch_size),
    )

    # IMPORTANT CAVEAT, worth knowing for interviews: get_val_transforms()
    # does NOT crop to a fixed patch size, so val_dataset returns full,
    # variably-sized volumes. train.py's validate_one_epoch() runs these
    # through the model with a single direct forward pass, NOT sliding-window
    # inference -- meaning during-training validation Dice is only a rough,
    # fast proxy for real performance, not the final reportable metric.
    # Real evaluation (with proper sliding-window inference via infer.py and
    # full voxel/lesion metrics via metrics.py) should be run separately on
    # the best checkpoint, not read off this quick per-epoch validation number.
    # Practically, since full volumes vary in size and a batch_size>1 would
    # fail on mismatched shapes, val batch_size must stay at 1.

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # -----------------------------------------------------------------
    # 4. Build model + loss
    # -----------------------------------------------------------------
    model = UNet3D(in_channels=1, out_channels=1, base_filters=16, depth=4)
    loss_fn = FocalDiceLoss(
        dice_weight=1.0, focal_weight=1.0, focal_alpha=0.25, focal_gamma=2.0
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # -----------------------------------------------------------------
    # 5. Configure and run training
    # -----------------------------------------------------------------
    config = TrainConfig(
        num_epochs=50,
        learning_rate=1e-3,
        weight_decay=1e-5,
        optimizer_name="adamw",
        lr_scheduler_name="cosine",
        use_amp=True,
        checkpoint_dir="/kaggle/working/checkpoints",
        checkpoint_every_n_epochs=5,
        experiment_name="baseline_focaldice_patch64",
        wandb_project="aneurysm-3d-segmentation",
        grad_clip_norm=1.0,
    )

    print(f"\nStarting training: {config.experiment_name}")
    print(f"Device: {config.device}")
    results = train(
        model, train_loader, val_loader, loss_fn, config, use_wandb=True
    )

    print(f"\nTraining finished. Best val Dice: {results['best_val_dice']:.4f}")
    print(f"Checkpoints saved to: {config.checkpoint_dir}")


if __name__ == "__main__":
    main()
