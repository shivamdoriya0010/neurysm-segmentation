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
    build_subject_index,
    AneurysmDataset,
    get_train_transforms,
    get_val_transforms,
    DATASET_ROOT,
)
from model import UNet3D
from losses import FocalDiceLoss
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

    print(f"Patient-level split: {len(train_records)} train, {len(val_records)} val "
          f"(seed={seed}, no patient overlap by construction)")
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
    train_records, val_records = patient_level_split(records, val_fraction=0.2, seed=42)

    # -----------------------------------------------------------------
    # 3. Build datasets + dataloaders
    # -----------------------------------------------------------------
    patch_size = (64, 64, 64)

    train_dataset = AneurysmDataset(
        train_records,
        get_train_transforms(patch_size=patch_size, pos=2, neg=1, num_samples=1),
    )
    val_dataset = AneurysmDataset(
        val_records,
        get_val_transforms(),  # NOTE: full volumes, not patches -- see caveat below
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
        train_dataset, batch_size=2, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True
    )

    # -----------------------------------------------------------------
    # 4. Build model + loss
    # -----------------------------------------------------------------
    model = UNet3D(in_channels=1, out_channels=1, base_filters=16, depth=4)
    loss_fn = FocalDiceLoss(dice_weight=1.0, focal_weight=1.0, focal_alpha=0.25, focal_gamma=2.0)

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
    results = train(model, train_loader, val_loader, loss_fn, config, use_wandb=True)

    print(f"\nTraining finished. Best val Dice: {results['best_val_dice']:.4f}")
    print(f"Checkpoints saved to: {config.checkpoint_dir}")

    # -----------------------------------------------------------------
    # 6. Auto-push the best checkpoint to GitHub -- runs automatically,
    #    no manual step needed. This exists specifically because Kaggle
    #    sessions can idle-timeout or reset silently (discovered the hard
    #    way after an overnight run's checkpoint was lost when the session
    #    reset before it could be manually saved). Uses a GitHub token
    #    stored as a Kaggle Secret, same pattern as the W&B API key.
    # -----------------------------------------------------------------
    auto_push_checkpoint_to_github(
        checkpoint_dir=config.checkpoint_dir,
        experiment_name=config.experiment_name,
        repo_url="https://github.com/shivamdoriya0010/aneurysm-segmentation.git",
    )


def auto_push_checkpoint_to_github(checkpoint_dir: str, experiment_name: str, repo_url: str):
    """
    Commits and pushes the best checkpoint file to GitHub automatically,
    using a GITHUB_TOKEN stored as a Kaggle Secret. Runs at the very end of
    main() so it happens with zero manual intervention -- safe even if the
    person running training is asleep or the Kaggle session disconnects
    shortly after training completes.

    Note: GitHub has a 100MB per-file hard limit (warns above 50MB). This
    model's checkpoints are well under that (a few tens of MB for this
    architecture size), so plain git works here. If checkpoints grow larger
    in a future experiment (e.g. a much wider model), switch to Git LFS or
    push to a Kaggle Dataset/Model instead -- flagged here rather than
    silently failing on a future larger checkpoint.
    """
    import subprocess
    try:
        from kaggle_secrets import UserSecretsClient
        github_token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception as e:
        print(f"\nWARNING: Could not retrieve GITHUB_TOKEN secret ({e}). "
              f"Skipping auto-push -- checkpoint is only saved locally at "
              f"{checkpoint_dir} and may be LOST if this Kaggle session resets. "
              f"Manually save it now if this warning appears.")
        return

    best_ckpt_path = os.path.join(checkpoint_dir, f"{experiment_name}_best.pth")
    if not os.path.exists(best_ckpt_path):
        print(f"WARNING: expected checkpoint not found at {best_ckpt_path}, skipping auto-push.")
        return

    repo_dir = "/kaggle/working/aneurysm-segmentation"
    dest_path = os.path.join(repo_dir, "checkpoints", os.path.basename(best_ckpt_path))
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    import shutil
    shutil.copy2(best_ckpt_path, dest_path)

    authed_url = repo_url.replace("https://", f"https://{github_token}@")

    commands = [
        f"cd {repo_dir} && git add checkpoints/{os.path.basename(best_ckpt_path)}",
        f"cd {repo_dir} && git commit -m 'Auto-push checkpoint: {experiment_name}'",
        f"cd {repo_dir} && git push {authed_url} main",
    ]
    for cmd in commands:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        # Redact the token from any printed output before showing it
        safe_output = (result.stdout + result.stderr).replace(github_token, "***")
        print(safe_output)
        if result.returncode != 0 and "push" in cmd:
            print("WARNING: auto-push to GitHub failed. Checkpoint remains only "
                  "in /kaggle/working -- save it manually before the session ends.")
            return

    print(f"\nSuccessfully auto-pushed checkpoint to GitHub: checkpoints/"
          f"{os.path.basename(best_ckpt_path)}")


if __name__ == "__main__":
    main()
