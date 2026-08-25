"""
Training loop for 3D aneurysm segmentation.

This module is fully dataset-agnostic: it accepts a PyTorch DataLoader (built
from whatever dataset.py produces) and knows nothing about file paths, NIfTI
files, or dataset-specific folder structure. This means it never needs to
change once the real dataset is wired in via dataset.py -- only dataset.py
does.

Key engineering pieces:
- Mixed-precision training (torch.cuda.amp) to fit larger patches/batches in
  limited GPU memory and speed up training on Kaggle's T4 GPUs.
- Checkpointing every N epochs (and always saving the best-so-far model),
  since Kaggle notebook sessions can time out and killing a run shouldn't
  lose progress.
- Weights & Biases logging of loss/metrics per epoch, for comparing
  experiments across the ablation sweep.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import wandb


@dataclass
class TrainConfig:
    """All training hyperparameters in one place, so experiment configs are easy to log and vary."""

    num_epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    optimizer_name: str = "adamw"  # "adamw" or "sgd"
    lr_scheduler_name: str = "cosine"  # "cosine" or "step" or "none"
    lr_step_size: int = 20  # only used if lr_scheduler_name == "step"
    lr_gamma: float = 0.5  # decay factor for step scheduler
    use_amp: bool = True
    checkpoint_dir: str = "checkpoints"
    checkpoint_every_n_epochs: int = 1
    experiment_name: str = "baseline"
    wandb_project: str = "aneurysm-3d-segmentation"
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    grad_clip_norm: Optional[float] = 1.0  # None to disable gradient clipping


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    if config.optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
    elif config.optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=config.learning_rate, momentum=0.9,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {config.optimizer_name}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig):
    if config.lr_scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.num_epochs)
    elif config.lr_scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
        )
    elif config.lr_scheduler_name == "none":
        return None
    raise ValueError(f"Unknown scheduler: {config.lr_scheduler_name}")


def dice_score_from_logits(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-5) -> float:
    """Quick Dice score for monitoring during training (not the final evaluation metric)."""
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum()
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.item()


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    config: TrainConfig,
) -> dict:
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    num_batches = 0

    for batch in dataloader:
        images = batch["image"].to(config.device, non_blocking=True)
        masks = batch["mask"].to(config.device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda', enabled=config.use_amp):
            logits = model(images)
            loss = loss_fn(logits, masks)

        scaler.scale(loss).backward()

        if config.grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        running_dice += dice_score_from_logits(logits.detach(), masks)
        num_batches += 1

    return {
        "train_loss": running_loss / max(num_batches, 1),
        "train_dice": running_dice / max(num_batches, 1),
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    config: TrainConfig,
) -> dict:
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    num_batches = 0

    for batch in dataloader:
        images = batch["image"].to(config.device, non_blocking=True)
        masks = batch["mask"].to(config.device, non_blocking=True)

        with torch.amp.autocast('cuda', enabled=config.use_amp):
            logits = model(images)
            loss = loss_fn(logits, masks)

        running_loss += loss.item()
        running_dice += dice_score_from_logits(logits, masks)
        num_batches += 1

    return {
        "val_loss": running_loss / max(num_batches, 1),
        "val_dice": running_dice / max(num_batches, 1),
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    config: TrainConfig,
    is_best: bool = False,
):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": config.__dict__,
    }
    filename = f"{config.experiment_name}_epoch{epoch}.pth"
    torch.save(checkpoint, os.path.join(config.checkpoint_dir, filename))

    if is_best:
        best_path = os.path.join(config.checkpoint_dir, f"{config.experiment_name}_best.pth")
        torch.save(checkpoint, best_path)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    config: TrainConfig,
    use_wandb: bool = True,
):
    """
    Full training loop: runs for config.num_epochs, validating and checkpointing
    each epoch, logging to W&B if enabled.

    This function is intentionally decoupled from any specific dataset -- it only
    ever sees batches shaped like {"image": tensor, "mask": tensor} coming out of
    the DataLoader, so it never needs to change once the real dataset is plugged
    in via dataset.py.
    """
    model.to(config.device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    scaler = torch.amp.GradScaler('cuda', enabled=config.use_amp)

    if use_wandb:
        wandb.init(project=config.wandb_project, name=config.experiment_name, config=config.__dict__)

    best_val_dice = -1.0

    for epoch in range(1, config.num_epochs + 1):
        start_time = time.time()

        train_metrics = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, config)
        val_metrics = validate_one_epoch(model, val_loader, loss_fn, config)

        if scheduler is not None:
            scheduler.step()

        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        log_dict = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "epoch_time_sec": epoch_time,
            **train_metrics,
            **val_metrics,
        }
        print(
            f"[{config.experiment_name}] Epoch {epoch}/{config.num_epochs} "
            f"| train_loss={train_metrics['train_loss']:.4f} "
            f"| val_loss={val_metrics['val_loss']:.4f} "
            f"| val_dice={val_metrics['val_dice']:.4f} "
            f"| lr={current_lr:.2e} "
            f"| time={epoch_time:.1f}s"
        )

        if use_wandb:
            wandb.log(log_dict)

        is_best = val_metrics["val_dice"] > best_val_dice
        if is_best:
            best_val_dice = val_metrics["val_dice"]

        if epoch % config.checkpoint_every_n_epochs == 0 or is_best or epoch == config.num_epochs:
            save_checkpoint(model, optimizer, epoch, log_dict, config, is_best=is_best)

    if use_wandb:
        wandb.finish()

    return {"best_val_dice": best_val_dice}


if __name__ == "__main__":
    # Smoke test with fully synthetic data -- verifies the training loop itself
    # (optimizer, AMP, checkpointing, logging) works end-to-end before ever
    # touching real data. Run on CPU with tiny patches, no GPU/data required.
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from model import UNet3D
    from losses import FocalDiceLoss
    from torch.utils.data import Dataset

    class DummyVolumeDataset(Dataset):
        """Synthetic dataset standing in for the real one -- same batch shape/keys."""

        def __init__(self, num_samples: int = 8, patch_size: int = 32):
            self.num_samples = num_samples
            self.patch_size = patch_size

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            image = torch.randn(1, self.patch_size, self.patch_size, self.patch_size)
            mask = torch.zeros(1, self.patch_size, self.patch_size, self.patch_size)
            # sprinkle a tiny "positive region" so Dice isn't trivially 0 the whole time
            c = self.patch_size // 2
            mask[:, c - 2 : c + 2, c - 2 : c + 2, c - 2 : c + 2] = 1.0
            return {"image": image, "mask": mask}

    print("Running training loop smoke test on synthetic data (CPU, tiny patches)...")

    train_ds = DummyVolumeDataset(num_samples=8, patch_size=32)
    val_ds = DummyVolumeDataset(num_samples=4, patch_size=32)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    model = UNet3D(in_channels=1, out_channels=1, base_filters=8, depth=2)  # tiny model for speed
    loss_fn = FocalDiceLoss()
    config = TrainConfig(
        num_epochs=2,
        use_amp=False,  # AMP requires CUDA; disabled for this CPU smoke test
        device="cpu",
        checkpoint_dir="/tmp/smoke_test_checkpoints",
        experiment_name="smoke_test",
    )

    results = train(model, train_loader, val_loader, loss_fn, config, use_wandb=False)
    print(f"\nSmoke test finished. Best val Dice: {results['best_val_dice']:.4f}")
    print("Training loop verified end-to-end (optimizer, AMP-disabled path, checkpointing).")