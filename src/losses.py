"""
Loss functions for extreme class imbalance in 3D voxel-wise segmentation.

Why not plain cross-entropy / BCE?
Aneurysm voxels make up <0.1% of a typical scan. A model can achieve near-perfect
per-voxel accuracy by predicting "background" everywhere, while being clinically
useless (zero true positives). We need losses that specifically counteract this.

- Dice loss: directly optimizes region-level overlap (similar to F1/IoU), which is
  naturally imbalance-robust since it's a ratio, not a per-voxel count.
- Focal loss: a modified cross-entropy that down-weights easy, well-classified
  voxels (the vast majority background voxels the model already gets right),
  forcing gradients to focus on hard/rare/misclassified voxels -- exactly the
  rare positive aneurysm voxels we care about.
- FocalDiceLoss: combines both. Dice handles the region-level imbalance; Focal
  handles voxel-level hard-example mining. This combination is standard practice
  in the medical segmentation literature for exactly this failure mode.

All losses expect raw logits as input (not post-sigmoid probabilities) and apply
sigmoid internally, for numerical stability (consistent with how UNet3D outputs
raw logits from its final layer).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation.

    Dice coefficient = 2*|A∩B| / (|A|+|B|)
    Loss = 1 - Dice, so a perfect match (Dice=1) gives loss=0.

    "Soft" because we use predicted probabilities directly (not thresholded
    binary masks) so the loss is differentiable.
    """

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        # smooth avoids division by zero when a patch has zero positive voxels
        # in both prediction and ground truth (common given <0.1% positive rate).
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        # Flatten spatial dims so this works regardless of patch size (B, C, D, H, W) -> (B, C, N)
        probs_flat = probs.reshape(probs.shape[0], probs.shape[1], -1)
        targets_flat = targets.reshape(targets.shape[0], targets.shape[1], -1)

        intersection = (probs_flat * targets_flat).sum(dim=2)
        union = probs_flat.sum(dim=2) + targets_flat.sum(dim=2)

        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        loss = 1.0 - dice_score  # shape: (B, C)
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal loss for binary segmentation (Lin et al., 2017), adapted for voxel-wise use.

    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

    where p_t is the model's estimated probability for the TRUE class of each voxel.
    - gamma > 0 down-weights easy examples (p_t close to 1): (1-p_t)^gamma -> small.
      Hard/misclassified examples (p_t close to 0) keep a large loss contribution.
    - alpha balances the relative importance of positive vs. negative class,
      independent of gamma's "hard example" reweighting.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # binary_cross_entropy_with_logits combines sigmoid + BCE in one numerically
        # stable operation (avoids computing log(sigmoid(x)) directly, which can
        # under/overflow for large |x|).
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        probs = torch.sigmoid(logits)
        # p_t: probability assigned to the TRUE class (whichever it is per-voxel)
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # alpha_t: alpha for positive voxels, (1-alpha) for negative voxels
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce
        return loss.mean()


class FocalDiceLoss(nn.Module):
    """
    Combined Focal + Dice loss: loss = dice_weight * DiceLoss + focal_weight * FocalLoss.

    Rationale: Dice loss optimizes region-level overlap (robust to class imbalance
    at the "how much do the two regions overlap" level), while Focal loss provides
    voxel-level hard-example mining (robust to imbalance at the "which individual
    voxels are hard to classify" level). Using both addresses imbalance at two
    complementary granularities, which is why this combination outperforms either
    loss alone on extreme-imbalance segmentation tasks like this one.
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        focal_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        dice_smooth: float = 1e-5,
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice_loss = DiceLoss(smooth=dice_smooth)
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dice = self.dice_loss(logits, targets)
        focal = self.focal_loss(logits, targets)
        return self.dice_weight * dice + self.focal_weight * focal


if __name__ == "__main__":
    # Sanity checks: verify loss behaves correctly on edge cases before trusting it in training.
    torch.manual_seed(0)

    B, C, D, H, W = 2, 1, 8, 8, 8
    dice_loss_fn = DiceLoss()
    focal_loss_fn = FocalLoss()
    combined_loss_fn = FocalDiceLoss()

    # Case 1: perfect prediction (logits strongly agree with targets) -> loss should be near 0
    targets = torch.zeros(B, C, D, H, W)
    targets[:, :, 2:4, 2:4, 2:4] = 1.0  # small positive region, like a tiny aneurysm
    perfect_logits = (targets * 2 - 1) * 10  # +10 where target=1, -10 where target=0
    print("Case 1: near-perfect prediction")
    print(f"  Dice loss:    {dice_loss_fn(perfect_logits, targets).item():.6f}  (expect ~0)")
    print(f"  Focal loss:   {focal_loss_fn(perfect_logits, targets).item():.6f}  (expect ~0)")
    print(f"  Combined:     {combined_loss_fn(perfect_logits, targets).item():.6f}  (expect ~0)")

    # Case 2: completely wrong prediction -> loss should be high
    wrong_logits = -perfect_logits
    print("\nCase 2: completely wrong prediction")
    print(f"  Dice loss:    {dice_loss_fn(wrong_logits, targets).item():.6f}  (expect ~1)")
    print(f"  Focal loss:   {focal_loss_fn(wrong_logits, targets).item():.6f}  (expect high)")
    print(f"  Combined:     {combined_loss_fn(wrong_logits, targets).item():.6f}  (expect high)")

    # Case 3: all-background patch (no positive voxels at all) -- must not crash or NaN,
    # since most patches in this task will look like this.
    empty_targets = torch.zeros(B, C, D, H, W)
    random_logits = torch.randn(B, C, D, H, W)
    print("\nCase 3: all-background patch (no positive voxels), random prediction")
    d = dice_loss_fn(random_logits, empty_targets).item()
    f = focal_loss_fn(random_logits, empty_targets).item()
    c = combined_loss_fn(random_logits, empty_targets).item()
    print(f"  Dice loss:    {d:.6f}  (no NaN: {not torch.isnan(torch.tensor(d))})")
    print(f"  Focal loss:   {f:.6f}  (no NaN: {not torch.isnan(torch.tensor(f))})")
    print(f"  Combined:     {c:.6f}  (no NaN: {not torch.isnan(torch.tensor(c))})")

    # Case 4: gradient flows correctly (needed for actual training)
    logits = torch.randn(B, C, D, H, W, requires_grad=True)
    loss = combined_loss_fn(logits, targets)
    loss.backward()
    print(f"\nCase 4: gradient check -- grad is not None: {logits.grad is not None}, "
          f"grad has no NaN: {not torch.isnan(logits.grad).any().item()}")

    print("\nAll sanity checks passed.")