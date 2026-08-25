"""
Full-volume inference for 3D aneurysm segmentation.

Training operates on small patches (e.g. 64x64x64) for memory reasons, but a
real prediction needs to cover an ENTIRE scan volume. This module bridges
that gap using MONAI's SlidingWindowInferer:

- The full volume is swept with overlapping patches of the same size the
  model was trained on.
- Each patch gets a forward pass through the model (inference only, no
  gradients).
- Overlapping predictions are combined using Gaussian-weighted blending
  (MONAI's default "gaussian" mode) -- voxels near a patch's center are
  trusted more than voxels near a patch's edge, avoiding visible seams at
  patch boundaries in the final stitched output.

This is deliberately kept separate from train.py: training needs gradients,
backprop, and patch-level batching; inference needs none of that and instead
needs to reconstruct one coherent full-volume prediction. Reusing
model.py's UNet3D is the only thing shared between the two.
"""

import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from monai.inferers import SlidingWindowInferer

import sys
sys.path.insert(0, os.path.dirname(__file__))
from metrics import remove_small_components


@dataclass
class InferenceConfig:
    patch_size: tuple = (64, 64, 64)
    sw_batch_size: int = 4          # how many patches processed per forward pass
    overlap: float = 0.5            # 50% overlap between adjacent patches
    blend_mode: str = "gaussian"    # Gaussian-weighted blending, see module docstring
    threshold: float = 0.5          # probability threshold for binarizing
    remove_small: bool = True
    min_component_size: int = 5
    use_amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def load_model_from_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> nn.Module:
    """
    Loads trained weights from a checkpoint saved by train.py's
    save_checkpoint() function into an already-constructed model instance
    (e.g. UNet3D(...)), and puts the model in eval mode.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}, "
          f"metrics: {checkpoint.get('metrics', {})}")
    return model


class SlidingWindowPredictor:
    """
    Wraps a trained model with MONAI's SlidingWindowInferer for full-volume
    prediction, plus thresholding and connected-component post-processing.
    """

    def __init__(self, model: nn.Module, config: InferenceConfig):
        self.model = model
        self.config = config
        self.inferer = SlidingWindowInferer(
            roi_size=config.patch_size,
            sw_batch_size=config.sw_batch_size,
            overlap=config.overlap,
            mode=config.blend_mode,
            device=torch.device(config.device),
        )
        self.model.eval()
        self.model.to(config.device)

    @torch.no_grad()
    def predict_volume(self, image: torch.Tensor) -> dict:
        """
        Runs full-volume sliding-window inference on one preprocessed image.

        Args:
            image: tensor of shape (1, C, D, H, W) -- a single volume with a
                batch dimension of 1 (MONAI's inferer expects this shape),
                already normalized the same way training patches were
                (see dataset.py's get_val_transforms()).

        Returns a dict with "probabilities", "binary_mask" (thresholded +
        optionally connected-component-cleaned), and "inference_time_sec".
        """
        image = image.to(self.config.device)
        start_time = time.time()

        with torch.autocast(device_type="cuda" if self.config.device == "cuda" else "cpu",
                             enabled=self.config.use_amp):
            logits = self.inferer(inputs=image, network=self.model)

        elapsed = time.time() - start_time

        probabilities = torch.sigmoid(logits)
        binary_mask = (probabilities > self.config.threshold).float()

        binary_mask_np = binary_mask.squeeze().cpu().numpy().astype(np.uint8)
        if self.config.remove_small:
            binary_mask_np = remove_small_components(
                binary_mask_np, min_voxel_size=self.config.min_component_size
            )

        return {
            "probabilities": probabilities.squeeze().cpu().numpy(),
            "binary_mask": binary_mask_np,
            "inference_time_sec": elapsed,
        }


def run_inference_on_subject(
    predictor: SlidingWindowPredictor,
    scan_path: str,
    val_transforms,
) -> dict:
    """
    Convenience end-to-end function: loads one raw scan file from disk,
    applies the (non-augmenting) validation transform pipeline from
    dataset.py, and runs full sliding-window inference on it.
    """
    import nibabel as nib

    scan_img = nib.load(scan_path)
    scan_array = scan_img.get_fdata().astype(np.float32)[np.newaxis, ...]  # add channel dim

    data_dict = {"image": scan_array, "label": np.zeros_like(scan_array)}  # dummy label, unused
    transformed = val_transforms(data_dict)

    image_tensor = transformed["image"].unsqueeze(0)  # add batch dim: (1, C, D, H, W)

    result = predictor.predict_volume(image_tensor)
    result["scan_path"] = scan_path
    result["affine"] = scan_img.affine  # needed if saving the prediction back as a NIfTI file
    return result


if __name__ == "__main__":
    print("Running sliding-window inference smoke test on synthetic data...")

    sys.path.insert(0, os.path.dirname(__file__))
    from model import UNet3D

    model = UNet3D(in_channels=1, out_channels=1, base_filters=8, depth=2)
    config = InferenceConfig(
        patch_size=(32, 32, 32),
        sw_batch_size=2,
        overlap=0.25,
        use_amp=False,
        device="cpu",
        remove_small=True,
        min_component_size=3,
    )
    predictor = SlidingWindowPredictor(model, config)

    synthetic_volume = torch.randn(1, 1, 64, 64, 64)
    result = predictor.predict_volume(synthetic_volume)

    print(f"  Input volume shape:  {synthetic_volume.shape}")
    print(f"  Output probability map shape: {result['probabilities'].shape}")
    print(f"  Output binary mask shape:     {result['binary_mask'].shape}")
    print(f"  Inference time: {result['inference_time_sec']:.3f}s")

    assert result["probabilities"].shape == (64, 64, 64), "Probability map shape mismatch!"
    assert result["binary_mask"].shape == (64, 64, 64), "Binary mask shape mismatch!"
    assert result["probabilities"].min() >= 0.0 and result["probabilities"].max() <= 1.0, \
        "Probabilities out of [0,1] range!"
    assert set(np.unique(result["binary_mask"]).tolist()).issubset({0, 1}), \
        "Binary mask contains non-binary values!"

    print("\nSliding-window inference smoke test passed -- output shape matches "
          "input despite being built from multiple overlapping smaller patches.")
