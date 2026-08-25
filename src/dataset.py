"""
Data pipeline for 3D aneurysm segmentation on the Royal Brisbane TOF-MRA
Intracranial Aneurysm Database.

Design goals, matching how model.py / losses.py / train.py were already built:
- Output batches shaped exactly like {"image": tensor, "mask": tensor}, since
  that's the contract train.py's train_one_epoch/validate_one_epoch already
  expect. This file is the ONLY one that needs to change if the dataset
  changes again later.
- Patient-level train/val/test split, explicit and commented (classic
  interview question: a patient-level leak — same patient's slices/patches in
  both train and val — silently inflates val metrics because the model has
  effectively already seen that anatomy).
- Positive-biased patch sampling: aneurysms are a tiny fraction of total
  volume, so pure uniform-random cropping would give you mostly empty
  patches and near-zero learning signal early in training. MONAI's
  RandCropByPosNegLabeld handles this directly (see NOTE below).

Layout discovery
-----------------
The Royal Brisbane dataset's folder structure isn't yet confirmed, so this
module tries two common layouts and tells you clearly which one it found (or
that it found neither, so you can adjust the glob patterns instead of
silently loading nothing):

  Layout A (per-patient folder):
      DATA_ROOT/<patient_id>/<something with 'tof' or 'image' in the name>.nii.gz
      DATA_ROOT/<patient_id>/<something with 'mask'/'seg'/'label' in the name>.nii.gz

  Layout B (flat folder, id encoded in filename):
      DATA_ROOT/<patient_id>_image.nii.gz  (or _tof.nii.gz)
      DATA_ROOT/<patient_id>_mask.nii.gz   (or _seg.nii.gz / _label.nii.gz)

If your actual layout doesn't match either, edit `discover_cases()` — the
rest of the pipeline (splitting, transforms, Dataset class) doesn't care how
cases were found, only that it gets a list of {"patient_id", "image", "mask"}
dicts back.
"""

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional

from torch.utils.data import DataLoader
from monai.data import Dataset as MonaiDataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRangePercentilesd,
    RandCropByPosNegLabeld,
    RandFlipd,
    Rand3DElasticd,
    EnsureTyped,
)

IMAGE_HINTS = ("tof", "image", "img", "mra")
MASK_HINTS = ("mask", "seg", "label", "annotation")


# ---------------------------------------------------------------------------
# Case discovery
# ---------------------------------------------------------------------------


def _matches_any(name: str, hints) -> bool:
    lname = name.lower()
    return any(h in lname for h in hints)


def _discover_layout_a(data_root: Path) -> List[Dict]:
    """Per-patient subfolder layout."""
    cases = []
    for patient_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        niftis = list(patient_dir.glob("*.nii.gz")) + list(patient_dir.glob("*.nii"))
        image_path = next((f for f in niftis if _matches_any(f.name, IMAGE_HINTS)), None)
        mask_path = next((f for f in niftis if _matches_any(f.name, MASK_HINTS)), None)
        if image_path and mask_path:
            cases.append({
                "patient_id": patient_dir.name,
                "image": str(image_path),
                "mask": str(mask_path),
            })
    return cases


def _discover_layout_b(data_root: Path) -> List[Dict]:
    """Flat folder, patient id encoded in filename (id_image.nii.gz / id_mask.nii.gz)."""
    niftis = list(data_root.glob("*.nii.gz")) + list(data_root.glob("*.nii"))
    masks_by_id, images_by_id = {}, {}

    for f in niftis:
        stem = f.name.replace(".nii.gz", "").replace(".nii", "")
        # patient id = everything before the first hint token, e.g. "0042_tof" -> "0042"
        m = re.match(r"^(.*?)[_\-](tof|image|img|mra|mask|seg|label|annotation)", stem, re.I)
        if not m:
            continue
        patient_id = m.group(1)
        if _matches_any(stem, MASK_HINTS):
            masks_by_id[patient_id] = str(f)
        elif _matches_any(stem, IMAGE_HINTS):
            images_by_id[patient_id] = str(f)

    cases = []
    for pid in sorted(set(images_by_id) & set(masks_by_id)):
        cases.append({"patient_id": pid, "image": images_by_id[pid], "mask": masks_by_id[pid]})
    return cases


def discover_cases(data_root: str) -> List[Dict]:
    """
    Tries Layout A then Layout B. Raises with a clear message if neither
    finds any image/mask pairs, rather than silently returning an empty
    dataset that fails mysteriously three files downstream.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")

    cases = _discover_layout_a(root)
    layout_used = "A (per-patient folder)"

    if not cases:
        cases = _discover_layout_b(root)
        layout_used = "B (flat folder, id in filename)"

    if not cases:
        raise RuntimeError(
            f"No image/mask pairs found under {data_root} using either known layout. "
            f"Run `ls {data_root}` (and one subfolder, if applicable) and check the "
            f"actual filenames against IMAGE_HINTS/MASK_HINTS in dataset.py, then either "
            f"rename files or extend the hint lists / discover_* functions."
        )

    print(f"[dataset] Discovered {len(cases)} cases using layout {layout_used}.")
    return cases


# ---------------------------------------------------------------------------
# Patient-level split
# ---------------------------------------------------------------------------


def patient_level_split(
    cases: List[Dict], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> Dict[str, List[Dict]]:
    """
    Splits by PATIENT, not by patch or slice. This is the part that's easy to
    get subtly wrong: if you split after patch-cropping, or split by file
    instead of by patient, patches from the same patient's scan can end up in
    both train and val. The model then partially "recognizes" that patient's
    anatomy at val time, val metrics look better than they should, and the
    gap only shows up later on a truly held-out test set (or in production).

    Each entry in `cases` is already one-row-per-patient here (one image/mask
    pair per patient), so a plain shuffle+slice on the case list IS a
    patient-level split -- but we do it explicitly and by patient_id (not
    just list index) so this stays correct even if the dataset later has
    multiple scans per patient.
    """
    patient_ids = sorted({c["patient_id"] for c in cases})
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    n = len(patient_ids)
    n_val = max(1, int(round(n * val_frac))) if n > 1 else 0
    n_test = max(1, int(round(n * test_frac))) if n > 2 else 0
    n_train = n - n_val - n_test

    train_ids = set(patient_ids[:n_train])
    val_ids = set(patient_ids[n_train:n_train + n_val])
    test_ids = set(patient_ids[n_train + n_val:])

    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids), \
        "Patient-level split produced overlapping sets -- this should be impossible, stop and debug."

    split = {
        "train": [c for c in cases if c["patient_id"] in train_ids],
        "val": [c for c in cases if c["patient_id"] in val_ids],
        "test": [c for c in cases if c["patient_id"] in test_ids],
    }
    print(
        f"[dataset] Patient-level split -> train: {len(split['train'])} "
        f"({len(train_ids)} patients), val: {len(split['val'])} ({len(val_ids)} patients), "
        f"test: {len(split['test'])} ({len(test_ids)} patients)"
    )
    return split


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    data_root: str = "data"
    patch_size: tuple = (96, 96, 96)
    target_spacing: tuple = (0.5, 0.5, 0.5)  # mm, adjust once you know Royal Brisbane's native spacing
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42
    use_elastic: bool = True
    # positive:negative patch ratio for RandCropByPosNegLabeld -- 1:1 means half your
    # sampled patches are guaranteed to contain at least one positive voxel, which is
    # the "positive-biased sampling" the roadmap calls for. Tune this; too high (e.g.
    # only ever positive patches) can teach the model background never exists.
    pos_neg_ratio: tuple = (1, 1)
    num_samples_per_volume: int = 2  # patches drawn per loaded volume, per RandCropByPosNegLabeld call


def build_transforms(config: DataConfig, train: bool) -> Compose:
    keys = ["image", "mask"]

    common = [
        LoadImaged(keys=keys, image_only=True),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=config.target_spacing, mode=("bilinear", "nearest")),
        ScaleIntensityRangePercentilesd(
            keys=["image"], lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
        ),
    ]

    if not train:
        # Val/test: no random cropping/augmentation -- evaluate.py will handle
        # sliding-window inference over the full volume later (Day 8).
        return Compose(common + [EnsureTyped(keys=keys)])

    train_transforms = common + [
        # NOTE: this is the positive-biased sampler called for in the roadmap.
        # pos/neg ratio controls what fraction of crops are forced to contain
        # foreground; without this, with <0.1% positive voxels, uniform random
        # cropping would give near-all-empty patches and the model would barely
        # ever see a positive example early in training.
        RandCropByPosNegLabeld(
            keys=keys,
            label_key="mask",
            spatial_size=config.patch_size,
            pos=config.pos_neg_ratio[0],
            neg=config.pos_neg_ratio[1],
            num_samples=config.num_samples_per_volume,
            image_key="image",
            image_threshold=0,
        ),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
    ]

    if config.use_elastic:
        train_transforms.append(
            Rand3DElasticd(
                keys=keys,
                sigma_range=(5, 8),
                magnitude_range=(50, 150),
                prob=0.2,
                mode=("bilinear", "nearest"),
            )
        )

    train_transforms.append(EnsureTyped(keys=keys))
    return Compose(train_transforms)


# ---------------------------------------------------------------------------
# Dataloader construction
# ---------------------------------------------------------------------------


def get_dataloaders(config: DataConfig, batch_size: int = 2, num_workers: int = 4):
    """
    Returns (train_loader, val_loader, test_loader), each yielding
    {"image": tensor, "mask": tensor} batches -- exactly what train.py's
    train_one_epoch / validate_one_epoch already expect. train.py does not
    need to change.
    """
    cases = discover_cases(config.data_root)
    split = patient_level_split(cases, config.val_frac, config.test_frac, config.seed)

    train_ds = MonaiDataset(data=split["train"], transform=build_transforms(config, train=True))
    val_ds = MonaiDataset(data=split["val"], transform=build_transforms(config, train=False))
    test_ds = MonaiDataset(data=split["test"], transform=build_transforms(config, train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    # val/test: batch_size=1 since these yield full volumes (no patch cropping), which
    # vary in size after resampling and can't be collated into a batch >1 without padding.
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Day 2 sanity check: load a few real samples, confirm shapes look right,
    # save a slice + mask overlay so you can eyeball alignment visually.
    #
    # Run this on Kaggle (where the data actually lives) with:
    #   python dataset.py --data_root /kaggle/input/<your-dataset-slug>
    import argparse
    import matplotlib
    matplotlib.use("Agg")  # headless-safe for Kaggle/servers
    import matplotlib.pyplot as plt
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--out_png", type=str, default="dataset_sanity_check.png")
    args = parser.parse_args()

    config = DataConfig(data_root=args.data_root)
    train_loader, val_loader, test_loader = get_dataloaders(config, batch_size=2, num_workers=0)

    batch = next(iter(train_loader))
    images, masks = batch["image"], batch["mask"]
    print(f"image batch shape: {tuple(images.shape)}  (expect B,1,{config.patch_size})")
    print(f"mask batch shape:  {tuple(masks.shape)}")
    print(f"image value range: [{images.min().item():.3f}, {images.max().item():.3f}]  (expect ~[0,1])")
    print(f"mask unique values: {sorted(set(masks.unique().tolist()))}  (expect subset of [0.0, 1.0])")
    print(f"positive voxel fraction in this batch: {masks.mean().item():.4%}")

    # Overlay: middle slice of the first sample in the batch, image + mask contour
    img_np = images[0, 0].cpu().numpy()
    mask_np = masks[0, 0].cpu().numpy()
    mid = img_np.shape[0] // 2

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_np[mid], cmap="gray")
    axes[0].set_title("Image (mid slice)")
    axes[1].imshow(img_np[mid], cmap="gray")
    axes[1].imshow(np.ma.masked_where(mask_np[mid] == 0, mask_np[mid]), cmap="autumn", alpha=0.5)
    axes[1].set_title("Image + mask overlay")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)
    print(f"Saved visual sanity check to {args.out_png}")