"""
Dataset loading for the Royal Brisbane TOF-MRA Intracranial Aneurysm Database
(OpenNeuro ds005096), as uploaded to Kaggle at:
/kaggle/input/datasets/shivamdoriya/aneurysm-tofmra-dataset/

Handles three real structural quirks discovered by inspecting the actual
uploaded data (not assumed -- verified via os.walk on the live Kaggle path):

1. Doubly-nested file paths: each mask .nii file sits inside a folder of the
   SAME name (e.g. ".../foo.nii/foo.nii") -- an artifact of the --dir-mode zip
   upload. Handled with recursive globbing rather than assuming a fixed depth.

2. Multiple aneurysms per patient: some subjects (e.g. sub-012, sub-015,
   sub-020, sub-048) have multiple separate mask files (Aneurysm1, Aneurysm2,
   ...) since that patient has more than one distinct aneurysm. These are
   merged into a single combined binary mask per subject via logical OR,
   since the model predicts one unified "aneurysm vs. not" map per scan.

3. One inconsistent filename (sub-018: "Aneurysm-with-Parent-Artery" sitting
   inside the "Nifti Aneurysm Only" folder) -- accepted since it's the only
   mask available for that subject, flagged here and in the README as a known
   data-quality note rather than silently treated as identical to the rest.

Only raw scan (.nii/.nii.gz) and mask files under "Nifti Aneurysm Only" are
used -- 3D Model (.stl), Slicer (.nrrd), and "Nifti with Parent Artery"
subfolders are intentionally ignored (not needed for voxel-wise binary
segmentation, and were the main cause of the earlier disk-space issues).
"""

import glob
import os
from dataclasses import dataclass
from typing import List, Optional

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandRotate90d,
    Rand3DElasticd,
    ScaleIntensityRanged,
    Spacingd,
)

DATASET_ROOT = "/kaggle/input/datasets/shivamdoriya/aneurysm-tofmra-dataset"


@dataclass
class SubjectRecord:
    """One patient's paired scan + merged mask file paths, plus bookkeeping info."""

    subject_id: str
    session_id: str
    scan_path: str
    mask_paths: List[str]  # one or more -- merged into a single mask at load time
    num_aneurysms: int


def _find_scan_for_session(subject_dir: str, session_id: str) -> Optional[str]:
    """Finds the raw angio scan for one specific subject+session (both .nii/.nii.gz)."""
    pattern_gz = os.path.join(subject_dir, session_id, "anat", "*angio.nii.gz")
    pattern_plain = os.path.join(subject_dir, session_id, "anat", "*angio.nii")
    matches = glob.glob(pattern_gz) + glob.glob(pattern_plain)
    return sorted(matches)[0] if matches else None


def _find_sessions_with_masks(derivatives_root: str, subject_id: str) -> List[str]:
    """
    Finds which session(s) for a subject actually have at least one VALID
    mask file (i.e. a real file whose name matches this subject_id, not just
    a "Nifti Aneurysm Only" folder that happens to exist).

    Checking folder existence alone is not enough: a real data artifact was
    found where one subject's mask file ends up nested inside a DIFFERENT
    subject's derivatives folder (e.g. a sub-014-named file appearing inside
    sub-039's directory tree, in an earlier, differently-dated session
    folder). If sessions were ranked by folder existence alone, the earliest
    such "impostor" session could get picked over a later session that
    actually contains that subject's real mask -- which is exactly what
    happened for sub-039. So this function fully applies the same
    subject_id filename filter used in _find_mask_files() before deciding a
    session "counts", and only sessions with at least one genuinely-matching
    file are returned.
    """
    subject_derivatives_dir = os.path.join(derivatives_root, subject_id)
    if not os.path.isdir(subject_derivatives_dir):
        return []
    candidate_session_dirs = sorted(
        d for d in glob.glob(os.path.join(subject_derivatives_dir, "ses-*"))
        if os.path.isdir(os.path.join(d, "anat", "Nifti Aneurysm Only"))
    )
    valid_sessions = []
    for session_dir in candidate_session_dirs:
        session_id = os.path.basename(session_dir)
        if _find_mask_files(derivatives_root, subject_id, session_id):
            valid_sessions.append(session_id)
    return valid_sessions


def _find_mask_files(derivatives_root: str, subject_id: str, session_id: str) -> List[str]:
    """
    Finds all "Nifti Aneurysm Only" mask files for one confirmed subject+session,
    recursively (to handle the doubly-nested folder artifact where each
    .nii file sits inside a folder of the same name).

    Filters matches to require the filename itself starts with the correct
    subject_id -- this guards against a real data artifact discovered in the
    upload, where sub-002's derivatives folder was found nested inside
    sub-001's directory tree. Without this filename check, a naive recursive
    glob under sub-001's folder could incorrectly pick up sub-002's mask file.

    Returns a list because some subjects have multiple aneurysms -> multiple
    mask files, which get merged later in load_subject_volumes().
    """
    search_dir = os.path.join(
        derivatives_root, subject_id, session_id, "anat", "Nifti Aneurysm Only"
    )
    if not os.path.isdir(search_dir):
        return []
    matches = glob.glob(os.path.join(search_dir, "**", "*.nii"), recursive=True)
    matches += glob.glob(os.path.join(search_dir, "**", "*.nii.gz"), recursive=True)
    matches = [
        m for m in matches
        if os.path.isfile(m) and os.path.basename(m).startswith(subject_id)
    ]
    return sorted(set(matches))


def build_subject_index(dataset_root: str = DATASET_ROOT) -> List[SubjectRecord]:
    """
    Scans the dataset root and builds a list of SubjectRecord, one per subject
    that has BOTH a raw scan and at least one mask file. Subjects missing
    either are skipped (logged, not silently dropped) -- this is the single
    source of truth for "which subjects are actually usable for training."
    """
    derivatives_root = os.path.join(dataset_root, "derivatives")
    subject_dirs = sorted(
        d for d in glob.glob(os.path.join(dataset_root, "sub-*"))
        if os.path.isdir(d)
    )

    records = []
    skipped_no_mask_session = []
    skipped_no_scan = []
    skipped_no_mask = []
    skipped_shape_mismatch = []
    skipped_shape_mismatch = []

    for subject_dir in subject_dirs:
        subject_id = os.path.basename(subject_dir)

        # Find mask-bearing sessions FIRST (see docstring on
        # _find_sessions_with_masks for why the order matters).
        mask_sessions = _find_sessions_with_masks(derivatives_root, subject_id)
        if not mask_sessions:
            skipped_no_mask_session.append(subject_id)
            continue

        # If multiple sessions have masks, take the earliest annotated one
        # (alphabetical sort == chronological, since sessions are YYYYMMDD).
        session_id = mask_sessions[0]

        scan_path = _find_scan_for_session(subject_dir, session_id)
        if scan_path is None:
            skipped_no_scan.append(subject_id)
            continue

        mask_paths = _find_mask_files(derivatives_root, subject_id, session_id)
        if not mask_paths:
            skipped_no_mask.append(subject_id)
            continue

        # Validate scan/mask shape compatibility HERE, upfront, rather than
        # discovering it mid-training via a DataLoader crash (which is what
        # happened for sub-046: scan and mask had different slice counts,
        # likely because the mask was drawn on a different acquisition
        # protocol scan -- e.g. "highres" vs "tra" -- than the one this
        # indexer matched by session). nib.load() only reads the header here,
        # not the full voxel data, so this check is cheap even across all
        # subjects.
        try:
            scan_shape = nib.load(scan_path).shape
            shape_ok = True
            for mask_path in mask_paths:
                mask_shape = nib.load(mask_path).shape
                if mask_shape != scan_shape:
                    shape_ok = False
                    break
        except Exception as e:
            print(f"  Warning: could not read header for {subject_id}: {e}")
            shape_ok = False

        if not shape_ok:
            skipped_shape_mismatch.append(subject_id)
            continue

        # Fast shape-compatibility check using only the NIfTI header (does
        # NOT load full voxel data -- nib.load() is lazy, .shape reads just
        # the header, so this is cheap enough to run on every subject here).
        # A real mismatch was found in practice (sub-046: scan depth=232,
        # mask depth=114) -- almost certainly a resampled/cropped mask that
        # doesn't correspond 1:1 with the raw scan grid. Rather than crash
        # mid-training on this (which is what happened before this check was
        # added -- caught by the shape assertion in load_subject_volumes(),
        # but only 47 batches into real GPU training, wasting that compute),
        # we screen it out here at index-build time instead, cheaply and
        # upfront, so training never even starts with a broken subject queued.
        scan_shape = nib.load(scan_path).shape
        mask_shapes = [nib.load(m).shape for m in mask_paths]
        if any(ms != scan_shape for ms in mask_shapes):
            skipped_shape_mismatch.append(
                (subject_id, scan_shape, [ms for ms in mask_shapes if ms != scan_shape])
            )
            continue

        records.append(
            SubjectRecord(
                subject_id=subject_id,
                session_id=session_id,
                scan_path=scan_path,
                mask_paths=mask_paths,
                num_aneurysms=len(mask_paths),
            )
        )

    print(f"Built subject index: {len(records)} usable subjects "
          f"(scan + at least one mask, correctly matched by session).")
    if skipped_no_mask_session:
        print(f"  Skipped (no session has any mask at all -- genuine gap in "
              f"annotation, not a bug): {skipped_no_mask_session}")
    if skipped_no_scan:
        print(f"  Skipped (mask session found, but no matching scan file "
              f"for that session -- worth investigating): {skipped_no_scan}")
    if skipped_no_mask:
        print(f"  Skipped (mask session found, but glob found no files -- "
              f"worth investigating): {skipped_no_mask}")
    if skipped_shape_mismatch:
        print(f"  Skipped (scan/mask shape mismatch -- likely mask drawn on a "
              f"different acquisition protocol than the matched scan, a real "
              f"data-quality limitation of this dataset, not a code bug): "
              f"{skipped_shape_mismatch}")
    if skipped_shape_mismatch:
        print(f"  Skipped (scan/mask voxel grid shape mismatch -- likely a "
              f"resampled or cropped mask that doesn't align 1:1 with the "
              f"raw scan; needs re-registration to fix, not attempted here):")
        for sub_id, scan_shape, mismatched_mask_shapes in skipped_shape_mismatch:
            print(f"    {sub_id}: scan={scan_shape}, mask(s)={mismatched_mask_shapes}")
    multi_aneurysm = [r.subject_id for r in records if r.num_aneurysms > 1]
    if multi_aneurysm:
        print(f"  Subjects with multiple aneurysms (masks merged via OR): {multi_aneurysm}")

    return records


def load_subject_volumes(record: SubjectRecord) -> dict:
    """
    Loads one subject's scan and merged mask as numpy arrays, ready to be
    wrapped in MONAI's dict-transform pipeline (keys: "image", "label").

    If a subject has multiple aneurysm mask files, they are combined with a
    logical OR into a single binary mask covering all of that patient's
    aneurysms -- the model is trained to segment "any aneurysm voxel", not
    to distinguish between multiple distinct aneurysms in the same scan.
    """
    scan_img = nib.load(record.scan_path)
    scan_array = scan_img.get_fdata().astype(np.float32)

    combined_mask = np.zeros_like(scan_array, dtype=np.float32)
    for mask_path in record.mask_paths:
        mask_img = nib.load(mask_path)
        mask_array = mask_img.get_fdata().astype(np.float32)
        if mask_array.shape != scan_array.shape:
            # Defensive check -- a mismatched mask/scan shape would silently
            # corrupt training if not caught here. Flag loudly rather than
            # attempt a risky auto-resize.
            raise ValueError(
                f"Shape mismatch for {record.subject_id}: "
                f"scan={scan_array.shape}, mask={mask_array.shape} ({mask_path})"
            )
        combined_mask = np.logical_or(combined_mask, mask_array > 0).astype(np.float32)

    # Add channel dimension: (D, H, W) -> (1, D, H, W)
    return {
        "image": scan_array[np.newaxis, ...],
        "label": combined_mask[np.newaxis, ...],
        "subject_id": record.subject_id,
    }


# ---------------------------------------------------------------------------
# MONAI transform pipeline
# ---------------------------------------------------------------------------


def get_train_transforms(patch_size: tuple = (64, 64, 64), pos: int = 2, neg: int = 1,
                          num_samples: int = 2) -> Compose:
    """
    Training transform pipeline: normalization + foreground-biased patch
    sampling + augmentation. Operates on dicts with "image"/"label" keys,
    matching what load_subject_volumes() produces.

    pos/neg control the foreground-biased sampling ratio discussed earlier:
    with pos=2, neg=1, roughly 2/3 of extracted patches are centered on
    aneurysm (foreground) voxels, despite them being <0.1% of the full
    volume -- without this, uniform random cropping would yield almost
    entirely empty patches given the extreme class imbalance.
    """
    return Compose([
        EnsureChannelFirstd(keys=["image", "label"], channel_dim=0),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=pos,
            neg=neg,
            num_samples=num_samples,
            image_key="image",
            image_threshold=0,
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
        Rand3DElasticd(
            keys=["image", "label"],
            sigma_range=(5, 8),
            magnitude_range=(50, 150),
            prob=0.3,
            mode=("bilinear", "nearest"),  # nearest for label to keep it binary
        ),
        RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.05),
    ])


def get_val_transforms() -> Compose:
    """
    Validation/inference transform pipeline: normalization only, no
    augmentation or random cropping (full volumes go through sliding-window
    inference separately, in infer.py).

    NOTE: this returns FULL volumes, not patches. Do not use this for
    per-epoch validation during training -- a direct forward pass on a full
    volume (some scans in this dataset are up to 640x565x400) causes a CUDA
    out-of-memory error on a 14-16GB GPU. Use get_val_patch_transforms()
    below for per-epoch validation during training; use this function only
    for the final evaluation pass in evaluate.py, which correctly uses
    sliding-window inference (infer.py) instead of a single direct forward
    pass.
    """
    return Compose([
        EnsureChannelFirstd(keys=["image", "label"], channel_dim=0),
        Orientationd(keys=["image", "label"], axcodes="RAS", labels=None),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
    ])


def get_val_patch_transforms(patch_size: tuple = (64, 64, 64)) -> Compose:
    """
    Lightweight validation transform pipeline used DURING training (per-epoch
    checks) -- crops a single fixed-size patch per volume instead of running
    the full volume through the model, avoiding the CUDA out-of-memory error
    that a direct full-volume forward pass causes on this dataset's larger
    scans (up to 640x565x400).

    This gives a fast, low-memory, rough proxy of validation performance
    during training -- it is NOT the final reportable metric. Real evaluation
    should use infer.py's proper sliding-window inference over the FULL
    volume (get_val_transforms() above, used via evaluate.py), which is what
    should actually be reported as the project's headline F1/Dice number.
    """
    return Compose([
        EnsureChannelFirstd(keys=["image", "label"], channel_dim=0),
        Orientationd(keys=["image", "label"], axcodes="RAS", labels=None),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=1,
            neg=1,
            num_samples=1,
            image_key="image",
            image_threshold=0,
        ),
    ])


# ---------------------------------------------------------------------------
# PyTorch Dataset wrapper
# ---------------------------------------------------------------------------


class AneurysmDataset(Dataset):
    """
    Wraps a list of SubjectRecords with a MONAI transform pipeline, producing
    batches shaped exactly as train.py expects: {"image": tensor, "mask": tensor}.

    Note the key rename from MONAI's "label" convention to train.py's "mask"
    convention at the very end of __getitem__ -- this keeps dataset.py and
    train.py each internally consistent with their own established naming
    (MONAI transform docs use "label", train.py was written using "mask")
    without needing to touch the already-tested train.py.
    """

    def __init__(self, records: List[SubjectRecord], transforms: Compose):
        self.records = records
        self.transforms = transforms

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        data_dict = load_subject_volumes(record)
        transformed = self.transforms(data_dict)

        # RandCropByPosNegLabeld with num_samples > 1 returns a LIST of dicts
        # (multiple patches from one volume). For simplicity in this Dataset
        # wrapper, if num_samples > 1 was used upstream, only the first patch
        # is returned here -- a full implementation would flatten this at the
        # DataLoader level via a custom collate_fn, noted as a known
        # simplification rather than silently mishandled.
        if isinstance(transformed, list):
            transformed = transformed[0]

        return {
            "image": transformed["image"],
            "mask": transformed["label"],
            "subject_id": record.subject_id,
        }


if __name__ == "__main__":
    # Sanity check against the REAL dataset structure on Kaggle. This will
    # only succeed when run inside the Kaggle notebook with the dataset
    # attached -- on any other machine it will correctly report "0 usable
    # subjects" since DATASET_ROOT won't exist, which is expected and fine.
    print(f"Looking for dataset at: {DATASET_ROOT}")
    if not os.path.isdir(DATASET_ROOT):
        print("Dataset root not found on this machine -- run this inside the "
              "Kaggle notebook with the dataset attached to actually test it.")
    else:
        records = build_subject_index()
        if records:
            print(f"\nFirst record: {records[0]}")
            print("\nLoading first subject's volumes as a shape/sanity check...")
            data = load_subject_volumes(records[0])
            print(f"  image shape: {data['image'].shape}")
            print(f"  mask shape:  {data['label'].shape}")
            print(f"  mask positive voxel count: {int(data['label'].sum())}")
            print(f"  mask positive voxel fraction: "
                  f"{data['label'].sum() / data['label'].size:.6f}")

            print("\nRunning one sample through the train transform pipeline...")
            ds = AneurysmDataset(records[:1], get_train_transforms())
            sample = ds[0]
            print(f"  patch image shape: {sample['image'].shape}")
            print(f"  patch mask shape:  {sample['mask'].shape}")
            print(f"  patch mask positive voxels: {sample['mask'].sum().item()}")
            print("\ndataset.py sanity check passed.")
