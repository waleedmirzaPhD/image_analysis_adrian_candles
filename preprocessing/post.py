"""
post.py — Post-process ilastik probability maps into binary FA masks
=====================================================================
Takes the per-frame probability TIFFs exported by ilastik (Y, X, C) and
converts them into clean binary masks suitable for lifetime tracking.

Pipeline (per frame)
--------------------
1. Extract probability channel (e.g. channel 0 = FA)
2. Threshold (fixed float or global Otsu)
3. Binary closing (fill small internal holes — BEFORE dilation)
4. Dilation (expand mask boundaries to capture FA periphery)
5. Optional watershed split of merged blobs
6. Connected-component 8-connected size filter

Cross-frame
-----------
7. Temporal median smoothing (reduce single-frame flicker)
8. Re-label final masks for accurate summary statistics
9. Save per-frame masks + stack + QC CSV
"""

import numpy as np
import pandas as pd
import tifffile as tiff
from pathlib import Path

from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    label,
    median_filter,
)
from skimage.morphology import binary_closing, disk as sk_disk
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from tqdm import tqdm

__all__ = ["expand_probability_channel", "filter_by_component_size"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def filter_by_component_size(
    mask: np.ndarray,
    min_size_px: int = 0,
    max_size_px: int | None = None,
) -> np.ndarray:
    """Keep only 8-connected components whose area is within
    [min_size_px, max_size_px]."""
    if min_size_px <= 0 and max_size_px is None:
        return mask

    lab, n = label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask

    counts = np.bincount(lab.ravel())  # counts[0] = background
    keep = counts >= int(min_size_px)
    if max_size_px is not None:
        keep &= counts <= int(max_size_px)
    keep[0] = False
    return keep[lab]


def _probs_to_float01(a: np.ndarray) -> np.ndarray:
    """Convert ilastik probabilities to float32 in [0, 1]."""
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / np.iinfo(a.dtype).max
    return a.astype(np.float32)


def watershed_split(mask, min_distance=5):
    """
    Split merged FA blobs using marker-controlled watershed on the
    distance transform.

    Markers are placed at local maxima of the distance transform within
    each connected component, so each distinct "core" gets its own label.
    This prevents dilation-induced merges from fusing biologically
    distinct adhesions.

    Parameters
    ----------
    mask : 2D bool/uint8 array
    min_distance : int
        Minimum pixel distance between watershed seeds.  Increase to
        avoid over-splitting large FAs; decrease if small neighbouring
        FAs are still merged.

    Returns
    -------
    split_mask : 2D bool array
    """
    mask_bool = mask.astype(bool)
    if not mask_bool.any():
        return mask_bool

    dist = distance_transform_edt(mask_bool)
    coords = peak_local_max(dist, min_distance=min_distance, labels=mask_bool)
    if len(coords) == 0:
        return mask_bool

    markers = np.zeros_like(mask_bool, dtype=np.int32)
    for i, (y, x) in enumerate(coords, 1):
        markers[y, x] = i

    labels = watershed(-dist, markers, mask=mask_bool)
    return labels > 0


# ─────────────────────────────────────────────────────────────────────────────
# Main function
# ─────────────────────────────────────────────────────────────────────────────

def expand_probability_channel(
    # --- ilastik probabilities ---
    prob_folder=".",
    prob_pattern="*.tiff",
    channel_to_expand=0,

    # Thresholding: fixed float or "otsu" for automatic per-stack Otsu
    thr=0.7,

    # Morphological cleanup — closing BEFORE dilation prevents premature merging
    do_mask_cleanup=True,
    closing_radius_px=2,

    # Mask expansion (applied AFTER closing)
    grow_px=3,

    # Watershed splitting of merged blobs (after dilation)
    do_watershed=False,
    watershed_min_distance=5,

    # Connected-component size filtering
    min_fa_size_px=100,
    max_fa_size_px=None,

    # Temporal smoothing (median filter over N frames; 1 = off)
    temporal_smooth_frames=3,

    # Output
    save_mask=True,
    out_mask_subdir="expanded_prob0",
):
    """
    Post-process ilastik probability maps into binary FA masks.

    Key improvements over the original version
    -------------------------------------------
    * Morphological order fixed: close → dilate (not dilate → close).
      Closing first fills small internal holes without expanding the mask
      footprint, so neighbouring FAs are not prematurely merged by dilation.

    * Temporal median smoothing stabilises masks across frames, reducing
      single-frame false positives/negatives that would create spurious
      track births/deaths in the downstream tracker.

    * Optional watershed splitting breaks apart FA blobs that merged
      during dilation, preserving individual FA identity for tracking.

    * Per-frame QC CSV and accurate post-smoothing re-labelling ensure
      the summary statistics match what is actually written to disk.

    Returns
    -------
    dict with keys:
        'mask_stack'  (T, Y, X) uint8 0/255
        'threshold'   float
        'qc'          pandas DataFrame with per-frame FA count & area
    """
    prob_folder = Path(prob_folder)
    prob_files = sorted(prob_folder.glob(prob_pattern))
    if not prob_files:
        raise FileNotFoundError(
            f"No probability TIFFs matched: {prob_folder / prob_pattern}"
        )

    out_mask_dir = prob_folder / out_mask_subdir
    if save_mask:
        out_mask_dir.mkdir(parents=True, exist_ok=True)

    strel_grow = sk_disk(grow_px)
    strel_close = sk_disk(closing_radius_px)

    # ── Determine threshold ────────────────────────────────────────────────
    if thr == "otsu":
        print("Computing Otsu threshold from full probability stack ...")
        all_probs = []
        for p in prob_files:
            a = tiff.imread(p)
            probs = _probs_to_float01(a)
            all_probs.append(probs[:, :, channel_to_expand].ravel())
        thr = float(threshold_otsu(np.concatenate(all_probs)))
        del all_probs
        print(f"  Otsu threshold: {thr:.4f}")

    # ── Per-frame processing ───────────────────────────────────────────────
    all_masks_u8 = []

    for i, p in enumerate(tqdm(prob_files, desc="Post-processing frames")):
        a = tiff.imread(p)
        if a.ndim != 3 or a.shape[-1] < 1:
            raise ValueError(
                f"{p.name}: expected (Y, X, C) probabilities, got {a.shape}"
            )

        probs = _probs_to_float01(a)
        if channel_to_expand >= probs.shape[-1]:
            raise ValueError(
                f"{p.name}: channel_to_expand={channel_to_expand} out of range "
                f"(C={probs.shape[-1]})"
            )

        prob_ch = probs[:, :, channel_to_expand]

        # 1. Threshold
        mask = prob_ch >= thr

        # 2. Close FIRST — fill small internal holes without expanding outward
        if do_mask_cleanup:
            mask = binary_closing(mask, footprint=strel_close)

        # 3. THEN dilate — expand boundaries to capture FA periphery
        mask = binary_dilation(mask, structure=strel_grow)

        # 4. Optional watershed splitting of merged blobs
        if do_watershed:
            mask = watershed_split(mask, min_distance=watershed_min_distance)

        # 5. 8-connected component size filter
        mask_filtered = filter_by_component_size(
            mask.astype(bool),
            min_size_px=min_fa_size_px,
            max_size_px=max_fa_size_px,
        ).astype(np.uint8) * 255

        all_masks_u8.append(mask_filtered)

    # ── Temporal smoothing ─────────────────────────────────────────────────
    mask_stack = np.stack(all_masks_u8, axis=0)  # (T, Y, X)

    if temporal_smooth_frames > 1:
        print(f"Temporal median smoothing (window={temporal_smooth_frames}) ...")
        smoothed = median_filter(
            (mask_stack > 0).astype(np.float32),
            size=(temporal_smooth_frames, 1, 1),
        )
        mask_stack = (smoothed >= 0.5).astype(np.uint8) * 255

    # ── Re-label FINAL masks for accurate stats ────────────────────────────
    #    (stats are computed after temporal smoothing so they match what is
    #    actually saved to disk)
    T = mask_stack.shape[0]
    qc_rows = []
    total_fas = 0
    total_area_px = 0

    for i in range(T):
        m = mask_stack[i]
        lab, n = label(m, structure=np.ones((3, 3)))
        area = int((m > 0).sum())
        total_fas += n
        total_area_px += area

        areas_per_fa = np.bincount(lab.ravel())[1:] if n > 0 else np.array([])
        qc_rows.append({
            "frame": i,
            "n_fas": n,
            "total_fa_area_px": area,
            "mean_fa_area_px": float(areas_per_fa.mean()) if len(areas_per_fa) else 0.0,
            "max_fa_area_px": int(areas_per_fa.max()) if len(areas_per_fa) else 0,
        })

    qc_df = pd.DataFrame(qc_rows)

    # ── Save ───────────────────────────────────────────────────────────────
    if save_mask:
        for i in range(T):
            tiff.imwrite(out_mask_dir / f"mask_{i:04d}.tif", mask_stack[i])

        stack_path = out_mask_dir / "masks_stack.tif"
        tiff.imwrite(stack_path, mask_stack)

        qc_path = out_mask_dir / "qc_per_frame.csv"
        qc_df.to_csv(qc_path, index=False)

        print(f"\nSaved masks -> {out_mask_dir}")
        print(f"  Stack  : {stack_path}")
        print(f"  QC CSV : {qc_path}")

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\nSummary ({T} frames):")
    print(f"  Threshold used        : {thr:.4f}")
    print(f"  Total FA components   : {total_fas}")
    print(f"  Mean FAs / frame      : {total_fas / T:.1f}")
    print(f"  Mean FA area / frame  : {total_area_px / T:.0f} px")

    return {
        "mask_stack": mask_stack,
        "threshold": thr,
        "qc": qc_df,
    }


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    expand_probability_channel(
        prob_folder="forPOST_CTRL_1",
        prob_pattern="*.tiff",
        channel_to_expand=0,
        thr=0.7,
        grow_px=3,
        min_fa_size_px=100,
        max_fa_size_px=None,
        out_mask_subdir="forFAAS_CTRL_1",
    )
