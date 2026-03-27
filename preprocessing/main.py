"""
main.py — Focal adhesion preprocessing pipeline
=================================================
Preprocesses fluorescence time-lapse TIFFs of focal adhesions for downstream
classification in ilastik and subsequent lifetime tracking.

Pipeline
--------
1. Stack-level percentile normalisation (single pass — preserves temporal dynamics)
2. Per-frame:
   a. Optional Gaussian background subtraction
   b. Butterworth band-pass (reflect-padded FFT)
   c. Sato ridge enhancement
3. Stack-level Otsu threshold → binary mask
4. Per-frame morphological cleanup (remove small objects, closing, hole filling)
5. Temporal mask smoothing (majority vote)
6. Output: processed stack, mask stack, brightened stack for ilastik, QC CSV
"""

import os
import warnings
import numpy as np
import pandas as pd
import tifffile as tiff
from scipy.ndimage import gaussian_filter, binary_fill_holes, uniform_filter1d
from numpy.fft import fft2, ifft2, fftshift
from skimage.measure import label
from skimage.morphology import remove_small_objects, binary_closing, disk
from skimage.filters import sato, threshold_otsu
from tqdm import tqdm

__all__ = [
    "preprocess_fa_timelapse",
    "robust_percentile_normalize",
    "remove_background",
    "butterworth_bandpass",
    "apply_butterworth",
    "apply_sato_filter",
    "brighten_masked_regions_gray",
    "enhance_gray_contrast",
    "save_timeseries_as_tiffs",
]


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

def robust_percentile_normalize(frame, lo, hi):
    """Clip to [lo, hi] and scale to [0, 1]."""
    frame = np.clip(frame, lo, hi)
    return (frame - lo) / (hi - lo + 1e-6)


def remove_background(frame, sigma=20):
    """Subtract a Gaussian-blurred version of the frame."""
    bg = gaussian_filter(frame, sigma=sigma)
    fg = frame - bg
    np.maximum(fg, 0, out=fg)
    return fg


def butterworth_bandpass(shape, low, high, order=2):
    """
    Build a Butterworth band-pass filter in the frequency domain.

    Uses np.fft.fftfreq for correct handling of both even and odd image sizes.
    The previous np.arange(-n//2, n//2) silently dropped one frequency bin
    when a dimension was odd, causing a shape mismatch or subtle filter
    asymmetry.
    """
    rows, cols = shape
    # fftfreq gives frequencies in natural FFT order; fftshift centres them
    u = np.fft.fftshift(np.fft.fftfreq(rows)) * rows
    v = np.fft.fftshift(np.fft.fftfreq(cols)) * cols
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U ** 2 + V ** 2)

    low_pass = 1.0 / (1.0 + (D / high) ** (2 * order))
    high_pass = 1.0 / (1.0 + (low / (D + 1e-6)) ** (2 * order))
    return low_pass * high_pass


def apply_butterworth(frame, low=3, high=30, order=2, pad=50, H=None):
    """Reflect-pad, apply Butterworth band-pass in Fourier space, crop back."""
    padded = np.pad(frame, pad, mode="reflect")
    F = fftshift(fft2(padded))
    if H is None:
        H = butterworth_bandpass(padded.shape, low, high, order)
    filtered = np.real(ifft2(fftshift(F * H)))
    return filtered[pad:-pad, pad:-pad]


def apply_sato_filter(frame, sigmas=(1, 2, 3, 5), black_ridges=False):
    """
    Sato ridge (tubeness) enhancement.

    Sigmas are in pixels — scale to match the physical FA width at your
    image resolution. Default (1, 2, 3, 5) covers FAs from ~3 to ~15 px wide.
    """
    return sato(frame, sigmas=sigmas, black_ridges=black_ridges)


def brighten_masked_regions_gray(raw, mask, factor=1.3, offset=0.01,
                                  p_low=0.5, p_high=99.5, clip=True):
    """
    Brighten pixels inside the mask for visual QC.

    Uses percentile-based normalisation (not min/max) to be robust to
    hot pixels or dead-pixel outliers.
    """
    if raw.ndim != 3:
        raise ValueError(f"Expected (T,Y,X), got {raw.shape}")
    if mask.shape != raw.shape:
        raise ValueError(f"mask {mask.shape} != raw {raw.shape}")

    raw_f = raw.astype(np.float32)
    lo = np.percentile(raw_f, p_low)
    hi = np.percentile(raw_f, p_high)
    raw_norm = np.clip(raw_f, lo, hi)
    raw_norm = (raw_norm - lo) / (hi - lo + 1e-9)

    bright = raw_norm.copy()
    m = mask.astype(bool)
    bright[m] = bright[m] * factor + offset

    if clip:
        np.clip(bright, 0.0, 1.0, out=bright)
    return bright


def enhance_gray_contrast(gray, p_low=2, p_high=98):
    """Percentile contrast stretch -> uint8."""
    lo, hi = np.percentile(gray, (p_low, p_high))
    g = np.clip(gray, lo, hi)
    g = (g - lo) / (hi - lo + 1e-6)
    return (g * 255).astype(np.uint8)


def save_timeseries_as_tiffs(arr, out_dir, prefix, dtype=None):
    """Save each frame of a (T,Y,X) array as a separate TIFF."""
    os.makedirs(out_dir, exist_ok=True)
    if arr.ndim < 3:
        raise ValueError(f"Expected >=3D (T,Y,X). Got {arr.shape}")
    for t in range(arr.shape[0]):
        frame = arr[t]
        if dtype is not None:
            frame = frame.astype(dtype)
        tiff.imwrite(os.path.join(out_dir, f"{prefix}_t{t:04d}.tif"), frame)
    print(f"  {arr.shape[0]} frames -> {out_dir}/{prefix}_t*.tif")


# ─────────────────────────────────────────────────────────────────────────────
# Input validation
# ─────────────────────────────────────────────────────────────────────────────

def _validate_input(data):
    """Sanity checks on the loaded image data."""
    if not np.isfinite(data).all():
        n_bad = int((~np.isfinite(data)).sum())
        warnings.warn(
            f"Input contains {n_bad} non-finite values (NaN/inf); replacing with 0."
        )
        np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if data.max() == data.min():
        raise ValueError(
            "Input image has zero dynamic range (constant value). "
            "Check the acquisition or file path."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_fa_timelapse(
    input_tif,
    output_prefix,
    # Background subtraction
    sigma_background=20,            # None to skip
    # Butterworth band-pass
    butter_low=3,
    butter_high=30,
    butter_order=2,
    butter_pad=50,
    # Normalisation
    p_low=2,
    p_high=98,
    # Thresholding
    fallback_percentile=99.5,       # used only if Otsu fails
    # Morphology
    min_fa_size=100,
    sato_sigmas=(1, 2, 3, 5),      # widened to capture thicker / mature FAs
    sato_black_ridges=False,
    mask_closing_radius=2,
    fill_holes=True,
    temporal_smooth_frames=3,       # majority-vote smoothing; 1 = off
    # Output
    brighten_factor=1.3,
    brighten_offset=0.01,
    out_contrast_p_low=2,
    out_contrast_p_high=98,
    save_per_frame=True,
    per_frame_dir=None,
):
    """
    Full FA preprocessing pipeline.

    Returns
    -------
    dict with keys: 'processed', 'mask', 'brightened', 'qc' (DataFrame),
                    'threshold', 'stack_lo', 'stack_hi'
    """
    # ── Load & validate ────────────────────────────────────────────────────
    data = tiff.imread(input_tif)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    if data.ndim != 3:
        raise ValueError(f"Expected 2D or 3D (T,Y,X). Got {data.shape}")
    data = data.astype(np.float32)
    _validate_input(data)
    T, Y, X = data.shape
    print(f"Input : {input_tif}")
    print(f"Stack : {T} frames  |  {Y} x {X} px  |  {data.nbytes / 1e6:.0f} MB")

    # ── Stack-level normalisation ──────────────────────────────────────────
    stack_lo, stack_hi = np.percentile(data, (p_low, p_high))
    data_norm = robust_percentile_normalize(data, stack_lo, stack_hi)

    # ── Pre-compute Butterworth filter (constant shape) ────────────────────
    padded_shape = (Y + 2 * butter_pad, X + 2 * butter_pad)
    H_butter = butterworth_bandpass(padded_shape, butter_low, butter_high, butter_order)

    # ── Pass 1: Sato ridge responses ───────────────────────────────────────
    sato_stack = np.empty((T, Y, X), dtype=np.float32)
    for t in tqdm(range(T), desc="Ridge detection"):
        frame = data_norm[t]
        if sigma_background is not None:
            frame = remove_background(frame, sigma=sigma_background)
        bw = apply_butterworth(
            frame, low=butter_low, high=butter_high,
            order=butter_order, pad=butter_pad, H=H_butter,
        )
        bw = np.clip(bw, 0, None)
        sato_stack[t] = apply_sato_filter(
            bw, sigmas=sato_sigmas, black_ridges=sato_black_ridges,
        )

    # ── Stack-level threshold ──────────────────────────────────────────────
    try:
        thr = threshold_otsu(sato_stack)
    except Exception:
        thr = np.percentile(sato_stack, fallback_percentile)
    print(f"Threshold: {thr:.6f}  (Otsu on full stack)")

    # ── Pass 2: masking & morphological cleanup ────────────────────────────
    processed = np.zeros((T, Y, X), dtype=np.float32)
    mask = np.zeros((T, Y, X), dtype=np.uint8)
    qc_rows = []

    for t in tqdm(range(T), desc="Masking"):
        binary = sato_stack[t] >= thr
        labeled = label(binary)
        cleaned = remove_small_objects(labeled, min_size=min_fa_size) > 0

        if mask_closing_radius > 0:
            cleaned = binary_closing(cleaned, footprint=disk(mask_closing_radius))
        if fill_holes:
            cleaned = binary_fill_holes(cleaned)

        processed[t] = sato_stack[t] * cleaned
        mask[t] = cleaned.astype(np.uint8)

        # Per-frame QC
        _, n_fas = label(cleaned.astype(np.uint8))
        qc_rows.append({
            "frame": t,
            "n_fas": n_fas,
            "total_fa_area_px": int(cleaned.sum()),
            "fa_fraction": float(cleaned.sum()) / (Y * X),
            "mean_sato_in_fa": (
                float(sato_stack[t][cleaned].mean()) if cleaned.any() else 0.0
            ),
        })

    # Free the large Sato stack — no longer needed
    del sato_stack

    # ── Temporal smoothing ─────────────────────────────────────────────────
    if temporal_smooth_frames > 1:
        smooth = uniform_filter1d(
            mask.astype(np.float32), size=temporal_smooth_frames, axis=0,
        )
        mask = (smooth >= 0.5).astype(np.uint8)
        processed *= mask

    # ── Brightened output ──────────────────────────────────────────────────
    bright_gray = brighten_masked_regions_gray(
        data, mask, factor=brighten_factor, offset=brighten_offset,
    )
    bright_u8 = enhance_gray_contrast(
        bright_gray, p_low=out_contrast_p_low, p_high=out_contrast_p_high,
    )

    # ── Save ───────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)

    paths = {
        "processed":  f"{output_prefix}_processed.tif",
        "mask":       f"{output_prefix}_mask.tif",
        "brightened": f"{output_prefix}_brightened.tif",
        "qc_csv":    f"{output_prefix}_qc.csv",
    }

    tiff.imwrite(paths["processed"],  processed.astype(np.float32))
    tiff.imwrite(paths["mask"],       mask.astype(np.uint8))
    tiff.imwrite(paths["brightened"], bright_u8.astype(np.uint8))

    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(paths["qc_csv"], index=False)

    print("\nSaved:")
    for k, p in paths.items():
        print(f"  {k:12s} -> {p}")

    if save_per_frame:
        out_dir = per_frame_dir or f"{output_prefix}_frames"
        save_timeseries_as_tiffs(processed, out_dir, "processed", dtype=np.float32)
        save_timeseries_as_tiffs(mask, out_dir, "mask", dtype=np.uint8)
        save_timeseries_as_tiffs(bright_u8, out_dir, "brightened", dtype=np.uint8)

    return {
        "processed": processed,
        "mask": mask,
        "brightened": bright_u8,
        "qc": qc_df,
        "threshold": thr,
        "stack_lo": stack_lo,
        "stack_hi": stack_hi,
    }


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    preprocess_fa_timelapse(
        input_tif="/Users/walle/src/image_analysis_adrian_candles/preprocessing/ctrl/ctrl_2.tif",
        output_prefix="/Users/walle/src/image_analysis_adrian_candles/preprocessing/forILASTIC_CTRL_2/focal_adhesion",
        fallback_percentile=95.0,
        min_fa_size=50,
        brighten_factor=1.3,
        brighten_offset=0.01,
        save_per_frame=True,
    )
