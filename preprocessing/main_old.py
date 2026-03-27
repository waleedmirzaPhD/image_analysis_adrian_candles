import os
import numpy as np
import tifffile as tiff
from scipy.ndimage import gaussian_filter, binary_fill_holes
from numpy.fft import fft2, ifft2, fftshift
from skimage.measure import label
from skimage.morphology import remove_small_objects, binary_closing, disk
from skimage.filters import sato
from tqdm import tqdm


# -------------------------------------------------
# Robust percentile normalization
# -------------------------------------------------
def robust_percentile_normalize(frame, p_low=2, p_high=98):
    lo, hi = np.percentile(frame, (p_low, p_high))
    frame = np.clip(frame, lo, hi)
    return (frame - lo) / (hi - lo + 1e-6)


# -------------------------------------------------
# Background subtraction
# -------------------------------------------------
def remove_background(frame, sigma=20):
    background = gaussian_filter(frame, sigma=sigma)
    fg = frame - background
    fg[fg < 0] = 0
    return fg


# -------------------------------------------------
# Butterworth band-pass filter
# -------------------------------------------------
def butterworth_bandpass(shape, low, high, order=2):
    rows, cols = shape
    u = np.arange(-rows // 2, rows // 2)
    v = np.arange(-cols // 2, cols // 2)
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U**2 + V**2)

    low_pass = 1 / (1 + (D / high) ** (2 * order))
    high_pass = 1 / (1 + (low / (D + 1e-6)) ** (2 * order))
    return low_pass * high_pass


def apply_butterworth(frame, low=3, high=30, order=2):
    F = fftshift(fft2(frame))
    H = butterworth_bandpass(frame.shape, low, high, order)
    filtered = np.real(ifft2(fftshift(F * H)))
    return filtered


# -------------------------------------------------
# Sato filter (ridge / tubeness enhancement)
# -------------------------------------------------
def apply_sato_filter(frame, sigmas=(1, 2, 3), black_ridges=False):
    return sato(frame, sigmas=sigmas, black_ridges=black_ridges)


# -------------------------------------------------
# Brighten pixels inside mask (GRAYSCALE, 1-channel)
# -------------------------------------------------
def brighten_masked_regions_gray(raw, mask, factor=1.3, offset=0.01, clip=True):
    if raw.ndim != 3:
        raise ValueError(f"Expected raw to be (T,Y,X), got shape {raw.shape}")
    if mask.shape != raw.shape:
        raise ValueError(f"mask shape {mask.shape} must match raw shape {raw.shape}")

    raw = raw.astype(np.float32)
    raw_norm = raw - raw.min()
    raw_norm /= (raw.max() - raw.min() + 1e-9)

    bright = raw_norm.copy()
    m = mask.astype(bool)
    bright[m] = bright[m] * factor + offset

    if clip:
        np.clip(bright, 0.0, 1.0, out=bright)

    return bright


# -------------------------------------------------
# Contrast enhancement for single-channel
# -------------------------------------------------
def enhance_gray_contrast(gray, p_low=2, p_high=98):
    lo, hi = np.percentile(gray, (p_low, p_high))
    g = np.clip(gray, lo, hi)
    g = (g - lo) / (hi - lo + 1e-6)
    return (g * 255).astype(np.uint8)


# -------------------------------------------------
# Save time series as multiple TIFF files (one per frame)
# -------------------------------------------------
def save_timeseries_as_tiffs(arr, out_dir, prefix, dtype=None):
    """
    arr: (T,Y,X) or (T,Y,X,...) where last dims are also written as-is per file
    Writes: out_dir/prefix_t0000.tif, prefix_t0001.tif, ...
    """
    os.makedirs(out_dir, exist_ok=True)

    if arr.ndim < 3:
        raise ValueError(f"Expected at least 3D array (T,Y,X,...). Got {arr.shape}")

    T = arr.shape[0]
    for t in range(T):
        frame = arr[t]
        if dtype is not None:
            frame = frame.astype(dtype)
        fname = os.path.join(out_dir, f"{prefix}_t{t:04d}.tif")
        tiff.imwrite(fname, frame)
    print(f"Saved {T} files to: {out_dir} (prefix={prefix})")


# -------------------------------------------------
# Main preprocessing pipeline
# -------------------------------------------------
def preprocess_fa_timelapse(
    input_tif,
    output_prefix,
    sigma_background=20,
    butter_low=3,
    butter_high=30,
    butter_order=2,
    p_low=2,
    p_high=98,
    high_intensity_percentile=99.5,
    min_fa_size=100,
    sato_sigmas=(1, 2, 3),
    sato_black_ridges=False,
    mask_closing_radius=2,
    fill_holes=True,
    brighten_factor=1.3,
    brighten_offset=0.01,
    out_contrast_p_low=2,
    out_contrast_p_high=98,
    # NEW:
    save_per_frame=True,
    per_frame_dir=None,   # if None -> f"{output_prefix}_frames"
):
    data = tiff.imread(input_tif)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    if data.ndim != 3:
        raise ValueError(f"Expected input tif to be 2D or 3D (T,Y,X). Got shape: {data.shape}")

    data = data.astype(np.float32)
    T, Y, X = data.shape

    processed = np.zeros((T, Y, X), dtype=np.float32)
    mask = np.zeros((T, Y, X), dtype=np.uint8)

    for t in tqdm(range(T), desc="FA preprocessing"):
        frame = data[t]

        frame = robust_percentile_normalize(frame, p_low, p_high)
        fg = remove_background(frame, sigma=sigma_background)

        bw = apply_butterworth(fg, low=butter_low, high=butter_high, order=butter_order)
        bw_norm = robust_percentile_normalize(bw, p_low, p_high)

        sato_resp = apply_sato_filter(bw_norm, sigmas=sato_sigmas, black_ridges=sato_black_ridges)
        sato_norm = robust_percentile_normalize(sato_resp, p_low, p_high)

        thr = np.percentile(sato_norm, high_intensity_percentile)
        binary = sato_norm >= thr

        labeled = label(binary)
        cleaned = remove_small_objects(labeled, min_size=min_fa_size) > 0

        if mask_closing_radius > 0:
            cleaned = binary_closing(cleaned, footprint=disk(mask_closing_radius))

        if fill_holes:
            cleaned = binary_fill_holes(cleaned)

        processed[t] = sato_norm * cleaned
        mask[t] = cleaned.astype(np.uint8)

    # Brightened grayscale output
    bright_gray = brighten_masked_regions_gray(
        data, mask,
        factor=brighten_factor,
        offset=brighten_offset
    )
    bright_u8 = enhance_gray_contrast(bright_gray, p_low=out_contrast_p_low, p_high=out_contrast_p_high)

    # -------------------------------------------------
    # Save stacks (optional)
    # -------------------------------------------------
    proc_tif = f"{output_prefix}_processed.tif"
    mask_tif = f"{output_prefix}_mask.tif"
    bright_tif = f"{output_prefix}_brightened.tif"

    # Save as simple stacks (T,Y,X) to keep things straightforward
    tiff.imwrite(proc_tif, processed.astype(np.float32))
    tiff.imwrite(mask_tif, mask.astype(np.uint8))
    tiff.imwrite(bright_tif, bright_u8.astype(np.uint8))

    print("Saved stacks:")
    print(f"  {proc_tif}")
    print(f"  {mask_tif}")
    print(f"  {bright_tif}")

    # -------------------------------------------------
    # Save as multiple files (one per time point)
    # -------------------------------------------------
    if save_per_frame:
        out_dir = per_frame_dir or f"{output_prefix}_frames"
        save_timeseries_as_tiffs(processed, out_dir, f"{output_prefix}_processed", dtype=np.float32)
        save_timeseries_as_tiffs(mask, out_dir, f"{output_prefix}_mask", dtype=np.uint8)
        save_timeseries_as_tiffs(bright_u8, out_dir, f"{output_prefix}_brightened", dtype=np.uint8)


# -------------------------------------------------
# Run
# -------------------------------------------------
if __name__ == "__main__":
    preprocess_fa_timelapse(
        input_tif="/Users/walle/src/image_analysis_adrian_candles/preprocessing/bleb/bleb_4.tif",
        output_prefix="/Users/walle/src/image_analysis_adrian_candles/preprocessing/forILASTIC_BEB4/",
        high_intensity_percentile=95.0,
        min_fa_size=3,
        brighten_factor=1.3,
        brighten_offset=0.01,
        save_per_frame=True,
        per_frame_dir="."
    )

