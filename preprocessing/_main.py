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
    """
    Enhances ridge-like structures (e.g., focal adhesions).
    frame should be float and preferably normalized-ish.
    """
    return sato(frame, sigmas=sigmas, black_ridges=black_ridges)


# -------------------------------------------------
# Overlay mask on raw image (WHITE MASK)
# -------------------------------------------------
def overlay_mask_on_input(raw, mask, alpha=0.5, color=(1, 1, 1)):
    T, Y, X = raw.shape
    overlay = np.zeros((T, Y, X, 3), dtype=np.float32)

    raw_norm = raw - raw.min()
    raw_norm /= (raw_norm.max() + 1e-9)

    for t in range(T):
        frame = raw_norm[t]
        m = mask[t].astype(bool)

        rgb = np.stack([frame] * 3, axis=-1)

        color_layer = np.zeros_like(rgb)
        color_layer[..., 0] = color[0]
        color_layer[..., 1] = color[1]
        color_layer[..., 2] = color[2]

        rgb[m] = (1 - alpha) * rgb[m] + alpha * color_layer[m]
        overlay[t] = rgb

    return overlay  # float for post-processing


# -------------------------------------------------
# Improve brightness / contrast of RGB overlay
# -------------------------------------------------
def enhance_rgb_contrast(rgb, p_low=2, p_high=98):
    """
    rgb: (T,Y,X,3) float [0,1]
    returns: uint8 RGB with improved contrast
    """
    out = np.zeros_like(rgb)

    for c in range(3):
        lo, hi = np.percentile(rgb[..., c], (p_low, p_high))
        channel = np.clip(rgb[..., c], lo, hi)
        out[..., c] = (channel - lo) / (hi - lo + 1e-6)

    return (out * 255).astype(np.uint8)


# -------------------------------------------------
# Main preprocessing + overlay pipeline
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
    fill_holes=True
):
    data = tiff.imread(input_tif).astype(np.float32)

    if data.ndim == 2:
        data = data[np.newaxis, ...]

    T, Y, X = data.shape

    processed = np.zeros((T, Y, X), dtype=np.float32)
    mask = np.zeros((T, Y, X), dtype=np.uint8)

    for t in tqdm(range(T), desc="FA preprocessing"):
        frame = data[t]

        # Normalize raw frame robustly
        frame = robust_percentile_normalize(frame, p_low, p_high)

        # Background subtraction
        fg = remove_background(frame, sigma=sigma_background)

        # Butterworth band-pass
        bw = apply_butterworth(
            fg,
            low=butter_low,
            high=butter_high,
            order=butter_order
        )
        bw_norm = robust_percentile_normalize(bw, p_low, p_high)

        # ✅ Sato ridge enhancement
        sato_resp = apply_sato_filter(
            bw_norm,
            sigmas=sato_sigmas,
            black_ridges=sato_black_ridges
        )
        sato_norm = robust_percentile_normalize(sato_resp, p_low, p_high)

        # Threshold
        thr = np.percentile(sato_norm, high_intensity_percentile)
        binary = sato_norm >= thr

        # Label + remove small objects
        labeled = label(binary)
        cleaned = remove_small_objects(labeled, min_size=min_fa_size) > 0

        # ✅ Morphological closing (connect gaps / smooth edges)
        if mask_closing_radius > 0:
            cleaned = binary_closing(cleaned, footprint=disk(mask_closing_radius))

        # ✅ Fill holes inside adhesions
        if fill_holes:
            cleaned = binary_fill_holes(cleaned)

        # Save processed + mask
        processed[t] = sato_norm * cleaned
        mask[t] = cleaned.astype(np.uint8)

    # -------------------------------------------------
    # Save outputs
    # -------------------------------------------------
    proc_tif = f"{output_prefix}_processed.tif"
    mask_tif = f"{output_prefix}_mask.tif"
    overlay_tif = f"{output_prefix}_overlay.tif"

    tiff.imwrite(proc_tif, processed, imagej=True)
    tiff.imwrite(mask_tif, mask, imagej=True)

    # Overlay + contrast enhancement
    overlay_float = overlay_mask_on_input(data, mask, alpha=0.5, color=(1, 1, 1))
    overlay_uint8 = enhance_rgb_contrast(overlay_float, p_low=2, p_high=98)

    tiff.imwrite(
        overlay_tif,
        overlay_uint8,
        photometric="rgb",
        imagej=True
    )

    print("Saved:")
    print(f"  {proc_tif}")
    print(f"  {mask_tif}")
    print(f"  {overlay_tif}")


# -------------------------------------------------
# Run
# -------------------------------------------------
if __name__ == "__main__":
    preprocess_fa_timelapse(
        input_tif="CTRL4.tif",
        output_prefix="focal_adhesion",
        sigma_background=20,
        butter_low=3,
        butter_high=30,
        butter_order=2,
        p_low=2,
        p_high=98,
        high_intensity_percentile=96,
        min_fa_size=5,
        sato_sigmas=(1, 2, 3),
        sato_black_ridges=False,
        mask_closing_radius=2,
        fill_holes=True
    )
