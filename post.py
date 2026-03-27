import numpy as np
import tifffile as tiff
from pathlib import Path
import imageio.v2 as imageio

from scipy.ndimage import binary_dilation, label, shift as ndi_shift
from skimage.registration import phase_cross_correlation
from skimage.morphology import remove_small_objects, binary_closing, disk as sk_disk


def zero_border(img):

    h, w = img.shape[:2]
    k = max(1, w // 8)          # thickness in pixels (at least 1)

    img2 = np.array(img, copy=True)
    img2[:, :k]  = 0            # left 1/8
    img2[:, -k:] = 0            # right 1/8
    img2[:k, :]  = 0            # top 1/8 (optional, uses same k)
    img2[-k:, :] = 0            # bottom 1/8 (optional, uses same k)

    return img2

def filter_by_component_size(mask: np.ndarray, min_size_px: int = 0, max_size_px: int | None = None):
    """Keep only connected components whose area is within [min_size_px, max_size_px]."""
    if min_size_px <= 0 and (max_size_px is None):
        return mask

    lab, n = label(mask)  # 8-connectivity for 2D
    if n == 0:
        return mask

    counts = np.bincount(lab.ravel())  # counts[0] is background
    keep = counts >= int(min_size_px)
    if max_size_px is not None:
        keep &= counts <= int(max_size_px)

    keep[0] = False
    return keep[lab]


def _probs_to_float01(a: np.ndarray) -> np.ndarray:
    """Convert ilastik probabilities to float32 in [0,1]."""
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / np.iinfo(a.dtype).max
    return a.astype(np.float32)


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Convert base overlay image (png/tiff) to RGB uint8."""
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def expand_probability_channel_with_drift(
    # --- ilastik probabilities ---
    prob_folder="/Users/walle/src/image_analysis_adrian_candles/overlays_png",
    prob_pattern="img_00_Probabilities_*.tiff",

    # channel used to CREATE the overlay mask (e.g., focal adhesions)
    channel_to_expand=0,
    thr=0.7,
    grow_px=3,

    # connected-component filtering on the expanded mask
    min_fa_size_px=100,
    max_fa_size_px=None,

    # optional cleanup of the mask
    do_mask_cleanup=True,
    closing_radius_px=2,

    # --- drift correction ---
    # channel used to ESTIMATE drift (often more stable than FA channel; e.g., "cell/foreground")
    channel_for_registration=0,
    reg_thr=0.3,               # threshold on registration channel to build masks (set None to disable)
    upsample_factor=20,        # subpixel accuracy

    # --- output mask saving ---
    save_mask=True,
    out_mask_subdir="expanded_prob0",

    # --- base images to overlay onto ---
    overlay_folder="/Users/walle/src/image_analysis_adrian_candles/overlays_ch1_filter/",
    overlay_pattern="img_{i:03d}_overlay.png",

    # overlay rendering
    overlay_alpha=0.45,
    overlay_color=(255, 0, 0),     # RGB

    out_overlay_subdir="overlayed_expanded_prob0_tiff_sizefiltered_driftcorr",
):
    prob_folder = Path(prob_folder)
    prob_files = sorted(prob_folder.glob(prob_pattern))
    if not prob_files:
        raise FileNotFoundError(f"No probability TIFFs matched: {prob_folder/prob_pattern}")

    overlay_folder = Path(overlay_folder)

    out_mask_dir = prob_folder / out_mask_subdir
    out_overlay_dir = prob_folder / out_overlay_subdir
    if save_mask:
        out_mask_dir.mkdir(parents=True, exist_ok=True)
    out_overlay_dir.mkdir(parents=True, exist_ok=True)

    # structuring element for dilation
    strel = sk_disk(grow_px)

    # reference for registration (set at i=0)
    ref_reg_img = None
    ref_reg_mask = None
    all_masks_u8 = []  # <-- add this before the for-loop

    for i, p in enumerate(prob_files):
    
        # ---- load probabilities TIFF: expected (Y, X, C) ----
        a = tiff.imread(p)
        if a.ndim != 3 or a.shape[-1] < 1:
            raise ValueError(f"{p.name}: expected (Y,X,C) probabilities, got {a.shape}")

        probs = _probs_to_float01(a)
        if channel_to_expand >= probs.shape[-1] or channel_for_registration >= probs.shape[-1]:
            raise ValueError(
                f"{p.name}: channel index out of range. "
                f"Got C={probs.shape[-1]}, channel_to_expand={channel_to_expand}, "
                f"channel_for_registration={channel_for_registration}"
            )

        # ---- build mask from the chosen channel (e.g. FA channel) ----
        prob_expand = probs[:, :, channel_to_expand]
        mask_before = prob_expand >= thr
        mask_after = binary_dilation(mask_before, structure=strel)

        if do_mask_cleanup:
            mask_after = binary_closing(mask_after, footprint=sk_disk(closing_radius_px))
            mask_after = remove_small_objects(mask_after, min_size=max(1, int(min_fa_size_px // 2)))

        mask_filtered = filter_by_component_size(
            mask_after,
            min_size_px=min_fa_size_px,
            max_size_px=max_fa_size_px,
        ).astype(bool)

        # ---- build registration image from channel_for_registration ----
        reg_img = probs[:, :, channel_for_registration]

        # ---- compute drift relative to first valid frame ----
        if ref_reg_img is None:
            print("here")
            ref_reg_img = zero_border(reg_img)
            shift_yx = (0.0, 0.0)
        else:
            reg_img_z = zero_border(reg_img)
            # shift_yx, error, _ = phase_cross_correlation(
            #     ref_reg_img,
            #     reg_img_z,
            # )

            shift_yx, error, _ = phase_cross_correlation(
                ref_reg_img,
                reg_img_z,
                upsample_factor=upsample_factor,
                overlap_ratio=0.3,
                normalization="phase",
            )
            shift_yx = (0.0, 0.0)
            # ---- shift the mask into the reference frame ----
            mask_filtered = ndi_shift(
                mask_filtered.astype(np.uint8),
                shift=shift_yx,   # (y, x)
                order=0,          # IMPORTANT for binary masks
                mode="constant",
                cval=0,
            ).astype(bool)


            # ---- save per-frame mask into out_mask_subdir ----

            out_path = out_mask_dir / f"mask_{i:03d}.tif"
            tiff.imwrite(out_path, (mask_filtered.astype(np.uint8) * 255))

            # ---- collect for one big TIFF stack ----
            all_masks_u8.append(mask_filtered.astype(np.uint8) * 255)
     

    # ---- after the loop: write one multi-page TIFF ----
    print(out_mask_dir)
    stack_path = out_mask_dir / "masks_stack.tif"
    tiff.imwrite(stack_path, np.stack(all_masks_u8, axis=0))  # (T, Y, X

# ---- run ----
expand_probability_channel_with_drift(
    prob_folder="/Users/walle/src/image_analysis_adrian_candles/overlays_ch1_filter/",
    prob_pattern="img_0_Probabilities_*.tiff",
    channel_to_expand=0,            # the class you want to visualize (e.g. adhesions)
    thr=0.7,
    grow_px=3,
    min_fa_size_px=100,
    max_fa_size_px=None,

    channel_for_registration=0,     # ideally a stable class (often "cell/foreground")
    reg_thr=0.3,                    # mask for registration; set None to disable
    upsample_factor=20,

    out_mask_subdir="expanded_prob0_driftcorr",
    overlay_folder="/Users/walle/src/image_analysis_adrian_candles/overlays_ch1_filter/",
    overlay_pattern="img_{i:03d}_overlay.png",
    out_overlay_subdir="overlayed_expanded_prob0_sizefiltered_driftcorr",
    overlay_alpha=0.45,
    overlay_color=(255, 0, 0),
)
