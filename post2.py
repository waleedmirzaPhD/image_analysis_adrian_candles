import numpy as np
import tifffile as tiff
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.registration import phase_cross_correlation
from scipy.ndimage import shift as ndi_shift


def probs_to_float01(a: np.ndarray) -> np.ndarray:
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / np.iinfo(a.dtype).max
    return a.astype(np.float32)


def show_drift_two_files_from_folder(
    prob_folder: str,
    prob_pattern: str,
    channel_for_registration: int = 0,  # choose stable class
    reg_thr: float | None = 0.3,        # set None to disable masks
    upsample_factor: int = 20,
):
    prob_folder = Path(prob_folder)
    files = sorted(prob_folder.glob(prob_pattern))
    if len(files) != 2:
        raise ValueError(f"Expected exactly 2 files, found {len(files)}:\n" +
                         "\n".join(str(f) for f in files))

    ref_path, mov_path = files[0], files[1]
    print("Reference:", ref_path.name)
    print("Moving:   ", mov_path.name)

    ref = probs_to_float01(tiff.imread(ref_path))
    mov = probs_to_float01(tiff.imread(mov_path))

    if ref.ndim != 3 or mov.ndim != 3:
        raise ValueError(f"Expected (Y,X,C) for both. Got ref {ref.shape}, mov {mov.shape}")
    if ref.shape != mov.shape:
        raise ValueError(f"Shape mismatch: ref {ref.shape} vs mov {mov.shape}")

    C = ref.shape[-1]
    if channel_for_registration >= C:
        raise ValueError(f"channel_for_registration={channel_for_registration} out of range for C={C}")

    ref_reg = ref[:, :, channel_for_registration]
    mov_reg = mov[:, :, channel_for_registration]

    ref_mask = (ref_reg >= reg_thr) if reg_thr is not None else None
    mov_mask = (mov_reg >= reg_thr) if reg_thr is not None else None

    shift_yx, error, _ = phase_cross_correlation(
        ref_reg, mov_reg,
        upsample_factor=upsample_factor,
        reference_mask=ref_mask,
        moving_mask=mov_mask,
        overlap_ratio=0.3,
        normalization="phase",
    )

    mov_reg_corr = ndi_shift(mov_reg, shift=shift_yx, order=1, mode="constant", cval=0.0)

    diff_before = np.abs(ref_reg - mov_reg)
    diff_after  = np.abs(ref_reg - mov_reg_corr)

    vmin = float(min(ref_reg.min(), mov_reg.min(), mov_reg_corr.min()))
    vmax = float(max(ref_reg.max(), mov_reg.max(), mov_reg_corr.max()))

    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    ax[0, 0].imshow(ref_reg, vmin=vmin, vmax=vmax); ax[0, 0].set_title("Reference (file 0)")
    ax[0, 1].imshow(mov_reg, vmin=vmin, vmax=vmax); ax[0, 1].set_title("Moving BEFORE (file 1)")
    ax[0, 2].imshow(mov_reg_corr, vmin=vmin, vmax=vmax); ax[0, 2].set_title("Moving AFTER")

    ax[1, 0].imshow(diff_before); ax[1, 0].set_title("|ref - mov| BEFORE")
    ax[1, 1].imshow(diff_after);  ax[1, 1].set_title("|ref - mov| AFTER")
    ax[1, 2].axis("off")

    for a in ax.ravel():
        a.axis("off")

    fig.suptitle(f"Estimated shift (y,x) = {shift_yx}, error={error:.4g}", y=0.98)
    plt.tight_layout()
    plt.show()

    return shift_yx, (ref_path, mov_path)


# ---- run with your paths ----
shift_yx, (ref_path, mov_path) = show_drift_two_files_from_folder(
    prob_folder="/Users/walle/src/image_analysis_adrian_candles/overlays_png",
    prob_pattern="img_00_Probabilities_*.tiff",
    channel_for_registration=0,  # change if this is background
    reg_thr=0.3,                 # set None to disable masks
    upsample_factor=20,
)
print("Shift (y,x):", shift_yx)

