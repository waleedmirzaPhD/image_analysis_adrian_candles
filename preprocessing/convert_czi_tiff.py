#!/usr/bin/env python3
"""
Convert each series/scene in a CZI file to its own TIFF, downscaling XY by 0.5.

Input CZI:
  /Volumes/bernabeu/Microscope Images/Zeiss980/Adrian/LI CalyC Blebb ZN27 PF57/20260123 FA LI ZN27 PF57 Blebb CalyC/CTRL
  CTRL_30s_image-Airyscan Processing-01-Time Alignment-10.czi

Output directory:
  /Users/walle/src/image_analysis_adrian_candles/preprocessing/ctrl

Install:
  pip install aicspylibczi scikit-image tifffile numpy
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile as tiff
from aicspylibczi import CziFile
from skimage.transform import resize


# ====== SETTINGS (filled with your paths) ======
INPUT_DIR = Path(
    "/Volumes/bernabeu/Microscope Images/Zeiss980/Adrian/LI CalyC Blebb ZN27 PF57/"
    "20260123 FA LI ZN27 PF57 Blebb CalyC/CTRL"
)
INPUT_FILE = "CTRL_30s_image-Airyscan Processing-01.czi"

OUTPUT_DIR = Path("/Users/walle/src/image_analysis_adrian_candles/preprocessing/ctrl")

SCALE_XY = 0.5  # reduce size to 0.5 in X and Y
# ==============================================


def _normalize_dims_shape(dims_shape_obj):
    """
    Normalizes aicspylibczi.get_dims_shape() return formats to a dict:
      {'S': (start, size), 'X': (start, size), ...}
    """
    if isinstance(dims_shape_obj, dict):
        return dims_shape_obj
    if isinstance(dims_shape_obj, tuple) and len(dims_shape_obj) > 0 and isinstance(dims_shape_obj[0], dict):
        return dims_shape_obj[0]
    if isinstance(dims_shape_obj, list) and len(dims_shape_obj) > 0 and isinstance(dims_shape_obj[0], dict):
        return dims_shape_obj[0]
    raise TypeError(f"Unrecognized get_dims_shape() format: {type(dims_shape_obj)}")


def downscale_xy(arr: np.ndarray, scale: float) -> np.ndarray:
    """Downscale only the last two axes (Y, X) by `scale`, preserving dtype."""
    if scale <= 0:
        raise ValueError("Scale must be > 0")
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 2D array, got shape {arr.shape}")

    y, x = arr.shape[-2], arr.shape[-1]
    new_y = max(1, int(round(y * scale)))
    new_x = max(1, int(round(x * scale)))

    out_shape = list(arr.shape)
    out_shape[-2] = new_y
    out_shape[-1] = new_x
    out_shape = tuple(out_shape)

    src_dtype = arr.dtype
    arr_f = arr.astype(np.float32, copy=False)

    resized = resize(
        arr_f,
        out_shape,
        order=1,              # bilinear
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    )

    if np.issubdtype(src_dtype, np.integer):
        info = np.iinfo(src_dtype)
        resized = np.clip(resized, info.min, info.max)

    return resized.astype(src_dtype)


def read_series(czi: CziFile, s_index: int | None):
    """
    Read one series/scene. If s_index is None, read without S-selection.
    Returns (image_array, dims_string)
    """
    if s_index is None:
        img, dims = czi.read_image()
    else:
        img, dims = czi.read_image(S=s_index)
    return np.squeeze(img), dims


def main():
    in_path = INPUT_DIR / INPUT_FILE
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found:\n  {in_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    czi = CziFile(str(in_path))

    dims_shape = _normalize_dims_shape(czi.get_dims_shape())
    s_count = int(dims_shape["S"][1]) if "S" in dims_shape else None

    print(f"Input:  {in_path}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Dims shape keys: {sorted(dims_shape.keys())}")
    print(f"Detected series/scenes (S): {s_count if s_count is not None else 'none (single output)'}")
    print(f"Downscale factor (XY): {SCALE_XY}")
    print()

    series_indices = [None] if s_count is None else list(range(s_count))

    for idx, s in enumerate(series_indices):
        img, dims = read_series(czi, s)

        print(f"[{idx+1}/{len(series_indices)}] Read series S={s if s is not None else 'N/A'}")
        print(f"  dims:  {dims}")
        print(f"  shape: {img.shape}, dtype: {img.dtype}")

        img_small = downscale_xy(img, SCALE_XY)
        print(f"  downscaled: {img_small.shape}")

        # Output name
        if s is None:
            out_name = f"{in_path.stem}_xy{SCALE_XY:g}.tif"
        else:
            out_name = f"{in_path.stem}_S{s:03d}_xy{SCALE_XY:g}.tif"
        out_path = OUTPUT_DIR / out_name

        # Multi-page TIFF for stacks; 'imagej=True' helps many viewers interpret stacks
        tiff.imwrite(str(out_path), img_small, imagej=(img_small.ndim >= 3))
        print(f"  saved: {out_path}\n")


if __name__ == "__main__":
    main()
