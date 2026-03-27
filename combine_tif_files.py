# combine_tiffs_hardcoded.py

from pathlib import Path
import re
import numpy as np
import tifffile as tiff

# ========= HARD-CODE YOUR PATHS HERE =========
INPUT_DIR = Path(r"/Users/walle/src/image_analysis_adrian_candles/tifs_channel_0")     # e.g. r"C:\data\tiffs" or r"/home/user/data/tiffs"
OUTPUT_TIFF = Path(r"/Users/walle/src/image_analysis_adrian_candles/tifs_channel_0/combined_time_sequence.tif")
PATTERN = "*.tif"  # or "*.tiff"
# ============================================

def natural_key(s: str):
    # Sort like: img2.tif before img10.tif
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]

def main():
    files = sorted(INPUT_DIR.glob(PATTERN), key=lambda p: natural_key(p.name))
    if not files:
        raise FileNotFoundError(f"No TIFF files found in: {INPUT_DIR} (pattern: {PATTERN})")

    first = tiff.imread(files[0])
    ref_shape = first.shape
    ref_dtype = first.dtype

    stack = np.empty((len(files),) + ref_shape, dtype=ref_dtype)
    stack[0] = first

    for i, f in enumerate(files[1:], start=1):
        img = tiff.imread(f)
        if img.shape != ref_shape:
            raise ValueError(f"Shape mismatch at {f}: {img.shape} != {ref_shape}")
        if img.dtype != ref_dtype:
            img = img.astype(ref_dtype, copy=False)
        stack[i] = img

    OUTPUT_TIFF.parent.mkdir(parents=True, exist_ok=True)

    # axis 0 = time; ImageJ=True helps some viewers interpret it as a time series
    tiff.imwrite(str(OUTPUT_TIFF), stack, imagej=True)
    print(f"✅ Wrote {len(files)} frames into: {OUTPUT_TIFF}")

if __name__ == "__main__":
    main()
