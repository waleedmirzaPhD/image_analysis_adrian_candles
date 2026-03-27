from pathlib import Path
import numpy as np
import tifffile as tiff

CH1_TIF = Path(r"/Users/walle/src/image_analysis_adrian_candles/tifs_channel_0/channel_0.tif")
CH2_TIF = Path(r"/Users/walle/src/image_analysis_adrian_candles/tifs_channel_1/channel_1.tif")
OUT_TIF = Path(r"/Users/walle/src/image_analysis_adrian_candles/data.tif")

def normalize01(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    a = a.astype(np.float32)
    amin = float(np.nanmin(a))
    amax = float(np.nanmax(a))
    return (a - amin) / (amax - amin + eps)

def rgba_to_gray(rgba: np.ndarray) -> np.ndarray:
    """rgba: (..., 4) -> grayscale (...,) using luminance; ignores alpha."""
    rgba = rgba.astype(np.float32)
    r, g, b = rgba[..., 0], rgba[..., 1], rgba[..., 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def ensure_zyx_gray(arr: np.ndarray, name: str) -> np.ndarray:
    """
    Accepts:
      - (Z,Y,X) grayscale
      - (Z,Y,X,C) where C in {3,4} (RGB/RGBA) -> converted to grayscale
    Returns (Z,Y,X) float32.
    """
    arr = np.asarray(arr)
    if arr.ndim == 3:
        return arr.astype(np.float32)
    if arr.ndim == 4 and arr.shape[-1] in (3, 4):
        if arr.shape[-1] == 4:
            gray = rgba_to_gray(arr)
        else:
            rgb = arr.astype(np.float32)
            gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        return gray.astype(np.float32)
    raise ValueError(f"{name}: unsupported shape {arr.shape}. Expected (Z,Y,X) or (Z,Y,X,3/4).")

def paste(dst: np.ndarray, src: np.ndarray, top: int, left: int) -> None:
    """Paste src into dst with clipping (no rescale). Both are 2D."""
    H, W = dst.shape
    h, w = src.shape
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + h, H), min(left + w, W)
    if y1 <= y0 or x1 <= x0:
        return
    sy0, sx0 = y0 - top, x0 - left
    dst[y0:y1, x0:x1] = src[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]

def overlay_stack_no_rescale_rgb(
    ch1_zyx: np.ndarray,
    ch2_zyx: np.ndarray,
    align: str = "topleft",          # "topleft" | "center" | "offset"
    offset: tuple[int, int] = (0, 0),# (dy, dx) for ch2 if align="offset"
    normalize: bool = True
) -> np.ndarray:
    """
    Returns uint16 RGB stack: (Z, H, W, 3), with ch1->R, ch2->G, B=0.
    No rescaling. Pads to common canvas per slice.
    """
    if ch1_zyx.shape[0] != ch2_zyx.shape[0]:
        raise ValueError(f"Z mismatch: ch1 Z={ch1_zyx.shape[0]} vs ch2 Z={ch2_zyx.shape[0]}")

    Z, h1, w1 = ch1_zyx.shape
    _, h2, w2 = ch2_zyx.shape
    H, W = max(h1, h2), max(w1, w2)

    def coords(h, w, which: str):
        if align == "topleft":
            return 0, 0
        if align == "center":
            return (H - h) // 2, (W - w) // 2
        if align == "offset":
            return (0, 0) if which == "ch1" else (int(offset[0]), int(offset[1]))
        raise ValueError(f"Unknown align={align}")

    out = np.zeros((Z, H, W, 3), dtype=np.uint16)

    for z in range(Z):
        a = ch1_zyx[z]
        b = ch2_zyx[z]
        if normalize:
            a = normalize01(a)
            b = normalize01(b)
        else:
            a = a.astype(np.float32)
            b = b.astype(np.float32)

        r = np.zeros((H, W), dtype=np.float32)
        g = np.zeros((H, W), dtype=np.float32)

        y1, x1 = coords(a.shape[0], a.shape[1], "ch1")
        y2, x2 = coords(b.shape[0], b.shape[1], "ch2")

        paste(r, a, y1, x1)
        paste(g, b, y2, x2)

        rgb = np.stack([r, g, np.zeros((H, W), dtype=np.float32)], axis=-1)
        out[z] = np.clip(rgb * 65535.0, 0, 65535).astype(np.uint16)

    return out

# ---- Load ----
ch1_raw = tiff.imread(CH1_TIF)
ch2_raw = tiff.imread(CH2_TIF)

ch1 = ensure_zyx_gray(ch1_raw, "ch1")
ch2 = ensure_zyx_gray(ch2_raw, "ch2")

rgb_stack = overlay_stack_no_rescale_rgb(ch1, ch2, align="topleft", normalize=True)
tiff.imwrite(OUT_TIF, rgb_stack, photometric="rgb")
print(f"Saved: {OUT_TIF}  shape={rgb_stack.shape} dtype={rgb_stack.dtype}")

