from pathlib import Path
import numpy as np
import tifffile as tiff

# ========= HARD-CODE YOUR PATHS HERE =========
CH1_TIF = Path(r"/Users/walle/src/image_analysis_adrian_candles/tifs_channel_0/channel_0.tif")
CH2_TIF = Path(r"/Users/walle/src/image_analysis_adrian_candles/tifs_channel_1/channel_1.tif")
OUT_TIF = Path(r"/Users/walle/src/image_analysis_adrian_candles/data.tif")

# If set to None, dx/dy are computed automatically from image sizes
DX_OVERRIDE = None  # e.g. 1.23
DY_OVERRIDE = None  # e.g. 1.48
# ============================================

def to_gray(stack: np.ndarray) -> np.ndarray:
    """Return (T,H,W) float32 grayscale from (T,H,W) or (T,H,W,3/4)."""
    if stack.ndim == 3:
        return stack.astype(np.float32, copy=False)

    if stack.ndim == 4 and stack.shape[-1] in (3, 4):
        rgb = stack[..., :3].astype(np.float32, copy=False)
        gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        if stack.shape[-1] == 4:
            a = stack[..., 3].astype(np.float32, copy=False)
            amax = np.max(a) if np.max(a) > 0 else 1.0
            gray *= (a / amax)
        return gray

    raise ValueError(f"Unsupported TIFF stack shape: {stack.shape}")

def resize_frame(frame: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Resize a single 2D frame to (new_h,new_w). Tries OpenCV first, else scikit-image."""
    try:
        import cv2
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.float32, copy=False)
    except ImportError:
        from skimage.transform import resize
        return resize(frame, (new_h, new_w), order=1, mode="reflect",
                      anti_aliasing=True, preserve_range=True).astype(np.float32)

def match_size_center(src: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Center-crop or zero-pad a (T,H,W) stack to exactly (T,target_h,target_w)."""
    T, H, W = src.shape
    out = np.zeros((T, target_h, target_w), dtype=src.dtype)

    h0 = max((H - target_h) // 2, 0)
    w0 = max((W - target_w) // 2, 0)
    h1 = h0 + min(H, target_h)
    w1 = w0 + min(W, target_w)

    oh0 = max((target_h - H) // 2, 0)
    ow0 = max((target_w - W) // 2, 0)
    oh1 = oh0 + (h1 - h0)
    ow1 = ow0 + (w1 - w0)

    out[:, oh0:oh1, ow0:ow1] = src[:, h0:h1, w0:w1]
    return out

def normalize_to_uint8(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    mn, mx = float(np.min(x)), float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x, dtype=np.uint8)
    return ((x - mn) / (mx - mn) * 255.0).round().astype(np.uint8)

def main():
    ch1_raw = tiff.imread(CH1_TIF)
    ch2_raw = tiff.imread(CH2_TIF)

    ch1 = to_gray(ch1_raw)  # (T,H,W)
    ch2 = to_gray(ch2_raw)  # (T,H,W)

    if ch1.shape[0] != ch2.shape[0]:
        raise ValueError(f"Different number of frames: {ch1.shape[0]} vs {ch2.shape[0]}")

    T, H1, W1 = ch1.shape
    _, H2, W2 = ch2.shape

    # Compute dx/dy to map CH1 -> CH2 (unless overridden)
    dx = (W2 / W1) if DX_OVERRIDE is None else float(DX_OVERRIDE)
    dy = (H2 / H1) if DY_OVERRIDE is None else float(DY_OVERRIDE)

    # Rescale CH1 using dx/dy
    new_h = int(round(H1 * dy))
    new_w = int(round(W1 * dx))
    if new_h <= 0 or new_w <= 0:
        raise ValueError(f"Bad dx/dy leading to non-positive size: ({new_h},{new_w})")

    ch1_scaled = np.empty((T, new_h, new_w), dtype=np.float32)
    for t in range(T):
        ch1_scaled[t] = resize_frame(ch1[t], new_h, new_w)

    # If rounding produced +/-1 pixel mismatch, fix by center crop/pad
    ch1_scaled = match_size_center(ch1_scaled, H2, W2)

    # RGB overlay: CH1 -> Red, CH2 -> Green
    rgb = np.zeros((T, H2, W2, 3), dtype=np.uint8)
    for t in range(T):
        rgb[t, :, :, 0] = normalize_to_uint8(ch1_scaled[t])
        rgb[t, :, :, 1] = normalize_to_uint8(ch2[t])

    OUT_TIF.parent.mkdir(parents=True, exist_ok=True)
    tiff.imwrite(str(OUT_TIF), rgb, imagej=True)

    print("✅ Done")
    print(f"CH1 raw shape: {ch1_raw.shape} -> gray {ch1.shape}")
    print(f"CH2 raw shape: {ch2_raw.shape} -> gray {ch2.shape}")
    print(f"Computed scale factors (CH1 -> CH2): dx = {dx:.6f}, dy = {dy:.6f}")
    print(f"CH1 resized to: {(T, new_h, new_w)} then matched to: {(T, H2, W2)}")
    print(f"Output written to: {OUT_TIF}")

if __name__ == "__main__":
    main()
