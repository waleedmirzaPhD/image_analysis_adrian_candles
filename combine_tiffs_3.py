from pathlib import Path
import numpy as np
import tifffile as tiff

# ---------- CONFIG ----------
root = Path(".")  # parent directory containing folders: ch1/, filter/

folders = {
    "ch1":    np.array([0.0, 1.0, 0.0], dtype=np.float32),  # green
    "filter": np.array([1.0, 0.0, 1.0], dtype=np.float32),  # magenta
}

REDUCE_MODE = "max"         # "max" or "first"
FILTER_THRESHOLD = 0.50     # 70% of normalized intensity (0..1)

out_path = root / "overlay_ch1_filter.tif"
# ---------------------------


def to_2d(im: np.ndarray, reduce_mode: str = "max") -> np.ndarray:
    im = np.asarray(im)
    if im.ndim < 2:
        raise ValueError(f"Unsupported image with ndim < 2: shape={im.shape}")
    if im.ndim == 2:
        return im
    if reduce_mode == "first":
        slc = (0,) * (im.ndim - 2) + (slice(None), slice(None))
        return im[slc]
    if reduce_mode == "max":
        im2 = im
        while im2.ndim > 2:
            im2 = im2.max(axis=0)
        return im2
    raise ValueError(f"Unknown reduce_mode={reduce_mode!r}. Use 'max' or 'first'.")


def norm01(im2d: np.ndarray) -> np.ndarray:
    im = im2d.astype(np.float32)
    p1, p99 = np.percentile(im, (1, 99))
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        return np.zeros_like(im, dtype=np.float32)
    im = (im - p1) / (p99 - p1)
    return np.clip(im, 0.0, 1.0)


# Reference filenames from ch1 (expects same names in filter/)
ref_folder = root / "ch1"
names = sorted([p.name for p in ref_folder.glob("*.tif*")])
if not names:
    raise FileNotFoundError(f"No TIFF files found in {ref_folder.resolve()}")

pages = []
for name in names:
    rgb = None
    target_shape = None

    for folder_name, color in folders.items():
        p = root / folder_name / name
        if not p.exists():
            print(f"Missing {p} -> skipping {name}")
            rgb = None
            break

        im = tiff.imread(str(p))
        im2d = to_2d(im, reduce_mode=REDUCE_MODE)

        if target_shape is None:
            target_shape = im2d.shape
        elif im2d.shape != target_shape:
            raise ValueError(
                f"Shape mismatch for {name}: {folder_name} has {im2d.shape}, expected {target_shape}"
            )

        imn = norm01(im2d)

        # threshold only filter channel
        if folder_name == "filter":
            imn = np.where(imn >= FILTER_THRESHOLD, imn, 0.0)

        layer = imn[..., None] * color[None, None, :]
        rgb = layer if rgb is None else (rgb + layer)

    if rgb is None:
        continue

    rgb = np.clip(rgb, 0.0, 1.0)
    pages.append((rgb * 255).astype(np.uint8))  # (H,W,3), uint8 RGB

if not pages:
    raise RuntimeError("No pages were generated (missing files?)")

stack = np.stack(pages, axis=0)  # (N,H,W,3)

# Write a single multi-page RGB TIFF
tiff.imwrite(
    str(out_path),
    stack,
    photometric="rgb",
    planarconfig="contig"
)

print("Done. Wrote:", out_path.resolve(), "with", stack.shape[0], "frames")

