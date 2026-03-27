"""
fa_lifetime.py
==============
Focal-adhesion detection (same improved pipeline as main.py) plus
cross-frame lifetime tracking.

For every FA detected across the time-lapse the script:
  - assigns a consistent track ID using the Hungarian algorithm
  - tolerates brief detection gaps (max_gap frames) so momentary
    misses do not artificially split one lifetime into two
  - exports a per-track CSV  (birth, death, lifetime, area, intensity, centroid)
  - writes a lifetime-coloured TIFF stack for quick visual QC
  - writes a lifetime histogram PNG

Outputs written next to output_prefix:
  _processed.tif         Sato ridge response × FA mask  (float32)
  _mask.tif              Binary FA mask                 (uint8)
  _brightened.tif        Raw data, FA regions enhanced  (uint8)  ← for ilastik
  _track_labels.tif      Per-pixel track-ID stack       (uint16)
  _lifetime_map.tif      FA regions coloured by lifetime (uint8 RGB)
  _lifetimes.csv         Per-track statistics
  _lifetime_histogram.png Distribution of lifetimes
"""

import os
import numpy as np
import tifffile as tiff
import pandas as pd
from scipy.ndimage import binary_fill_holes, uniform_filter1d
from scipy.optimize import linear_sum_assignment
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, binary_closing, disk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# Reuse all preprocessing building-blocks from main.py — no duplication
from main import (
    robust_percentile_normalize,
    remove_background,
    butterworth_bandpass,
    apply_butterworth,
    apply_sato_filter,
    brighten_masked_regions_gray,
    enhance_gray_contrast,
    save_timeseries_as_tiffs,
)
from skimage.filters import threshold_otsu


# ─────────────────────────────────────────────────────────────────────────────
# Tracker
# ─────────────────────────────────────────────────────────────────────────────

def link_tracks(all_regions, max_distance=20, max_gap=2):
    """
    Link FA regions across frames into tracks using the Hungarian algorithm.

    Parameters
    ----------
    all_regions : list of lists
        all_regions[t] is the list of skimage RegionProperties for frame t.
    max_distance : float
        Maximum centroid-to-centroid distance (pixels) to link two detections.
    max_gap : int
        Frames a track may be absent before it is terminated.
        Allows for momentary detection failures without splitting lifetimes.

    Returns
    -------
    completed : list of dicts
        One dict per track with keys:
          id, frames, areas, intensities, cy, cx
    frame_track_ids : list of dicts
        frame_track_ids[t] maps region_index (0-based) -> track_id for frame t.
    """
    active    = []   # currently live tracks
    completed = []   # terminated tracks
    next_id   = 0
    frame_track_ids = []

    for t in tqdm(range(len(all_regions)), desc="Linking FA tracks"):
        regions        = all_regions[t]
        n_curr         = len(regions)
        n_active       = len(active)
        this_frame_map = {}   # region_index -> track_id
        assigned_curr  = set()
        assignment     = {}   # active_idx  -> region_index

        # ── Hungarian matching ────────────────────────────────────────────
        if n_active > 0 and n_curr > 0:
            prev_c = np.array([a["last_centroid"] for a in active])          # (A, 2)
            curr_c = np.array([r.centroid          for r in regions])        # (C, 2)
            cost   = np.sqrt(((prev_c[:, None] - curr_c[None, :]) ** 2).sum(axis=2))
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] <= max_distance:
                    assignment[r] = c
                    assigned_curr.add(c)

        still_active = []

        # ── Update matched / gap-count unmatched active tracks ───────────
        for a_idx, track in enumerate(active):
            if a_idx in assignment:
                c_idx = assignment[a_idx]
                reg   = regions[c_idx]
                track["frames"].append(t)
                track["areas"].append(reg.area)
                track["intensities"].append(reg.mean_intensity)
                track["cy"].append(reg.centroid[0])
                track["cx"].append(reg.centroid[1])
                track["last_centroid"] = reg.centroid
                track["gap"] = 0
                this_frame_map[c_idx] = track["id"]
                still_active.append(track)
            else:
                track["gap"] += 1
                if track["gap"] <= max_gap:
                    still_active.append(track)   # keep alive — within tolerance
                else:
                    completed.append(track)       # terminate

        # ── Birth new tracks for unmatched current regions ───────────────
        for c_idx, reg in enumerate(regions):
            if c_idx not in assigned_curr:
                new_track = {
                    "id":            next_id,
                    "last_centroid": reg.centroid,
                    "gap":           0,
                    "frames":        [t],
                    "areas":         [reg.area],
                    "intensities":   [reg.mean_intensity],
                    "cy":            [reg.centroid[0]],
                    "cx":            [reg.centroid[1]],
                }
                this_frame_map[c_idx] = next_id
                still_active.append(new_track)
                next_id += 1

        frame_track_ids.append(this_frame_map)
        active = still_active

    completed.extend(active)   # terminate tracks still alive at end of movie
    return completed, frame_track_ids


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

def build_lifetime_dataframe(tracks, frames_per_second=None):
    """Build a tidy DataFrame of per-track statistics."""
    records = []
    for tr in tracks:
        frames = tr["frames"]
        if not frames:
            continue
        lt = len(frames)
        records.append({
            "track_id":         tr["id"],
            "birth_frame":      frames[0],
            "death_frame":      frames[-1],
            "lifetime_frames":  lt,
            "lifetime_seconds": lt / frames_per_second if frames_per_second else np.nan,
            "mean_area_px":     float(np.mean(tr["areas"])),
            "max_area_px":      float(np.max(tr["areas"])),
            "mean_intensity":   float(np.mean(tr["intensities"])),
            "mean_centroid_y":  float(np.mean(tr["cy"])),
            "mean_centroid_x":  float(np.mean(tr["cx"])),
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("lifetime_frames", ascending=False).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def render_lifetime_map(T, Y, X, all_labeled, all_regions, frame_track_ids,
                        tracks, cmap_name="plasma"):
    """
    Return a (T, Y, X, 3) uint8 RGB stack where each FA pixel is coloured
    by its track's lifetime (in frames).  Background pixels are black.
    """
    lifetime_lookup = {tr["id"]: len(tr["frames"]) for tr in tracks}
    max_lt = max(lifetime_lookup.values(), default=1)
    max_lt = max(max_lt, 1)

    cmap      = plt.get_cmap(cmap_name)
    rgb_stack = np.zeros((T, Y, X, 3), dtype=np.uint8)

    for t in range(T):
        labeled  = all_labeled[t]
        tid_map  = frame_track_ids[t]
        lt_image = np.zeros((Y, X), dtype=np.float32)

        for r_idx, reg in enumerate(all_regions[t]):
            tid = tid_map.get(r_idx)
            if tid is not None:
                lt_norm = lifetime_lookup.get(tid, 0) / max_lt
                coords  = reg.coords                            # (N, 2)
                lt_image[coords[:, 0], coords[:, 1]] = lt_norm

        rgba = cmap(lt_image)
        rgb  = (rgba[:, :, :3] * 255).astype(np.uint8)

        fa_mask = labeled > 0
        rgb_stack[t][fa_mask]  = rgb[fa_mask]
        rgb_stack[t][~fa_mask] = 0

    return rgb_stack


def render_track_label_stack(T, Y, X, all_labeled, all_regions, frame_track_ids):
    """
    Return a (T, Y, X) uint16 array where each FA pixel holds its track_id + 1
    (background = 0).
    """
    out = np.zeros((T, Y, X), dtype=np.uint16)
    for t in range(T):
        labeled = all_labeled[t]
        tid_map = frame_track_ids[t]
        for r_idx, reg in enumerate(all_regions[t]):
            tid = tid_map.get(r_idx)
            if tid is not None:
                coords = reg.coords
                out[t, coords[:, 0], coords[:, 1]] = np.uint16(tid + 1)
    return out


def save_lifetime_histogram(df, output_path):
    """Save a histogram of FA lifetimes (in frames) as PNG."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["lifetime_frames"], bins=30, color="steelblue", edgecolor="white")
    ax.set_xlabel("Lifetime (frames)")
    ax.set_ylabel("Count")
    ax.set_title("Focal Adhesion Lifetime Distribution")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_fa_lifetime_pipeline(
    input_tif,
    output_prefix,
    # ── Preprocessing (mirrors main.py defaults) ──────────────────────────
    sigma_background=20,        # None → skip (Butterworth already handles low-freq BG)
    butter_low=3,
    butter_high=30,
    butter_order=2,
    butter_pad=50,
    p_low=2,
    p_high=98,
    fallback_percentile=99.5,
    min_fa_size=100,
    sato_sigmas=(1, 2, 3),      # pixels — scale to physical FA width at your resolution
    sato_black_ridges=False,
    mask_closing_radius=2,
    fill_holes=True,
    temporal_smooth_frames=3,   # majority-vote smoothing; 1 = off
    # ── Tracking ─────────────────────────────────────────────────────────
    max_distance=20,            # max centroid distance (px) to link across frames
    max_gap=2,                  # max consecutive missed frames before track ends
    min_lifetime_frames=3,      # discard tracks shorter than this (likely noise)
    # ── Output ───────────────────────────────────────────────────────────
    frames_per_second=None,     # set e.g. 0.5 for one frame every 2 s
    brighten_factor=1.3,
    brighten_offset=0.01,
    out_contrast_p_low=2,
    out_contrast_p_high=98,
    save_per_frame=False,
):
    # ── Load ────────────────────────────────────────────────────────────────
    data = tiff.imread(input_tif)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    if data.ndim != 3:
        raise ValueError(f"Expected 2D or 3D (T,Y,X) input. Got shape: {data.shape}")
    data = data.astype(np.float32)
    T, Y, X = data.shape
    print(f"Loaded: {input_tif}  →  {T} frames, {Y}×{X} px")

    # ── Stack-level normalisation — preserves temporal dynamics ─────────────
    stack_lo, stack_hi = np.percentile(data, (p_low, p_high))
    data_norm = robust_percentile_normalize(data, stack_lo, stack_hi)

    # Pre-compute Butterworth kernel once (shape is constant across frames)
    padded_shape = (Y + 2 * butter_pad, X + 2 * butter_pad)
    H_butter = butterworth_bandpass(padded_shape, butter_low, butter_high, butter_order)

    # ── Pass 1: Sato ridge responses for all frames ──────────────────────────
    # Computing the full sato_stack first lets us derive a single global
    # threshold — prevents threshold drift between sparse and dense FA frames.
    sato_stack = np.empty((T, Y, X), dtype=np.float32)

    for t in tqdm(range(T), desc="FA ridge detection"):
        frame = data_norm[t]
        if sigma_background is not None:
            frame = remove_background(frame, sigma=sigma_background)
        bw = apply_butterworth(
            frame, low=butter_low, high=butter_high,
            order=butter_order, pad=butter_pad, H=H_butter
        )
        bw = np.clip(bw, 0, None)   # suppress ringing negatives; keep inter-frame scale
        sato_stack[t] = apply_sato_filter(bw, sigmas=sato_sigmas, black_ridges=sato_black_ridges)

    # Stack-level Otsu — one threshold for the whole time series
    try:
        thr = threshold_otsu(sato_stack)
    except Exception:
        thr = np.percentile(sato_stack, fallback_percentile)

    # ── Pass 2: threshold, clean, collect regionprops ────────────────────────
    processed    = np.zeros((T, Y, X), dtype=np.float32)
    mask         = np.zeros((T, Y, X), dtype=np.uint8)
    all_labeled  = []
    all_regions  = []

    for t in tqdm(range(T), desc="FA masking + regionprops"):
        binary  = sato_stack[t] >= thr
        lbl     = label(binary)
        cleaned = remove_small_objects(lbl, min_size=min_fa_size) > 0

        if mask_closing_radius > 0:
            cleaned = binary_closing(cleaned, footprint=disk(mask_closing_radius))
        if fill_holes:
            cleaned = binary_fill_holes(cleaned)

        labeled_clean = label(cleaned)
        # intensity_image = sato response, used for mean_intensity in regionprops
        regions = regionprops(labeled_clean, intensity_image=sato_stack[t])

        processed[t]   = sato_stack[t] * cleaned
        mask[t]        = cleaned.astype(np.uint8)
        all_labeled.append(labeled_clean)
        all_regions.append(regions)

    # Optional temporal smoothing — FAs are persistent; single-frame detections
    # are likely noise.  Majority-vote over N consecutive frames.
    if temporal_smooth_frames > 1:
        smooth    = uniform_filter1d(mask.astype(np.float32), size=temporal_smooth_frames, axis=0)
        mask      = (smooth >= 0.5).astype(np.uint8)
        processed *= mask

    # ── Track linking ────────────────────────────────────────────────────────
    print("\nLinking FA tracks …")
    tracks, frame_track_ids = link_tracks(
        all_regions, max_distance=max_distance, max_gap=max_gap
    )
    print(f"  Total tracks found: {len(tracks)}")

    # ── Drop short-lived tracks (noise / false positives) ────────────────────
    tracks = [tr for tr in tracks if len(tr["frames"]) >= min_lifetime_frames]
    print(f"  Tracks ≥ {min_lifetime_frames} frames: {len(tracks)}")

    # Remove filtered track IDs from the per-frame maps so they are also
    # excluded from the lifetime map and track-label stack.
    valid_ids = {tr["id"] for tr in tracks}
    frame_track_ids = [
        {r_idx: tid for r_idx, tid in fm.items() if tid in valid_ids}
        for fm in frame_track_ids
    ]

    # ── Lifetime statistics ──────────────────────────────────────────────────
    df = build_lifetime_dataframe(tracks, frames_per_second=frames_per_second)
    if not df.empty:
        print(f"  Median lifetime : {df['lifetime_frames'].median():.1f} frames"
              + (f"  ({df['lifetime_seconds'].median():.1f} s)" if frames_per_second else ""))
        print(f"  Mean lifetime   : {df['lifetime_frames'].mean():.1f} frames")
        print(f"  Max lifetime    : {df['lifetime_frames'].max()} frames")

    # ── Visualisation ────────────────────────────────────────────────────────
    bright_gray = brighten_masked_regions_gray(
        data, mask, factor=brighten_factor, offset=brighten_offset
    )
    bright_u8 = enhance_gray_contrast(
        bright_gray, p_low=out_contrast_p_low, p_high=out_contrast_p_high
    )

    print("\nRendering lifetime colour map …")
    lt_map      = render_lifetime_map(T, Y, X, all_labeled, all_regions,
                                      frame_track_ids, tracks)
    track_labels = render_track_label_stack(T, Y, X, all_labeled, all_regions,
                                             frame_track_ids)

    # ── Save ─────────────────────────────────────────────────────────────────
    out_dir = os.path.dirname(output_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    paths = {
        "processed":           f"{output_prefix}_processed.tif",
        "mask":                f"{output_prefix}_mask.tif",
        "brightened":          f"{output_prefix}_brightened.tif",       # ← ilastik input
        "track_labels":        f"{output_prefix}_track_labels.tif",
        "lifetime_map":        f"{output_prefix}_lifetime_map.tif",
        "lifetimes_csv":       f"{output_prefix}_lifetimes.csv",
        "lifetime_histogram":  f"{output_prefix}_lifetime_histogram.png",
    }

    tiff.imwrite(paths["processed"],    processed.astype(np.float32))
    tiff.imwrite(paths["mask"],         mask.astype(np.uint8))
    tiff.imwrite(paths["brightened"],   bright_u8.astype(np.uint8))
    tiff.imwrite(paths["track_labels"], track_labels)
    tiff.imwrite(paths["lifetime_map"], lt_map)
    df.to_csv(paths["lifetimes_csv"], index=False)
    save_lifetime_histogram(df, paths["lifetime_histogram"])

    print("\nSaved outputs:")
    for k, p in paths.items():
        print(f"  [{k:<20s}]  {p}")

    if save_per_frame:
        pf_dir = f"{output_prefix}_frames"
        save_timeseries_as_tiffs(processed,    pf_dir, "processed",    dtype=np.float32)
        save_timeseries_as_tiffs(mask,         pf_dir, "mask",         dtype=np.uint8)
        save_timeseries_as_tiffs(bright_u8,    pf_dir, "brightened",   dtype=np.uint8)
        save_timeseries_as_tiffs(track_labels, pf_dir, "track_labels", dtype=np.uint16)

    return df, tracks


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df, tracks = run_fa_lifetime_pipeline(
        input_tif="/Users/walle/src/image_analysis_adrian_candles/preprocessing/ctrl/ctrl_1.tif",
        output_prefix="/Users/walle/src/image_analysis_adrian_candles/preprocessing/forILASTIC_CTRL_1/focal_adhesion",
        min_fa_size=50,
        max_distance=20,        # px — increase if FAs move fast between frames
        max_gap=2,              # frames — increase if detection is noisy
        frames_per_second=None, # e.g. 0.5 if one frame every 2 s
        save_per_frame=False,
    )
