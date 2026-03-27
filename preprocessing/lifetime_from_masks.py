"""
lifetime_from_masks.py
======================
Loads the binary masks produced by post.py and computes focal-adhesion
lifetimes without re-running any preprocessing.

Pipeline
--------
1. Load masks_stack.tif  (T, Y, X) uint8  – values 0 / 255
2. Label connected components per frame
3. Link FA regions across frames with the Hungarian algorithm
      • gap tolerance  : tracks survive ≤ max_gap missed frames
      • max distance   : centroid displacement between frames
4. Discard transient detections (lifetime ≤ min_lifetime frames)
5. Save
      • lifetimes.csv          – per-track statistics
      • lifetime_map.tif       – RGB stack, each FA coloured by lifetime
      • lifetime_histogram.png – distribution plot
"""

import os
import numpy as np
import tifffile as tiff
import pandas as pd
from scipy.optimize import linear_sum_assignment
from skimage.measure import label, regionprops
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Tracker
# ─────────────────────────────────────────────────────────────────────────────

def link_tracks(all_regions, max_distance=20, max_gap=2):
    """
    Link FA regions across frames into tracks using the Hungarian algorithm.

    Parameters
    ----------
    all_regions   : list[list[RegionProperties]]  – one list per frame
    max_distance  : float  – max centroid-to-centroid distance (pixels)
    max_gap       : int    – frames a track may be invisible before termination

    Returns
    -------
    completed       : list[dict]  – one dict per track
    frame_track_ids : list[dict]  – frame_track_ids[t][region_idx] = track_id
    """
    active     = []   # currently live tracks
    completed  = []
    next_id    = 0
    frame_track_ids = []

    for t in tqdm(range(len(all_regions)), desc="Linking tracks"):
        regions = all_regions[t]
        n_curr  = len(regions)
        n_act   = len(active)

        curr_centroids = (np.array([r.centroid for r in regions])
                         if n_curr else np.empty((0, 2)))

        assignment   = {}   # active_idx -> curr_region_idx
        assigned_cur = set()

        if n_act > 0 and n_curr > 0:
            prev_c = np.array([a["last_centroid"] for a in active])
            cost   = np.sqrt(((prev_c[:, None] - curr_centroids[None, :]) ** 2).sum(-1))
            r_idx, c_idx = linear_sum_assignment(cost)
            for r, c in zip(r_idx, c_idx):
                if cost[r, c] <= max_distance:
                    assignment[r]  = c
                    assigned_cur.add(c)

        this_map    = {}   # region_idx -> track_id
        still_alive = []

        # ── Update matched active tracks ──────────────────────────────────
        for a_i, track in enumerate(active):
            if a_i in assignment:
                c_i = assignment[a_i]
                reg = regions[c_i]
                track["frames"].append(t)
                track["areas"].append(reg.area)
                track["cy"].append(reg.centroid[0])
                track["cx"].append(reg.centroid[1])
                track["last_centroid"] = reg.centroid
                track["gap"] = 0
                this_map[c_i] = track["id"]
                still_alive.append(track)
            else:
                track["gap"] += 1
                if track["gap"] <= max_gap:
                    still_alive.append(track)   # gap tolerance
                else:
                    completed.append(track)     # terminate

        # ── Birth new tracks for unmatched detections ─────────────────────
        for c_i, reg in enumerate(regions):
            if c_i not in assigned_cur:
                new = {
                    "id":            next_id,
                    "last_centroid": reg.centroid,
                    "gap":           0,
                    "frames":        [t],
                    "areas":         [reg.area],
                    "cy":            [reg.centroid[0]],
                    "cx":            [reg.centroid[1]],
                }
                this_map[c_i] = next_id
                still_alive.append(new)
                next_id += 1

        frame_track_ids.append(this_map)
        active = still_alive

    completed.extend(active)
    return completed, frame_track_ids


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

def build_dataframe(tracks, min_lifetime=3, frames_per_second=None):
    """
    Build a tidy per-track DataFrame.
    Tracks with lifetime <= min_lifetime frames are excluded.
    """
    records = []
    for tr in tracks:
        lt = len(tr["frames"])
        if lt <= min_lifetime:          # ← ignore 1- and 2-frame FAs
            continue
        records.append({
            "track_id":         tr["id"],
            "birth_frame":      tr["frames"][0],
            "death_frame":      tr["frames"][-1],
            "lifetime_frames":  lt,
            "lifetime_seconds": lt / frames_per_second if frames_per_second else np.nan,
            "mean_area_px":     float(np.mean(tr["areas"])),
            "max_area_px":      float(np.max(tr["areas"])),
            "mean_centroid_y":  float(np.mean(tr["cy"])),
            "mean_centroid_x":  float(np.mean(tr["cx"])),
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("lifetime_frames", ascending=False).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def render_lifetime_map(T, Y, X, all_labeled, frame_track_ids, tracks,
                        min_lifetime=3, cmap_name="plasma"):
    """
    (T, Y, X, 3) uint8 RGB stack.
    Each FA pixel is coloured by its track lifetime.
    Transient FAs (lifetime <= min_lifetime) are shown in grey.
    Background stays black.
    """
    lifetime_lut = {tr["id"]: len(tr["frames"]) for tr in tracks}
    valid_ids    = {tid for tid, lt in lifetime_lut.items() if lt > min_lifetime}
    max_lt       = max((lt for lt in lifetime_lut.values() if lt > min_lifetime),
                       default=1)

    cmap      = plt.get_cmap(cmap_name)
    rgb_stack = np.zeros((T, Y, X, 3), dtype=np.uint8)

    for t in range(T):
        labeled   = all_labeled[t]
        tid_map   = frame_track_ids[t]
        lt_image  = np.full((Y, X), -1.0, dtype=np.float32)  # -1 = background

        for r_i, reg in enumerate(regionprops(labeled)):
            tid = tid_map.get(r_i)
            if tid is None:
                continue
            coords = reg.coords
            if tid in valid_ids:
                lt_image[coords[:, 0], coords[:, 1]] = lifetime_lut[tid] / max_lt
            else:
                lt_image[coords[:, 0], coords[:, 1]] = -2.0  # transient marker

        # Colour valid FAs by lifetime
        valid_px = lt_image >= 0
        if valid_px.any():
            rgba = cmap(lt_image[valid_px])
            rgb_stack[t][valid_px] = (rgba[:, :3] * 255).astype(np.uint8)

        # Colour transient FAs grey
        transient_px = lt_image == -2.0
        rgb_stack[t][transient_px] = 80   # flat grey

    return rgb_stack


def save_histogram(df, output_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["lifetime_frames"], bins=30, color="steelblue", edgecolor="white")
    ax.set_xlabel("Lifetime (frames)")
    ax.set_ylabel("Count")
    ax.set_title("Focal Adhesion Lifetime Distribution (lifetime > 2 frames)")
    ax.axvline(df["lifetime_frames"].median(), color="tomato",
               linestyle="--", label=f"median = {df['lifetime_frames'].median():.1f}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Histogram  → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def compute_lifetimes_from_masks(
    mask_stack_tif,
    output_dir,
    max_distance    = 20,   # px  – max centroid jump between frames
    max_gap         = 2,    # frames a track may disappear and still continue
    min_lifetime    = 2,    # frames – FAs with lifetime <= this are ignored
    frames_per_second = None,
):
    # ── Load ─────────────────────────────────────────────────────────────────
    raw = tiff.imread(mask_stack_tif)
    if raw.ndim == 2:
        raw = raw[np.newaxis]
    masks = (raw > 0).astype(np.uint8)
    T, Y, X = masks.shape
    print(f"Loaded  : {mask_stack_tif}")
    print(f"Stack   : {T} frames  |  {Y} × {X} px")

    # ── Per-frame labelling ───────────────────────────────────────────────────
    all_labeled = []
    all_regions = []
    for t in range(T):
        lbl  = label(masks[t])
        regs = regionprops(lbl)
        all_labeled.append(lbl)
        all_regions.append(regs)

    # ── Track linking ─────────────────────────────────────────────────────────
    tracks, frame_track_ids = link_tracks(
        all_regions, max_distance=max_distance, max_gap=max_gap
    )
    print(f"\nTotal tracks found  : {len(tracks)}")

    # ── Filter & statistics ───────────────────────────────────────────────────
    df = build_dataframe(tracks, min_lifetime=min_lifetime,
                         frames_per_second=frames_per_second)
    kept = len(df)
    print(f"After removing ≤{min_lifetime}-frame FAs : {kept} tracks kept")
    if not df.empty:
        print(f"  Median lifetime : {df['lifetime_frames'].median():.1f} frames")
        print(f"  Mean lifetime   : {df['lifetime_frames'].mean():.1f} frames")
        print(f"  Max lifetime    : {df['lifetime_frames'].max()} frames")

    # ── Render lifetime map ───────────────────────────────────────────────────
    print("\nRendering lifetime colour map …")
    lt_map = render_lifetime_map(
        T, Y, X, all_labeled, frame_track_ids, tracks,
        min_lifetime=min_lifetime,
    )

    # ── Save outputs ──────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    csv_path  = os.path.join(output_dir, "lifetimes.csv")
    tif_path  = os.path.join(output_dir, "lifetime_map.tif")
    hist_path = os.path.join(output_dir, "lifetime_histogram.png")

    df.to_csv(csv_path, index=False)
    tiff.imwrite(tif_path, lt_map)
    if not df.empty:
        save_histogram(df, hist_path)

    print(f"\nOutputs saved to: {output_dir}")
    print(f"  CSV        → {csv_path}")
    print(f"  Lifetime map → {tif_path}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    compute_lifetimes_from_masks(
        mask_stack_tif  = "forPOST_CTRL_1/forFAAS_CTRL_1/masks_stack.tif",
        output_dir      = "forPOST_CTRL_1/forFAAS_CTRL_1/lifetimes",
        max_distance    = 20,
        max_gap         = 2,
        min_lifetime    = 2,    # ignore FAs seen in only 1 or 2 frames
        frames_per_second = None,   # e.g. 0.5 if one frame every 2 s
    )
