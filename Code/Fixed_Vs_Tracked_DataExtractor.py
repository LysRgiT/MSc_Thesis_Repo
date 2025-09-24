######
save_gifs = False
######

import os
import tifffile
import pandas as pd
import numpy as np
from skimage.morphology import binary_dilation
from scipy.ndimage import binary_fill_holes
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from matplotlib.cm import get_cmap

# === ROI backends ===
# Prefer read-roi for .zip. Keep roifile as a fallback for individual .roi files (not used here).
_ROI_HAS_READROI = False
_ROI_HAS_ROIFILE = False
try:
    from read_roi import read_roi_zip  # pip install read-roi
    _ROI_HAS_READROI = True
except Exception:
    pass
try:
    import roifile  # pip install roifile
    _ROI_HAS_ROIFILE = True
except Exception:
    pass

from settings_and_conditions import imaging_rate as img_rate  # Ensure this is defined

# === Paths and Parameters ===
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(script_dir, ".."))
extraction_base = os.path.join(base_dir, "Raw_Data", "stacks")
channel_labels = {0: "CFP", 1: "FRET"}

# If you want a global fallback RoiSet.zip (e.g. your attached file), set it here:
GLOBAL_ROI_ZIP = os.path.join(base_dir, "RoiSet.zip")  # change if needed

# === Visualization Parameters ===
FRAME_SIZE = 120            # Size of each GIF frame (pre-upscaling)
UPSCALING = 3               # Upscaling factor for final output resolution
OUTLINE_COLOR = (0, 255, 255)  # Cyan for outline and timestamp
FONT_PATH = None            # Use default font
FONT_SIZE = 12              # Size of timestamp
cmap = get_cmap("inferno")  # Reversed 'inferno': white → orange/black

# === Helper: load ImageJ ROIs and rasterize to boolean masks (H, W) ===
def load_imagej_rois_as_masks(zip_path, image_shape_hw):
    """
    Read ImageJ RoiSet.zip and return dict{name: mask_bool_HxW}.
    Supports rectangle, oval/ellipse, polygon/freehand types via read-roi.
    Falls back to empty dict if package or file missing.
    """
    H, W = image_shape_hw
    masks = {}

    if not os.path.exists(zip_path):
        print(f"Warning: ROI zip not found at {zip_path}. Skipping fixed ROI extraction.")
        return masks

    if not _ROI_HAS_READROI:
        print("Warning: 'read-roi' package not available. Install with: pip install read-roi")
        return masks

    try:
        rois = read_roi_zip(zip_path)  # dict[name] -> dict with 'type', coords, etc.
    except Exception as e:
        print(f"Failed to read ROI zip '{zip_path}' via read-roi: {e}")
        return masks

    for name, data in rois.items():
        roi_name = (name or f"ROI_{len(masks)+1}").strip()
        roi_type = (data.get('type') or '').lower()
        mask = np.zeros((H, W), dtype=bool)

        if roi_type in ('polygon', 'freehand', 'traced', 'polyline', 'freeline'):
            xs = np.asarray(data.get('x', []), dtype=int)
            ys = np.asarray(data.get('y', []), dtype=int)
            if xs.size >= 3 and ys.size >= 3:
                xs = np.clip(xs, 0, W - 1)
                ys = np.clip(ys, 0, H - 1)
                # Rasterize polygon with PIL (Image expects (W, H) but np.array returns (H, W) -> no transpose needed)
                pil_mask = Image.new('1', (W, H), 0)
                ImageDraw.Draw(pil_mask).polygon(list(map(tuple, np.stack([xs, ys], axis=1))), outline=1, fill=1)
                mask = np.array(pil_mask, dtype=bool)

        elif roi_type == 'rectangle':
            x = int(data.get('left', 0))
            y = int(data.get('top', 0))
            w = int(data.get('width', 0))
            h = int(data.get('height', 0))
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = True

        elif roi_type in ('oval', 'ellipse'):
            x = int(data.get('left', 0))
            y = int(data.get('top', 0))
            w = int(data.get('width', 0))
            h = int(data.get('height', 0))
            if w > 0 and h > 0:
                yy, xx = np.ogrid[:H, :W]
                cx, cy = x + w / 2.0, y + h / 2.0
                rx, ry = max(w / 2.0, 1e-6), max(h / 2.0, 1e-6)
                mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
                # Clip to image bounds implicitly via array shape

        else:
            # Points/lines/unsupported -> skip (no area)
            continue

        if mask.any():
            masks[roi_name] = mask

    return masks


# === Generate GIF for a track ===
def generate_gif_for_track(image_stack, label_stack, track_id, output_path,
                           frame_size=FRAME_SIZE, upscale_factor=UPSCALING):
    T, C, H, W = image_stack.shape
    coords = np.argwhere(label_stack == track_id)
    if coords.size == 0:
        print(f"No pixels found for track {track_id}")
        return

    # Center crop coordinates
    y_min, x_min = coords[:, 1:].min(axis=0)
    y_max, x_max = coords[:, 1:].max(axis=0)
    yc, xc = (y_min + y_max) // 2, (x_min + x_max) // 2
    half_size = frame_size // 2
    y1, y2 = max(0, yc - half_size), min(H, yc + half_size)
    x1, x2 = max(0, xc - half_size), min(W, xc + half_size)

    # Padding logic
    crop_height, crop_width = y2 - y1, x2 - x1
    pad_y1 = max(0, half_size - (yc - y1))
    pad_y2 = frame_size - crop_height - pad_y1
    pad_x1 = max(0, half_size - (xc - x1))
    pad_x2 = frame_size - crop_width - pad_x1

    # Track masks
    track_mask = label_stack == track_id
    filled_mask = binary_fill_holes(track_mask)
    outline_mask = np.logical_xor(filled_mask, binary_dilation(filled_mask))

    # Font
    try:
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE) if FONT_PATH else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    frames = []

    for t in range(T):
        if not np.any(filled_mask[t]):
            continue

        # Combine channels and normalize
        combined = image_stack[t, 0] + image_stack[t, 1]
        cropped = combined[y1:y2, x1:x2]
        norm = (cropped - cropped.min()) / (cropped.ptp() + 1e-8)
        rgb_mapped = (cmap(norm)[..., :3] * 255).astype(np.uint8)

        # Pad image to fixed size
        padded_rgb = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
        padded_rgb[pad_y1:pad_y1+crop_height, pad_x1:pad_x1+crop_width] = rgb_mapped

        # Overlay outline
        outline_crop = outline_mask[t, y1:y2, x1:x2]
        outline_padded = np.zeros((frame_size, frame_size), dtype=bool)
        outline_padded[pad_y1:pad_y1+crop_height, pad_x1:pad_x1+crop_width] = outline_crop
        for c in range(3):
            padded_rgb[..., c][outline_padded] = OUTLINE_COLOR[c]

        # Create PIL Image and draw timestamp
        pil_img = Image.fromarray(padded_rgb)
        draw = ImageDraw.Draw(pil_img)
        timestamp = f"{t * img_rate} s"
        draw.text((5, frame_size - FONT_SIZE - 5), timestamp, font=font, fill=OUTLINE_COLOR)

        # Upscale and add to frames
        highres = pil_img.resize(
            (frame_size * upscale_factor, frame_size * upscale_factor),
            resample=Image.NEAREST
        )
        frames.append(highres)

    if frames:
        os.makedirs(output_path, exist_ok=True)
        gif_path = os.path.join(output_path, f"track_{track_id}.gif")
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=150,
            loop=0,
            disposal=2
        )
        print(f"Saved GIF: {gif_path}")


for folder_name in os.listdir(extraction_base):
    if not folder_name.endswith(".czi"):
        continue

    # === Main Processing Loop ===
    tracked_results = []   # <-- renamed for clarity
    fixed_results = []     # <-- new for fixed ROIs
    row_index_trk = 1
    row_index_fix = 1

    path = os.path.join(extraction_base, folder_name)
    experiment_id = folder_name.replace(".czi", "").replace("out_", "")
    image_path = os.path.join(path, "BackSub_stack_for_analysis.tif")
    track_path = os.path.join(path, "FinalROIs_Labeled.tif")

    if not (os.path.exists(image_path) and os.path.exists(track_path)):
        continue

    print(f"Processing {experiment_id}...")

    image_stack = tifffile.imread(image_path)
    track_stack = tifffile.imread(track_path)

    if image_stack.shape[0] < 10:
        image_stack = np.transpose(image_stack, (1, 0, 2, 3))

    T, C, H, W = image_stack.shape
    assert track_stack.shape == (T, H, W)

    # === NEW: Load fixed ROIs (once per experiment) ===
    # Prefer per-experiment RoiSet.zip; otherwise use global fallback if it exists.
    roiset_zip = os.path.join(path, "RoiSet.zip")
    if not os.path.exists(roiset_zip) and os.path.exists(GLOBAL_ROI_ZIP):
        roiset_zip = GLOBAL_ROI_ZIP

    roi_masks = load_imagej_rois_as_masks(roiset_zip, (H, W)) if os.path.exists(roiset_zip) else {}

    output_dir = os.path.join(path, "track_gifs")
    os.makedirs(output_dir, exist_ok=True)

    track_ids = np.unique(track_stack)
    track_ids = track_ids[track_ids > 0]

    # === Tracked approach (unchanged logic; just write to tracked_results list) ===
    for track_id in tqdm(track_ids, desc=f"{experiment_id} (tracked)"):
        full_name = f"{experiment_id}_{int(track_id)}"
        track_mask = track_stack == track_id
        filled_mask = binary_fill_holes(track_mask)

        for t in range(T):
            if not np.any(filled_mask[t]):
                continue
            area_t = int(filled_mask[t].sum())
            for c in range(C):
                vals = image_stack[t, c][filled_mask[t]]
                mean_val = vals.mean() if vals.size else np.nan
                tracked_results.append([
                    row_index_trk,
                    int(mean_val) if np.isfinite(mean_val) else np.nan,
                    t,
                    f"{experiment_id}_{int(track_id)}",
                    channel_labels.get(c, f"ch{c + 1}"),
                    "NA",
                    area_t
                ])
                row_index_trk += 1
        if save_gifs:
            generate_gif_for_track(image_stack, track_stack, track_id, output_dir)

    # === Fixed-ROI approach (apply same masks to all frames/channels) ===
    if len(roi_masks) > 0:
        for roi_name, mask in tqdm(roi_masks.items(), desc=f"{experiment_id} (fixed ROIs)"):
            # Ensure boolean and shape
            mask = (mask.astype(bool) if mask is not None else None)
            if mask is None or mask.shape != (H, W) or not mask.any():
                continue

            # Per-frame & per-channel mean
            fixed_track_name = f"{experiment_id}_{roi_name}"  # keep same "Track" style
            area_mask = int(mask.sum())  # <- constant area
            for t in range(T):
                for c in range(C):
                    vals = image_stack[t, c][mask]
                    mean_val = vals.mean() if vals.size else np.nan
                    fixed_results.append([
                        row_index_fix,
                        int(mean_val) if np.isfinite(mean_val) else np.nan,
                        t,
                        f"{experiment_id}_{roi_name}",
                        channel_labels.get(c, f"ch{c + 1}"),
                        roi_name,
                        area_mask  # <- NEW COLUMN
                    ])
                    row_index_fix += 1
    else:
        print(f"No fixed ROIs processed for {experiment_id} (no RoiSet.zip or no backend).")

    # === Save Results ===
    # Keep the same columns/structure to be compatible with downstream scripts
    tracked_df = pd.DataFrame(tracked_results, columns=["", "Mean", "Frame", "Track", "Channel", "ROI", "Area"])
    fixed_df = pd.DataFrame(fixed_results, columns=["", "Mean", "Frame", "Track", "Channel", "ROI", "Area"])

    tracked_df.to_csv(os.path.join(path, f"tracked_Results_{experiment_id}.czi.csv"), index=False)
    if len(fixed_df) > 0:
        fixed_df.to_csv(os.path.join(path, f"fixed_Results_{experiment_id}.czi.csv"), index=False)

    print(f"Finished {experiment_id}.")

print("Done.")
