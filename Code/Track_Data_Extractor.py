######
save_gifs = True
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

from settings_and_conditions import imaging_rate as img_rate  # Ensure this is defined

# === Paths and Parameters ===
script_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(script_dir, ".."))
extraction_base = os.path.join(base_dir, "Raw_Data", "stacks")
channel_labels = {0: "CFP", 1: "FRET"}

# === Visualization Parameters ===
FRAME_SIZE = 120            # Size of each GIF frame (pre-upscaling)
UPSCALING = 3              # Upscaling factor for final output resolution
OUTLINE_COLOR = (0, 255, 255)  # Cyan for outline and timestamp
FONT_PATH = None            # Use default font
FONT_SIZE = 12              # Size of timestamp
cmap = get_cmap("inferno")  # Reversed 'inferno': white → orange/black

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
    all_results = []
    row_index = 1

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

    output_dir = os.path.join(path, "track_gifs")
    os.makedirs(output_dir, exist_ok=True)

    track_ids = np.unique(track_stack)
    track_ids = track_ids[track_ids > 0]

    for track_id in tqdm(track_ids, desc=experiment_id):
        full_name = f"{experiment_id}_{int(track_id)}"
        track_mask = track_stack == track_id
        filled_mask = binary_fill_holes(track_mask)

        for t in range(T):
            if not np.any(filled_mask[t]):
                continue
            for c in range(C):
                vals = image_stack[t, c][filled_mask[t]]
                mean_val = vals.mean() if vals.size else np.nan
                all_results.append([
                    row_index,
                    int(mean_val),
                    t,
                    full_name,
                    channel_labels.get(c, f"ch{c+1}"),
                    "NA"
                ])
                row_index += 1
        if save_gifs:
            generate_gif_for_track(image_stack, track_stack, track_id, output_dir)
    # === Save Results ===
    df = pd.DataFrame(all_results, columns=["", "Mean", "Frame", "Track", "Channel", "ROI"])
    df.to_csv(os.path.join(path, f"Results_ {experiment_id}.czi.csv"), index=False)
    print(f"Finished {experiment_id}.")


print("Done.")
