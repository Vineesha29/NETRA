"""
STEP 1: Convert BIRDSAI CSV annotations → YOLO TXT format
- Processes ALL three splits: TrainReal, TrainSimulation, TestReal
- Filters ONLY the 'human/person' class (object_class == 0)
- Converts absolute [x, y, w, h] → normalized YOLO [x_center, y_center, w, h]
- Mirrors the image folder structure into a labels folder per split
- Auto-detects image size per sequence

Usage:
    python step1_birdsai_to_yolo.py
"""

import os
import glob
import csv
from pathlib import Path
from PIL import Image

# ──────────────────────────────────────────────
# CONFIG — adjust root path; script handles all splits
# ──────────────────────────────────────────────
NETRA_ROOT = r"D:\NETRA"

# All three BIRDSAI splits — adjust folder names to match what you downloaded
SPLITS = {
    "TrainReal":       os.path.join(NETRA_ROOT, "conservation_drones_train_real",        "TrainReal"),
    "TrainSimulation": os.path.join(NETRA_ROOT, "conservation_drones_train_simulation",  "TrainSimulation"),
    "TestReal":        os.path.join(NETRA_ROOT, "conservation_drones_testset",           "TestReal"),
}

# Skip splits whose folder doesn't exist yet (in case you only downloaded some)
SPLITS = {name: path for name, path in SPLITS.items() if os.path.isdir(path)}
print(f"Found splits: {list(SPLITS.keys())}\n")

# BIRDSAI CSV columns (0-indexed):
COL_FRAME = 0
COL_X     = 2
COL_Y     = 3
COL_W     = 4
COL_H     = 5
COL_CLASS = 6   # 0=human, 1=animal
PERSON_CLASS_VAL = 0

img_size_cache = {}


def to_yolo_bbox(x, y, w, h, img_w, img_h):
    """Convert absolute [x_min, y_min, w, h] → YOLO [x_c, y_c, w_n, h_n]."""
    x_c = (x + w / 2) / img_w
    y_c = (y + h / 2) / img_h
    w_n = w / img_w
    h_n = h / img_h
    # Clamp to [0, 1]
    x_c = max(0.0, min(1.0, x_c))
    y_c = max(0.0, min(1.0, y_c))
    w_n = max(0.001, min(1.0, w_n))
    h_n = max(0.001, min(1.0, h_n))
    return x_c, y_c, w_n, h_n


def get_frame_padding(seq_img_dir):
    """Determine the padding length for frame numbers by examining image filenames."""
    imgs = glob.glob(os.path.join(seq_img_dir, "*.jpg")) + \
           glob.glob(os.path.join(seq_img_dir, "*.png"))
    
    if not imgs:
        return 11  # default fallback
    
    # Get a sample filename
    sample = os.path.basename(imgs[0])
    # Example: 0000000010_0000000000_0000000000.jpg
    parts = sample.split('_')
    if len(parts) >= 3:
        # Get the frame part (last part before extension)
        frame_part = parts[-1].split('.')[0]
        # Return the length of the frame number padding
        return len(frame_part)
    
    return 11  # default fallback


def convert_split(split_name, split_root):
    annotations_dir = os.path.join(split_root, "annotations")
    images_dir      = os.path.join(split_root, "images")
    labels_dir      = os.path.join(split_root, "labels")

    csv_files = glob.glob(os.path.join(annotations_dir, "*.csv"))
    print(f"\n[{split_name}] Found {len(csv_files)} CSV files  →  labels → {labels_dir}")

    total_boxes = 0
    skipped_boxes = 0

    for csv_path in csv_files:
        seq_name = Path(csv_path).stem
        seq_img_dir = os.path.join(images_dir, seq_name)

        if not os.path.isdir(seq_img_dir):
            print(f"  [WARN] No image folder for {seq_name}, skipping.")
            continue

        frame_annotations = {}

        try:
            img_w, img_h = get_image_size(seq_name, seq_img_dir)
            # Determine frame number padding from actual images
            frame_padding = get_frame_padding(seq_img_dir)
            print(f"  [INFO] {seq_name}: using frame padding = {frame_padding} digits")
        except FileNotFoundError as e:
            print(f"  [WARN] {e}, skipping.")
            continue

        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or len(row) < 7:
                    continue
                try:
                    frame_id  = int(row[COL_FRAME].strip())
                    obj_class = int(row[COL_CLASS].strip())
                    x         = float(row[COL_X].strip())
                    y         = float(row[COL_Y].strip())
                    w         = float(row[COL_W].strip())
                    h         = float(row[COL_H].strip())
                except ValueError:
                    continue

                total_boxes += 1

                # ── FILTER: only keep persons ──
                if obj_class != PERSON_CLASS_VAL:
                    skipped_boxes += 1
                    continue

                x_c, y_c, w_n, h_n = to_yolo_bbox(x, y, w, h, img_w, img_h)
                yolo_line = f"0 {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}"
                frame_annotations.setdefault(frame_id, []).append(yolo_line)

        out_seq_dir = os.path.join(labels_dir, seq_name)
        os.makedirs(out_seq_dir, exist_ok=True)

        # Write label files matching image naming pattern with proper padding
        labels_written = 0
        for frame_id, lines in frame_annotations.items():
            # Format frame_id with the same padding as images
            padded_frame = str(frame_id).zfill(frame_padding)
            # Image pattern: seq_name_frame.jpg (where frame is zero-padded)
            txt_name = f"{seq_name}_{padded_frame}.txt"
            txt_path = os.path.join(out_seq_dir, txt_name)
            
            with open(txt_path, "w") as f:
                f.write("\n".join(lines) + "\n")
            labels_written += 1
            
            # Verify that corresponding image exists
            img_jpg = os.path.join(seq_img_dir, f"{seq_name}_{padded_frame}.jpg")
            img_png = os.path.join(seq_img_dir, f"{seq_name}_{padded_frame}.png")
            
            if not os.path.exists(img_jpg) and not os.path.exists(img_png):
                print(f"  [WARN] No image found for label {txt_name}")

        print(f"  ✓ {seq_name}: {sum(len(v) for v in frame_annotations.values())} person boxes "
              f"across {labels_written} frames")

    print(f"  [{split_name}] Total boxes: {total_boxes} | Skipped (non-person): {skipped_boxes}")
    return total_boxes, skipped_boxes


def get_image_size(seq_name, seq_img_dir):
    """Return (img_w, img_h) — checks cache first."""
    if seq_name in img_size_cache:
        return img_size_cache[seq_name]
    imgs = (glob.glob(os.path.join(seq_img_dir, "*.jpg")) +
            glob.glob(os.path.join(seq_img_dir, "*.png")))
    if not imgs:
        raise FileNotFoundError(f"No images found in {seq_img_dir}")
    with Image.open(imgs[0]) as im:
        size = im.size
    img_size_cache[seq_name] = size
    return size


def convert():
    grand_total = 0
    for split_name, split_root in SPLITS.items():
        t, _ = convert_split(split_name, split_root)
        grand_total += t

    print(f"\n{'='*50}")
    print(f"ALL SPLITS DONE — grand total boxes processed: {grand_total}")
    print(f"{'='*50}")


if __name__ == "__main__":
    convert()