"""
Preprocess BIRDSAI images with same pipeline as HiTUAV:
- Median Filter (kernel=3)
- CLAHE (clipLimit=2.0, tileGridSize=(8,8))

Run this BEFORE step3_finetune.py
"""

import cv2
import numpy as np
import os
import glob
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
from functools import partial

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
NETRA_ROOT = r"D:\NETRA"

SPLITS = {
    "TrainReal":       os.path.join(NETRA_ROOT, "conservation_drones_train_real", "TrainReal"),
    "TrainSimulation": os.path.join(NETRA_ROOT, "conservation_drones_train_simulation", "TrainSimulation"),
    "TestReal":        os.path.join(NETRA_ROOT, "conservation_drones_testset", "TestReal"),
}

# Preprocessing parameters (same as HiTUAV)
MEDIAN_KERNEL = 3
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

# Create output directories for preprocessed images
PREPROCESSED_DIR = os.path.join(NETRA_ROOT, "preprocessed")
os.makedirs(PREPROCESSED_DIR, exist_ok=True)


def preprocess_image(img_path, output_dir):
    """Apply Median Filter + CLAHE to a single image."""
    try:
        # Read image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # BIRDSAI is thermal IR (grayscale)
        if img is None:
            return f"Failed to read: {img_path}"
        
        # Step 1: Median Filter
        img_median = cv2.medianBlur(img, MEDIAN_KERNEL)
        
        # Step 2: CLAHE
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
        img_clahe = clahe.apply(img_median)
        
        # Convert back to 3-channel if needed (YOLO expects 3-channel)
        img_rgb = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2BGR)
        
        # Create output path preserving folder structure
        rel_path = os.path.relpath(img_path, NETRA_ROOT)
        out_path = os.path.join(output_dir, rel_path)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        
        # Save preprocessed image
        cv2.imwrite(out_path, img_rgb)
        
        return f"Processed: {rel_path}"
    
    except Exception as e:
        return f"Error processing {img_path}: {str(e)}"


def preprocess_split(split_name, split_root):
    """Preprocess all images in a split."""
    images_dir = os.path.join(split_root, "images")
    
    # Find all images
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(glob.glob(os.path.join(images_dir, "**", ext), recursive=True))
    
    print(f"\n[{split_name}] Found {len(image_files)} images to preprocess")
    
    # Create output directory for this split
    split_rel_path = os.path.relpath(split_root, NETRA_ROOT)
    output_dir = os.path.join(PREPROCESSED_DIR, split_rel_path)
    
    # Process images in parallel
    process_func = partial(preprocess_image, output_dir=output_dir)
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results = list(tqdm(
            executor.map(process_func, image_files),
            total=len(image_files),
            desc=f"Preprocessing {split_name}"
        ))
    
    # Print any errors
    errors = [r for r in results if r.startswith("Error")]
    if errors:
        print(f"\n  {len(errors)} errors encountered:")
        for e in errors[:5]:  # Show first 5 errors
            print(f"    {e}")
    
    return len(image_files)


def main():
    print("=" * 60)
    print("Preprocessing BIRDSAI dataset with HiTUAV pipeline")
    print(f"Median Filter: kernel={MEDIAN_KERNEL}")
    print(f"CLAHE: clipLimit={CLAHE_CLIP}, tileGridSize={CLAHE_TILE}")
    print("=" * 60)
    
    total_images = 0
    for split_name, split_root in SPLITS.items():
        if os.path.isdir(split_root):
            count = preprocess_split(split_name, split_root)
            total_images += count
    
    print(f"\n✅ Preprocessing complete! {total_images} images processed")
    print(f"Preprocessed images saved to: {PREPROCESSED_DIR}")
    
    # Update the dataset YAML to point to preprocessed images
    update_dataset_yaml()


def update_dataset_yaml():
    """Update birdsai_person.yaml to use preprocessed images."""
    yaml_path = os.path.join(NETRA_ROOT, "birdsai_person.yaml")
    train_txt = os.path.join(NETRA_ROOT, "birdsai_train.txt")
    val_txt = os.path.join(NETRA_ROOT, "birdsai_val.txt")
    
    # Read existing image lists
    with open(train_txt, 'r') as f:
        train_paths = f.read().strip().split('\n')
    with open(val_txt, 'r') as f:
        val_paths = f.read().strip().split('\n')
    
    # Update paths to preprocessed versions
    train_preprocessed = [p.replace(NETRA_ROOT, os.path.join(PREPROCESSED_DIR, '')) for p in train_paths]
    val_preprocessed = [p.replace(NETRA_ROOT, os.path.join(PREPROCESSED_DIR, '')) for p in val_paths]
    
    # Write new train/val txt files
    train_pre_txt = os.path.join(NETRA_ROOT, "birdsai_train_preprocessed.txt")
    val_pre_txt = os.path.join(NETRA_ROOT, "birdsai_val_preprocessed.txt")
    
    with open(train_pre_txt, 'w') as f:
        f.write('\n'.join(train_preprocessed) + '\n')
    with open(val_pre_txt, 'w') as f:
        f.write('\n'.join(val_preprocessed) + '\n')
    
    # Create updated YAML
    yaml_content = f"""# BIRDSAI Conservation Drones - Person-only fine-tune (Preprocessed)
# Train : TrainReal + TrainSimulation (with Median Filter + CLAHE)
# Val   : TestReal (held-out real footage, preprocessed)

train: {train_pre_txt.replace(chr(92), "/")}
val:   {val_pre_txt.replace(chr(92), "/")}

nc: 1

names:
  0: person
"""
    
    yaml_pre_path = os.path.join(NETRA_ROOT, "birdsai_person_preprocessed.yaml")
    with open(yaml_pre_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n📁 Updated dataset configuration:")
    print(f"  YAML: {yaml_pre_path}")
    print(f"  Train list: {train_pre_txt}")
    print(f"  Val list: {val_pre_txt}")


if __name__ == "__main__":
    main()