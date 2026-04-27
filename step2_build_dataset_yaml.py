"""
STEP 2: Build train/val split and write dataset.yaml

Split strategy:
  TRAIN  = TrainReal (labelled frames) + TrainSimulation (labelled frames)
  VAL    = TestReal  (held-out real footage — NEVER train on this)

Usage:
    python step2_build_dataset_yaml.py
"""

import os
import glob
import random
from pathlib import Path

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
NETRA_ROOT = r"D:\NETRA"

SPLIT_ROOTS = {
    "TrainReal":       os.path.join(NETRA_ROOT, "conservation_drones_train_real",       "TrainReal"),
    "TrainSimulation": os.path.join(NETRA_ROOT, "conservation_drones_train_simulation", "TrainSimulation"),
    "TestReal":        os.path.join(NETRA_ROOT, "conservation_drones_testset",          "TestReal"),
}

# Skip splits that haven't been downloaded
SPLIT_ROOTS = {k: v for k, v in SPLIT_ROOTS.items() if os.path.isdir(v)}
print(f"Found splits: {list(SPLIT_ROOTS.keys())}\n")

YAML_OUT   = os.path.join(NETRA_ROOT, "birdsai_person.yaml")
TRAIN_LIST = os.path.join(NETRA_ROOT, "birdsai_train.txt")
VAL_LIST   = os.path.join(NETRA_ROOT, "birdsai_val.txt")

FALLBACK_TRAIN_SPLIT = 0.85
RANDOM_SEED = 42

# ──────────────────────────────────────────────

def find_image_for_label(label_path, images_dir):
    stem    = Path(label_path).stem
    seq_dir = os.path.join(images_dir, Path(label_path).parent.name)
    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = os.path.join(seq_dir, stem + ext)
        if os.path.isfile(candidate):
            return candidate
    return None


def collect_images(split_name, split_root):
    labels_dir = os.path.join(split_root, "labels")
    images_dir = os.path.join(split_root, "images")

    if not os.path.isdir(labels_dir):
        print(f"  [WARN] No labels/ folder for {split_name} — did you run step1? Skipping.")
        return []

    label_files = glob.glob(os.path.join(labels_dir, "**", "*.txt"), recursive=True)
    paired = []
    missing = 0
    for lf in label_files:
        img = find_image_for_label(lf, images_dir)
        if img:
            paired.append(img)
        else:
            missing += 1

    print(f"  [{split_name}] {len(paired)} image-label pairs matched  ({missing} unmatched labels)")
    return paired


def build():
    random.seed(RANDOM_SEED)

    train_imgs = []
    val_imgs   = []
    has_test_real = "TestReal" in SPLIT_ROOTS

    for split_name, split_root in SPLIT_ROOTS.items():
        imgs = collect_images(split_name, split_root)
        if split_name == "TestReal":
            val_imgs.extend(imgs)
        else:
            train_imgs.extend(imgs)

    if not has_test_real:
        print("\n  [INFO] TestReal not found — using 85/15 split of training data for val.")
        random.shuffle(train_imgs)
        split_idx  = int(len(train_imgs) * FALLBACK_TRAIN_SPLIT)
        val_imgs   = train_imgs[split_idx:]
        train_imgs = train_imgs[:split_idx]

    random.shuffle(train_imgs)

    with open(TRAIN_LIST, "w") as f:
        f.write("\n".join(train_imgs) + "\n")
    with open(VAL_LIST, "w") as f:
        f.write("\n".join(val_imgs) + "\n")

    print(f"\nTrain images : {len(train_imgs):>6}  ->  {TRAIN_LIST}")
    print(f"Val   images : {len(val_imgs):>6}  ->  {VAL_LIST}")

    yaml_content = f"""# BIRDSAI Conservation Drones - Person-only fine-tune
# Train : TrainReal + TrainSimulation
# Val   : TestReal (held-out real footage)

train: {TRAIN_LIST.replace(chr(92), "/")}
val:   {VAL_LIST.replace(chr(92), "/")}

nc: 1

names:
  0: person
"""
    with open(YAML_OUT, "w") as f:
        f.write(yaml_content)

    print(f"\nDataset YAML written -> {YAML_OUT}")
    print("\nReady for Step 3 (training)!")


if __name__ == "__main__":
    build()