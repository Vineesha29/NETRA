from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np

def run_validation():
    # ──────────────────────────────────────────────
    # CONFIG
    # ──────────────────────────────────────────────
    MODEL_PATH = "D:/NETRA/runs/finetune_birdsai/yolov8np2_person_v12/weights/best.pt"            # ← your YOLOv8 weights
    DATA_YAML  = "D:/NETRA/birdsai_person.yaml"
    IMG_SIZE   = 640
    CONF       = 0.25
    IOU        = 0.5
    DEVICE     = "cuda"   # or "cpu"

    # ──────────────────────────────────────────────
    # VALIDATE
    # ──────────────────────────────────────────────
    model = YOLO(MODEL_PATH)

    metrics = model.val(
        data=DATA_YAML,
        split="val",
        imgsz=IMG_SIZE,
        conf=CONF,
        iou=IOU,
        device=DEVICE,
        save_json=True,
        plots=True,
        verbose=True,
        workers=0,        # ← also add this: disables multiprocessing entirely on Windows
    )

    # ──────────────────────────────────────────────
    # PRINT RESULTS
    # ──────────────────────────────────────────────
    f1 = 2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr + 1e-8)

    print("\n" + "="*50)
    print("  VALIDATION RESULTS — Conservation Drones")
    print("="*50)
    print(f"  Precision    : {metrics.box.mp:.4f}")
    print(f"  Recall       : {metrics.box.mr:.4f}")
    print(f"  mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"  F1 Score     : {f1:.4f}")
    print("="*50)

    # ──────────────────────────────────────────────
    # BAR CHART
    # ──────────────────────────────────────────────
    labels = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "F1"]
    values = [metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map, f1]
    colors = ["#4C9BE8", "#56C596", "#F4A261", "#E76F51", "#9B59B6"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("YOLOv8 — Conservation Drones TestReal Validation", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    plt.savefig("val_summary.png", dpi=150)
    plt.show()
    print("\nSaved → val_summary.png")


# ──────────────────────────────────────────────
# REQUIRED on Windows — prevents multiprocessing crash
# ──────────────────────────────────────────────
if __name__ == '__main__':
    run_validation()