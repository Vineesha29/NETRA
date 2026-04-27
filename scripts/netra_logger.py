"""
NETRA — netra_logger.py
Benchmark CSV logger for project report validation.
"""

import csv
import os
import time
from datetime import datetime
from typing import Optional
from netra_inference import InferenceResult

LOG_DIR     = r"D:\NETRA\logs"
LOG_FIELDS  = [
    "timestamp",
    "mode",
    "yolo_conf",
    "lat",
    "lon",
    "inference_ms",
    "pixel_offset",
    "target_confirmed",
    "num_detections",
]

class NeTraLogger:
    def __init__(self, log_dir: str = LOG_DIR):
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log_path = os.path.join(log_dir, f"netra_log_{ts}.csv")
        self._summary_path = os.path.join(log_dir, f"netra_summary_{ts}.txt")
        self._file = open(self._log_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=LOG_FIELDS)
        self._writer.writeheader()
        print(f"[Logger] Logging to: {self._log_path}")

        self._total_frames = 0
        self._total_detections = 0
        self._confirmed_frames = 0
        self._inference_times = []
        self._confidences = []
        self._pixel_offsets = []
        self._session_start = time.time()

    def log(self, result: Optional[InferenceResult], mode: str = "unknown") -> None:
        self._total_frames += 1
        if result is None or not result.detections:
            return

        self._total_detections += len(result.detections)
        if result.target_confirmed:
            self._confirmed_frames += 1

        if result.inference_ms > 0:
            self._inference_times.append(result.inference_ms)

        best = max(result.detections, key=lambda d: d.conf)
        self._confidences.append(best.conf)

        lat = result.oracle.lat if result.oracle else ""
        lon = result.oracle.lon if result.oracle else ""
        pixel_offset = result.oracle.pixel_offset if result.oracle else ""
        if pixel_offset != "":
            self._pixel_offsets.append(pixel_offset)

        row = {
            "timestamp": datetime.utcnow().isoformat(),
            "mode": mode,
            "yolo_conf": round(best.conf, 4),
            "lat": lat,
            "lon": lon,
            "inference_ms": result.inference_ms,
            "pixel_offset": pixel_offset,
            "target_confirmed": result.target_confirmed,
            "num_detections": len(result.detections),
        }
        self._writer.writerow(row)
        self._file.flush()

    def save_summary(self) -> None:
        elapsed = time.time() - self._session_start
        avg_ms = (sum(self._inference_times) / len(self._inference_times) if self._inference_times else 0)
        avg_conf = (sum(self._confidences) / len(self._confidences) if self._confidences else 0)
        avg_off = (sum(self._pixel_offsets) / len(self._pixel_offsets) if self._pixel_offsets else 0)

        lines = [
            "=" * 55,
            "NETRA — Session Benchmark Summary",
            "=" * 55,
            f"  Session duration        : {elapsed:.1f}s",
            f"  Total frames            : {self._total_frames}",
            f"  Frames with detection   : {len(self._confidences)}",
            f"  Total detections        : {self._total_detections}",
            f"  Frames with confirmed   : {self._confirmed_frames}  (target_confirmed=True)",
            f"",
            f"  Avg inference time      : {avg_ms:.1f}ms",
            f"  Avg YOLO conf           : {avg_conf:.4f}",
            f"  Avg pixel offset        : {avg_off:.2f}px  (projected vs. detection centre)",
            f"",
            f"  Log CSV                 : {self._log_path}",
            f"  Summary                 : {self._summary_path}",
            "=" * 55,
        ]
        for line in lines:
            print(line)
        with open(self._summary_path, 'w') as f:
            f.write("\n".join(lines))

    def close(self) -> None:
        self.save_summary()
        self._file.close()
        print("[Logger] Closed.")