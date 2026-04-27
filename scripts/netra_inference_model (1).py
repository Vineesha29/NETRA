"""
NETRA — netra_inference_model.py
Real YOLOv8 model inference using trained weights.
Drop-in replacement for netra_inference.py (body-axis projection version).

Model path: NETRA/runs/finetune_birdsai/weights/best.pt
Falls back to: NETRA/runs/stage2/weights/best.pt

Usage:
    engine = NeTraInference(drone, weights=r"D:\NETRA\runs\finetune_birdsai\weights\best.pt")
    result = engine.process_frame()
"""

import cv2
import numpy as np
import time
import math
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from collections import deque

# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────

IMAGE_WIDTH      = 640
IMAGE_HEIGHT     = 640
CAMERA_FOV_DEG   = 60.0

TEMPORAL_WINDOW  = 5        # sliding window size
TEMPORAL_THRESH  = 3        # min detections in window to confirm

CONF_THRESHOLD   = 0.35     # YOLO confidence threshold (lower = more detections)
IOU_THRESHOLD    = 0.45     # NMS IoU threshold
IMGSZ            = 640      # inference resolution

# Grayscale output to simulate thermal look
GRAYSCALE_OUTPUT = True

# Default model paths (tried in order)
DEFAULT_WEIGHTS_PRIMARY  = r"D:\NETRA\runs\finetune_birdsai\weights\best.pt"
DEFAULT_WEIGHTS_FALLBACK = r"D:\NETRA\runs\stage2\weights\best.pt"

# Class names from HIT-UAV / BirdSAI training
# Index 0 = person — adjust if your model has different class ordering
PERSON_CLASS_IDS = [0]       # class IDs treated as "person/poacher"
CLASS_NAMES = {
    0: "person",
    1: "car",
    2: "bicycle",
    3: "OtherVehicle",
}

# ─────────────────────────────────────────────────────────────────
# DATA CLASSES  (identical interface to original netra_inference.py)
# ─────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float = 0.0
    actor_name: str = "person"
    world_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self):
        self.cx = (self.x1 + self.x2) / 2
        self.cy = (self.y1 + self.y2) / 2


@dataclass
class OracleMatch:
    lat: float
    lon: float
    actor_name: str = "person"
    pixel_offset: float = 0.0


@dataclass
class InferenceResult:
    frame: np.ndarray
    detections: List[Detection]
    oracle: Optional[OracleMatch]
    target_confirmed: bool
    inference_ms: float
    timestamp: float
    temporal_count: int = 0


# ─────────────────────────────────────────────────────────────────
# CAMERA MATH — pixel → NED world ray (for GPS estimation)
# ─────────────────────────────────────────────────────────────────

def get_intrinsics():
    fov_rad = math.radians(CAMERA_FOV_DEG)
    fx = (IMAGE_WIDTH / 2.0) / math.tan(fov_rad / 2.0)
    fy = fx
    cx = IMAGE_WIDTH  / 2.0
    cy = IMAGE_HEIGHT / 2.0
    return fx, fy, cx, cy


def quaternion_to_R(q):
    """AirSim quaternion → 3×3 rotation matrix."""
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    return np.array([
        [1 - 2*(y*y + z*z),  2*(x*y - z*w),    2*(x*z + y*w)],
        [2*(x*y + z*w),      1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),      2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def pixel_to_world_ned(px, py, drone_kin, fx, fy, cx_i, cy_i, altitude_m):
    """
    Back-project a pixel (px, py) to an approximate NED world position
    assuming a flat ground plane at the given altitude below the drone.

    Returns (world_x, world_y, world_z) in NED metres, or None if geometry fails.
    """
    # Drone NED position
    drone_x = drone_kin.position.x_val
    drone_y = drone_kin.position.y_val
    drone_z = drone_kin.position.z_val          # negative = above ground

    # Ray in camera frame (normalised)
    ray_cam = np.array([
        (px - cx_i) / fx,
        (py - cy_i) / fy,
        1.0,
    ])

    # Rotate into body frame using drone orientation
    R = quaternion_to_R(drone_kin.orientation)
    # Camera is body-down: cam_z → body_z, cam_x → body_x, cam_y → body_y
    ray_body = ray_cam  # downward camera aligned with body axes
    ray_ned = R @ ray_body

    # Intersect with ground plane z = 0  (NED: ground is z=0)
    # drone_z + t * ray_ned[2] = 0   →   t = -drone_z / ray_ned[2]
    if abs(ray_ned[2]) < 1e-6:
        return None

    t = -drone_z / ray_ned[2]
    if t < 0:
        return None

    world_x = drone_x + t * ray_ned[0]
    world_y = drone_y + t * ray_ned[1]
    world_z = 0.0

    return (world_x, world_y, world_z)


def ned_to_gps(world_pos, home_geo):
    """Convert NED offset to approximate GPS coordinates."""
    import math as _m
    lat = home_geo.latitude  + world_pos[0] / 111111.0
    lon = home_geo.longitude + world_pos[1] / (111111.0 * _m.cos(_m.radians(home_geo.latitude)))
    return round(lat, 6), round(lon, 6)


def convert_to_grayscale(rgb_img):
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ─────────────────────────────────────────────────────────────────
# INFERENCE ENGINE
# ─────────────────────────────────────────────────────────────────

class NeTraInference:
    """
    Real YOLO inference engine.
    Identical public interface to the original body-axis projection version
    so netra_demo.py / netra_gui.py / netra_logger.py need zero changes.
    """

    def __init__(self, drone, weights: str = None):
        self.drone = drone
        self.fx, self.fy, self.cx_i, self.cy_i = get_intrinsics()

        # ── Load YOLO model ──────────────────────────────────────
        weights_path = weights or DEFAULT_WEIGHTS_PRIMARY
        self._model  = self._load_model(weights_path)

        self._temporal_buffer = deque(maxlen=TEMPORAL_WINDOW)
        self.target_confirmed = False

        print(f"[Inference] Intrinsics: fx={self.fx:.1f}  fov={CAMERA_FOV_DEG}°")
        print(f"[Inference] Conf threshold : {CONF_THRESHOLD}")
        print(f"[Inference] Temporal window: {TEMPORAL_WINDOW}  thresh={TEMPORAL_THRESH}")
        print(f"[Inference] Output         : {'Grayscale' if GRAYSCALE_OUTPUT else 'RGB'}")
        print("[Inference] Ready.")

    # ── Model loading ────────────────────────────────────────────

    def _load_model(self, weights_path: str):
        """Try to load YOLO weights; fall back gracefully."""
        import os

        # Try the given path first, then fallback path
        paths_to_try = [weights_path, DEFAULT_WEIGHTS_FALLBACK]

        for path in paths_to_try:
            if not os.path.isfile(path):
                print(f"[Inference] ✗ Weights not found: {path}")
                continue
            try:
                from ultralytics import YOLO
                model = YOLO(path)
                print(f"[Inference] ✓ Loaded model: {path}")

                # Warm-up pass so first real frame isn't slow
                dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
                model.predict(dummy, imgsz=IMGSZ, conf=CONF_THRESHOLD,
                              iou=IOU_THRESHOLD, verbose=False)
                print("[Inference] Warm-up pass done.")
                return model

            except Exception as e:
                print(f"[Inference] ✗ Failed to load {path}: {e}")

        # Complete fallback — no model available
        print("[Inference] ⚠ No valid weights found. Running in NO-DETECTION mode.")
        return None

    # ── Main per-frame call ──────────────────────────────────────

    def process_frame(self) -> Optional[InferenceResult]:
        t0 = time.time()

        # 1. Capture raw frame from AirSim
        raw = self.drone.capture_rgb_raw()

        # 2. Run YOLO
        detections = []
        inference_ms = 0.0

        if self._model is not None:
            t_inf = time.time()
            detections = self._run_yolo(raw)
            inference_ms = (time.time() - t_inf) * 1000
        else:
            # No model loaded — return empty result so pipeline keeps running
            time.sleep(0.01)
            inference_ms = 10.0

        # 3. Update temporal confirmation buffer
        self._temporal_buffer.append(len(detections) > 0)
        self.target_confirmed = (
            len(self._temporal_buffer) == TEMPORAL_WINDOW and
            sum(self._temporal_buffer) >= TEMPORAL_THRESH
        )
        temporal_count = sum(self._temporal_buffer)

        # 4. Back-project best detection → world NED → GPS
        oracle = None
        if detections:
            best = detections[0]    # highest-confidence detection
            try:
                drone_kin   = self.drone.get_pose()
                world_pos   = pixel_to_world_ned(
                    best.cx, best.cy,
                    drone_kin,
                    self.fx, self.fy, self.cx_i, self.cy_i,
                    self.drone.current_alt,
                )
                if world_pos:
                    # Store world position on the detection for tracking
                    best.world_pos = world_pos
                    # Update drone's track target (x, y NED)
                    self.drone.track_target = (world_pos[0], world_pos[1])

                    home = self.drone.client.getHomeGeoPoint()
                    lat, lon = ned_to_gps(world_pos, home)
                    oracle = OracleMatch(
                        lat=lat,
                        lon=lon,
                        actor_name=best.actor_name,
                        pixel_offset=math.hypot(
                            best.cx - IMAGE_WIDTH  / 2,
                            best.cy - IMAGE_HEIGHT / 2,
                        ),
                    )
                else:
                    self.drone.track_target = None
            except Exception as e:
                print(f"[Inference] ⚠ GPS projection failed: {e}")
                self.drone.track_target = None
        else:
            self.drone.track_target = None

        # 5. Build display frame (grayscale or RGB)
        display = convert_to_grayscale(raw) if GRAYSCALE_OUTPUT else raw.copy()
        if detections:
            display = self._draw_detections(display, detections)

        return InferenceResult(
            frame=display,
            detections=detections,
            oracle=oracle,
            target_confirmed=self.target_confirmed,
            inference_ms=round(inference_ms, 1),
            timestamp=t0,
            temporal_count=temporal_count,
        )

    # ── YOLO runner ──────────────────────────────────────────────

    def _run_yolo(self, frame: np.ndarray) -> List[Detection]:
        """Run YOLOv8 inference and return Detection list sorted by confidence."""
        try:
            results = self._model.predict(
                frame,
                imgsz=IMGSZ,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                verbose=False,
            )
        except Exception as e:
            print(f"[Inference] ⚠ YOLO predict failed: {e}")
            return []

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf   = float(boxes.conf[i].item())
                xyxy   = boxes.xyxy[i].cpu().numpy()

                x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])

                # Only care about person-class detections
                # Remove this filter if you want all classes
                if cls_id not in PERSON_CLASS_IDS:
                    continue

                label = CLASS_NAMES.get(cls_id, f"class_{cls_id}")

                det = Detection(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    conf=round(conf, 2),
                    actor_name=label,
                    world_pos=(0.0, 0.0, 0.0),   # filled in later via back-projection
                )
                detections.append(det)

        # Sort by confidence descending
        detections.sort(key=lambda d: d.conf, reverse=True)
        return detections

    # ── Annotation ───────────────────────────────────────────────

    def _draw_detections(self, img: np.ndarray, detections: List[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1 = int(det.x1), int(det.y1)
            x2, y2 = int(det.x2), int(det.y2)

            # Red if confirmed, yellow if not yet confirmed
            colour       = (0, 0, 255) if self.target_confirmed else (0, 255, 255)
            text_colour  = (255, 255, 255)

            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)

            label = f"{'[CONFIRMED] ' if self.target_confirmed else ''}{det.actor_name} {det.conf:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - lh - 6), (x1 + lw, y1), colour, -1)
            cv2.putText(img, label, (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_colour, 1, cv2.LINE_AA)

            cv2.drawMarker(img, (int(det.cx), int(det.cy)),
                           text_colour, markerType=cv2.MARKER_CROSS, thickness=1)
        return img

    # ── Utility ──────────────────────────────────────────────────

    def reset_temporal(self):
        """Call this when switching out of track mode."""
        self._temporal_buffer.clear()
        self.target_confirmed = False
        self.drone.track_target = None
