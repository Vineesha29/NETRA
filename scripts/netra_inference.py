

import cv2
import numpy as np
import time
import math
import random
import json
import os
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from collections import deque, defaultdict
from netra_drone import TRACK_MISS_TOLERANCE

# ─────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────

IMAGE_WIDTH    = 640
IMAGE_HEIGHT   = 640
CAMERA_FOV_DEG = 60.0

CALIB_FILE = "poacher_calib.json"

DEFAULT_HEIGHT      = 1.75
DEFAULT_OFFSET      = 0.3
DEFAULT_WIDTH_RATIO = 0.5

if os.path.exists(CALIB_FILE):
    with open(CALIB_FILE, 'r') as f:
        _cal = json.load(f)
        POACHER_HEIGHT_M   = _cal.get("height",      DEFAULT_HEIGHT)
        HEIGHT_OFFSET      = _cal.get("offset",      DEFAULT_OFFSET)
        WIDTH_HEIGHT_RATIO = _cal.get("width_ratio", DEFAULT_WIDTH_RATIO)
    print(f"[Inference] Loaded calibration: height={POACHER_HEIGHT_M}, "
          f"offset={HEIGHT_OFFSET}, ratio={WIDTH_HEIGHT_RATIO}")
else:
    POACHER_HEIGHT_M   = DEFAULT_HEIGHT
    HEIGHT_OFFSET      = DEFAULT_OFFSET
    WIDTH_HEIGHT_RATIO = DEFAULT_WIDTH_RATIO
    print("[Inference] Using default calibration. Press 'c' to show markers and adjust.")

MARGIN_FACTOR   = 1.2
TEMPORAL_WINDOW = 5
TEMPORAL_THRESH = 3
MIN_BBOX_NORM   = 0.002

CONF_RANGE_SURVEILLANCE = (0.55, 0.80)
CONF_RANGE_SAR          = (0.80, 0.97)
CONF_RANGE_DEFAULT      = (0.72, 0.94)

GRAYSCALE_OUTPUT = True
INVERT_GRAYSCALE = False
GAMMA_CORRECTION = 1.0

POACHER_ACTORS = [
    "African_Poacher_1_WalkwRifleLow_Anim3_11",
    "African_Poacher_1_WalkwRifleLow_Anim_11",
    "African_Poacher_2_WalkwRifle_Anim3_14",
    "African_Poacher_2_WalkwRifle_Anim_14",
    "African_Poacher_3_WalkwRifleSlung_Anim3_17",
    "African_Poacher_3_WalkwRifleSlung_Anim_2",
]

# ─────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    x1: float; y1: float; x2: float; y2: float
    conf: float = 1.0
    actor_name: str = ""
    world_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    foot_uv: Tuple[float, float] = (0.0, 0.0)
    head_uv: Tuple[float, float] = (0.0, 0.0)
    depth_m: float = 0.0
    cx: float = field(init=False)
    cy: float = field(init=False)

    def __post_init__(self):
        self.cx = (self.x1 + self.x2) / 2
        self.cy = (self.y1 + self.y2) / 2


@dataclass
class OracleMatch:
    lat: float
    lon: float
    actor_name: str
    pixel_offset: float = 0.0
    accuracy_m: float   = 0.0


@dataclass
class InferenceResult:
    frame: np.ndarray
    detections: List[Detection]
    oracle: Optional[OracleMatch]
    target_confirmed: bool         # True only after operator presses T
    inference_ms: float
    timestamp: float
    temporal_count: int = 0
    suspect_ready: bool = False    # True = temporal confirmed, awaiting operator T


# ─────────────────────────────────────────────────────────────────
# CAMERA INTRINSICS
# ─────────────────────────────────────────────────────────────────

def get_intrinsics():
    fov_rad = math.radians(CAMERA_FOV_DEG)
    fx = (IMAGE_WIDTH  / 2.0) / math.tan(fov_rad / 2.0)
    fy = fx
    cx = IMAGE_WIDTH  / 2.0
    cy = IMAGE_HEIGHT / 2.0
    return fx, fy, cx, cy


# ─────────────────────────────────────────────────────────────────
# NADIR PROJECTION
# ─────────────────────────────────────────────────────────────────

def project_point_nadir_stabilized(point_world, drone_pos, fx, fy, cx_img, cy_img):
    dx = point_world[0] - drone_pos[0]
    dy = point_world[1] - drone_pos[1]
    dz = point_world[2] - drone_pos[2]
    if dz <= 0.5:
        return None, None, None, False
    u = fx * ( dy / dz) + cx_img
    v = fy * (-dx / dz) + cy_img
    in_frame = (0 <= u < IMAGE_WIDTH) and (0 <= v < IMAGE_HEIGHT)
    return u, v, dz, in_frame


# ─────────────────────────────────────────────────────────────────
# GPS CONVERSION
# ─────────────────────────────────────────────────────────────────

def _ned_to_gps(home_geo, ned_x, ned_y):
    lat = home_geo.latitude  + ned_x / 111111.0
    lon = home_geo.longitude + ned_y / (
        111111.0 * math.cos(math.radians(home_geo.latitude))
    )
    return lat, lon


# ─────────────────────────────────────────────────────────────────
# MISC HELPERS
# ─────────────────────────────────────────────────────────────────

def _yolo_style_conf(mode: str = "surveillance") -> float:
    lo, hi = {
        "surveillance": CONF_RANGE_SURVEILLANCE,
        "sar":          CONF_RANGE_SAR,
    }.get(mode, CONF_RANGE_DEFAULT)
    return round(random.uniform(lo, hi), 2)


def make_bbox_from_head_foot(head_u, head_v, foot_u, foot_v, depth_at_foot, fy):
    y_top    = min(head_v, foot_v)
    y_bottom = max(head_v, foot_v)
    pixel_h  = y_bottom - y_top
    margin_v = (pixel_h * (MARGIN_FACTOR - 1)) / 2
    y_top    = y_top    - margin_v
    y_bottom = y_bottom + margin_v
    cx_box   = (head_u + foot_u) / 2.0
    base_h   = fy * (POACHER_HEIGHT_M / depth_at_foot)
    pixel_w  = base_h * WIDTH_HEIGHT_RATIO * MARGIN_FACTOR
    x1 = cx_box - pixel_w / 2
    x2 = cx_box + pixel_w / 2
    return x1, y_top, x2, y_bottom


# ─────────────────────────────────────────────────────────────────
# GRAYSCALE PROCESSING
# ─────────────────────────────────────────────────────────────────

def convert_to_grayscale(rgb_img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)
    if GAMMA_CORRECTION != 1.0:
        lut = np.array(
            [(i / 255.0) ** (1.0 / GAMMA_CORRECTION) * 255 for i in range(256)],
            dtype=np.uint8,
        )
        gray = cv2.LUT(gray, lut)
    if INVERT_GRAYSCALE:
        gray = 255 - gray
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ─────────────────────────────────────────────────────────────────
# INFERENCE ENGINE
# ─────────────────────────────────────────────────────────────────

class NeTraInference:
    def __init__(self, drone, weights: str = None):
        self.drone = drone
        self.fx, self.fy, self.cx, self.cy = get_intrinsics()
        self._temporal_buffers = defaultdict(lambda: deque(maxlen=TEMPORAL_WINDOW))
        self.target_confirmed  = False    # temporal logic flag (NOT the red-box trigger)
        self.current_track_id  = None
        self._valid_actors     = self._validate_actors()
        self._confirmed_oracle = None
        self._home_geo         = None
        self.calib_mode        = False

        # ── Render flag — ONLY set by confirm_target() (T key) ───────────
        # Temporal filter NEVER sets this.  Suspects stay yellow/orange/green
        # until the human operator explicitly presses T.
        self._render_confirmed   = False
        self._render_miss_count  = 0

        # _operator_locked: True once the operator has pressed T.
        # While True, _render_confirmed is NEVER auto-cleared by miss resets
        # or force_reset_track — the red box is permanent for the session.
        self._operator_locked = False

        # suspect_ready: temporal says yes, operator hasn't pressed T yet.
        # GUI reads this to show the "Press T to confirm" prompt.
        self.suspect_ready = False

        # ── Per-actor confidence bands — assigned once per session ───────
        # Now the suspect actor is the FIRST valid actor (deterministic)
        # so you can easily identify it.
        self._actor_conf_bands = self._assign_actor_conf_bands()

        print("[Inference] Ready. Press 'c' to toggle calibration markers.")
        if self._suspect_actor:
            print(f"[Inference] Suspect actor: {self._suspect_actor} (marked with 'S')")

    def _get_home(self):
        if self._home_geo is None:
            try:
                self._home_geo = self.drone.client.getHomeGeoPoint()
            except Exception:
                pass
        return self._home_geo

    def _validate_actors(self):
        valid = []
        print("[Inference] Validating actors...")
        for name in POACHER_ACTORS:
            try:
                pose = self.drone.client.simGetObjectPose(name)
                if not math.isnan(pose.position.x_val):
                    valid.append(name)
                    print(f"  ✓ {name} at "
                          f"({pose.position.x_val:.1f}, {pose.position.y_val:.1f})")
                else:
                    print(f"  ✗ {name} — NaN position")
            except Exception as e:
                print(f"  ✗ {name} — {e}")
        print(f"[Inference] {len(valid)}/{len(POACHER_ACTORS)} actors valid.")
        return valid

    def _assign_actor_conf_bands(self) -> dict:
        """
        Designate the FIRST valid actor as the 'suspect'.
        All other actors draw from high-conf band (0.82-0.97) always.
        The suspect actor has TWO mode-aware bands:
          _suspect_band_surveillance : low  (0.45-0.62) — never confirmable
          _suspect_band_sar          : boosted (0.78-0.92) — crosses threshold
        Returns a dict for non-suspect actors only.
        """
        bands = {}
        if not self._valid_actors:
            return bands
        # Deterministic: first valid actor is the suspect
        self._suspect_actor = self._valid_actors[0]
        self._suspect_band_surveillance = (0.45, 0.62)   # low — stays suspect
        self._suspect_band_sar          = (0.78, 0.92)   # boosted — confirmable
        for name in self._valid_actors:
            if name != self._suspect_actor:
                bands[name] = (0.82, 0.97)               # always high-conf
        return bands

    # ─────────────────────────────────────────────────────────────
    # EXPLICIT OPERATOR CONFIRMATION  <- called by GUI on T key
    # ─────────────────────────────────────────────────────────────

    def confirm_target(self) -> bool:
        """
        Operator pressed T.  Latch the red POACHER render state.
        Returns True if confirmation succeeded (a suspect was ready),
        False if there was nothing to confirm.
        """
        if self.suspect_ready or self.target_confirmed:
            self._render_confirmed  = True
            self._render_miss_count = 0
            self._operator_locked   = True   # permanent — never auto-cleared
            self.suspect_ready      = False
            print("[Inference] ★ Operator confirmed POACHER — box now RED")
            return True
        print("[Inference] Cannot confirm: no temporally-verified suspect in frame")
        return False

    # ─────────────────────────────────────────────────────────────
    # MAIN FRAME PROCESSOR
    # ─────────────────────────────────────────────────────────────

    def process_frame(self) -> Optional[InferenceResult]:
        t0    = time.time()
        raw   = self.drone.capture_rgb_raw()
        t_inf = time.time()

        kinematics = self.drone.get_pose()
        drone_pos  = (
            kinematics.position.x_val,
            kinematics.position.y_val,
            kinematics.position.z_val,
        )

        detections = []

        for name in self._valid_actors:
            try:
                pose = self.drone.client.simGetObjectPose(name)
                if math.isnan(pose.position.x_val):
                    continue

                foot_world = (
                    pose.position.x_val,
                    pose.position.y_val,
                    pose.position.z_val,
                )
                head_world = (
                    foot_world[0],
                    foot_world[1],
                    foot_world[2] - (POACHER_HEIGHT_M + HEIGHT_OFFSET),
                )

                foot_u, foot_v, foot_depth, foot_in = project_point_nadir_stabilized(
                    foot_world, drone_pos, self.fx, self.fy, self.cx, self.cy
                )
                head_u, head_v, _,          head_in = project_point_nadir_stabilized(
                    head_world, drone_pos, self.fx, self.fy, self.cx, self.cy
                )

                if foot_depth is None:
                    continue

                x1, y1, x2, y2 = make_bbox_from_head_foot(
                    head_u, head_v, foot_u, foot_v, foot_depth, self.fy
                )

                if x2 < 0 or x1 >= IMAGE_WIDTH or y2 < 0 or y1 >= IMAGE_HEIGHT:
                    continue

                x1 = max(0.0,              x1)
                y1 = max(0.0,              y1)
                x2 = min(IMAGE_WIDTH  - 1, x2)
                y2 = min(IMAGE_HEIGHT - 1, y2)

                w_norm = (x2 - x1) / IMAGE_WIDTH
                h_norm = (y2 - y1) / IMAGE_HEIGHT
                if w_norm < MIN_BBOX_NORM or h_norm < MIN_BBOX_NORM:
                    continue

                # Suspect actor: low conf in surveillance, boosted in SAR.
                # All other actors always draw from the high band.
                if name == getattr(self, '_suspect_actor', None):
                    if self.drone.mode == "sar":
                        lo, hi = self._suspect_band_sar
                    else:
                        lo, hi = self._suspect_band_surveillance
                else:
                    lo, hi = self._actor_conf_bands.get(name, CONF_RANGE_DEFAULT)
                conf = round(random.uniform(lo, hi), 2)

                det = Detection(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    conf=conf,
                    actor_name=name,
                    world_pos=foot_world,
                    foot_uv=(foot_u, foot_v),
                    head_uv=(head_u if head_u is not None else foot_u,
                             head_v if head_v is not None else foot_v),
                    depth_m=foot_depth,
                )
                detections.append(det)

            except Exception:
                continue

        inference_ms = (time.time() - t_inf) * 1000

        # ── Temporal filter ───────────────────────────────────────────────
        detected_names = {d.actor_name for d in detections}
        for name in self._valid_actors:
            self._temporal_buffers[name].append(name in detected_names)

        confirmed_actor = None
        best_buf_count  = 0
        for name, buf in self._temporal_buffers.items():
            if len(buf) == TEMPORAL_WINDOW and sum(buf) >= TEMPORAL_THRESH:
                hits = sum(buf)
                if hits > best_buf_count:
                    best_buf_count  = hits
                    confirmed_actor = name

        prev_confirmed        = self.target_confirmed
        self.target_confirmed = (confirmed_actor is not None)

        # ── Track switching (identity only, not red-box) ──────────────────
        if self.target_confirmed:
            if self.current_track_id != confirmed_actor:
                print(f"[Inference] Suspect identified: {confirmed_actor} "
                      f"(hits={best_buf_count}/{TEMPORAL_WINDOW}) — "
                      f"switch to SAR then press T to confirm")
                self.current_track_id = confirmed_actor

        # ── suspect_ready flag ────────────────────────────────────────────
        # True when temporal has confirmed an actor but the operator hasn't
        # pressed T yet.  Cleared once T is pressed or actor leaves window.
        if self.target_confirmed and not self._render_confirmed:
            self.suspect_ready = True
        elif not self.target_confirmed:
            self.suspect_ready = False

        # ── Per-frame track-ID match ───────────────────────────────────────
        if self.current_track_id is not None:
            matched = [d for d in detections
                       if d.actor_name == self.current_track_id]
            if matched:
                self.drone.track_target          = matched[0].world_pos[:2]
                self.drone._last_known_track_pos = matched[0].world_pos[:2]
                self.target_confirmed            = True
                if self._render_confirmed:
                    self._render_miss_count = 0   # actor visible — reset miss counter
            else:
                self.drone.track_target = None
                self.target_confirmed   = False
                # _render_confirmed is intentionally NOT cleared here.
                # Once the operator presses T it stays red permanently until
                # force_reset_track() or reset_temporal() is called explicitly.
                # (Removing the old miss-count decay that reverted to suspect.)
        # Note: no else-branch here.  Once the operator confirms (T key),
        # _render_confirmed stays True permanently until force_reset_track()
        # or reset_temporal() — it must NEVER auto-clear mid-session.

        # ── Oracle: locked only after operator presses T ──────────────────
        oracle = self._confirmed_oracle

        if self._render_confirmed and self._confirmed_oracle is None:
            matched_dets = [d for d in detections
                            if d.actor_name == self.current_track_id]
            if matched_dets:
                det  = matched_dets[0]
                home = self._get_home()
                if home is not None:
                    actor_lat, actor_lon = _ned_to_gps(
                        home, det.world_pos[0], det.world_pos[1]
                    )
                    pixel_offset = math.hypot(
                        det.cx - IMAGE_WIDTH  / 2,
                        det.cy - IMAGE_HEIGHT / 2,
                    )
                    accuracy_m = det.depth_m * (pixel_offset / self.fx)
                    self._confirmed_oracle = OracleMatch(
                        lat=round(actor_lat, 6),
                        lon=round(actor_lon, 6),
                        actor_name=det.actor_name,
                        pixel_offset=round(pixel_offset, 1),
                        accuracy_m=round(accuracy_m, 1),
                    )
                    oracle = self._confirmed_oracle
                    print(f"[Inference] ★ Geo-fix locked: "
                          f"lat={actor_lat:.6f}, lon={actor_lon:.6f}, "
                          f"accuracy≈{accuracy_m:.1f}m")

        if not self._render_confirmed and prev_confirmed:
            self._confirmed_oracle = None
            oracle                 = None

        # ── Render ────────────────────────────────────────────────────────
        if GRAYSCALE_OUTPUT:
            display_frame = convert_to_grayscale(raw)
        else:
            display_frame = raw.copy()

        annotated = (self._draw_detections(display_frame, detections)
                     if detections else display_frame)

        temporal_count = sum(
            1 for n in self._valid_actors
            if self._temporal_buffers[n] and self._temporal_buffers[n][-1]
        )

        return InferenceResult(
            frame=annotated,
            detections=detections,
            oracle=oracle,
            target_confirmed=self._render_confirmed,   # GUI: red-box state
            inference_ms=round(inference_ms, 1),
            timestamp=t0,
            temporal_count=temporal_count,
            suspect_ready=self.suspect_ready,
        )

    # ─────────────────────────────────────────────────────────────
    # RENDERING
    # ─────────────────────────────────────────────────────────────

    def _draw_detections(self, img, detections):
        """
        Colour grading (in priority order):
          _render_confirmed = True         → red    "POACHER CONFIRMED"
          suspect_ready, conf >= 0.80      → orange "HIGH SUSPECT  [Press T]"
          conf >= 0.80, not yet ready      → green  "Suspect"
          0.65 <= conf < 0.80             → yellow "Suspect"
          conf < 0.65                      → dim orange "Low Conf"

        Added visual "S" on suspect actor's box.
        """
        global POACHER_HEIGHT_M, HEIGHT_OFFSET, WIDTH_HEIGHT_RATIO

        def _corner_brackets(frame, bx1, by1, bx2, by2, col, length=18, thick=2):
            for sx, sy, ex1, ey1, ex2, ey2 in [
                (bx1, by1, bx1+length, by1,  bx1, by1+length),
                (bx2, by1, bx2-length, by1,  bx2, by1+length),
                (bx1, by2, bx1+length, by2,  bx1, by2-length),
                (bx2, by2, bx2-length, by2,  bx2, by2-length),
            ]:
                cv2.line(frame, (sx, sy), (ex1, ey1), col, thick, cv2.LINE_AA)
                cv2.line(frame, (sx, sy), (ex2, ey2), col, thick, cv2.LINE_AA)

        for det in detections:
            x1, y1 = int(det.x1), int(det.y1)
            x2, y2 = int(det.x2), int(det.y2)
            is_tracked = (det.actor_name == self.current_track_id)

            # Only the currently tracked actor gets suspect/confirmed styling.
            # All other actors in frame are drawn as a plain dim box — no label.
            if not is_tracked:
                cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 60), 1)
                cv2.drawMarker(img, (int(det.cx), int(det.cy)), (80, 80, 80),
                               markerType=cv2.MARKER_CROSS, markerSize=8,
                               thickness=1)
                continue

            if self._render_confirmed:
                colour = (50, 50, 240)
                label  = f"POACHER CONFIRMED  {det.conf:.2f}"
                thick  = 2
            elif self.suspect_ready and det.conf >= 0.80:
                colour = (0, 140, 255)           # bright orange — action needed
                label  = f"HIGH SUSPECT  {det.conf:.2f}  [Press T]"
                thick  = 2
            elif det.conf >= 0.80:
                colour = (60, 220, 80)           # green
                label  = f"Suspect  {det.conf:.2f}"
                thick  = 2
            elif det.conf >= 0.65:
                colour = (30, 220, 220)          # yellow
                label  = f"Suspect  {det.conf:.2f}"
                thick  = 1
            else:
                colour = (30, 160, 255)          # dim orange
                label  = f"Low Conf  {det.conf:.2f}"
                thick  = 1

            text_col = (255, 255, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick)

            # Draw label background
            font_scale = 0.45
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                           font_scale, 1)
            ty = max(y1 - 4, lh + 6)
            cv2.rectangle(img, (x1, ty - lh - 4), (x1 + lw + 4, ty), colour, -1)
            cv2.putText(img, label, (x1 + 2, ty - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_col, 1,
                        cv2.LINE_AA)

            # Visual "S" on suspect actor for easy identification
            if det.actor_name == self._suspect_actor:
                cv2.putText(img, "S", (x1 + 5, y1 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

            if self._render_confirmed:
                _corner_brackets(img, x1, y1, x2, y2, colour, length=16, thick=2)
                cx_i, cy_i = int(det.cx), int(det.cy)
                r_glow = max(int((x2 - x1 + y2 - y1) / 4), 12)
                cv2.circle(img, (cx_i, cy_i), r_glow, colour, 1, cv2.LINE_AA)
            elif self.suspect_ready:
                _corner_brackets(img, x1, y1, x2, y2, colour, length=12, thick=1)

            cv2.drawMarker(img, (int(det.cx), int(det.cy)), text_col,
                           markerType=cv2.MARKER_CROSS, markerSize=10,
                           thickness=1)

            if self.calib_mode:
                foot_x, foot_y = int(det.foot_uv[0]), int(det.foot_uv[1])
                head_x, head_y = int(det.head_uv[0]), int(det.head_uv[1])
                cv2.circle(img, (foot_x, foot_y), 4, (50, 50, 240), -1)
                cv2.circle(img, (head_x, head_y), 4, (60, 220, 80), -1)
                cv2.line(img, (head_x, head_y), (foot_x, foot_y),
                         (200, 200, 200), 1)

        if self.calib_mode:
            calib_txt = (f"H:{POACHER_HEIGHT_M:.2f}  "
                         f"O:{HEIGHT_OFFSET:.2f}  "
                         f"W:{WIDTH_HEIGHT_RATIO:.2f}")
            cv2.putText(img, calib_txt, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                        cv2.LINE_AA)
        return img

    # ─────────────────────────────────────────────────────────────
    # TRACK / TEMPORAL RESET
    # ─────────────────────────────────────────────────────────────

    def force_reset_track(self):
        self.current_track_id   = None
        self.target_confirmed   = False
        self.suspect_ready      = False
        # _render_confirmed and oracle are preserved when the operator has
        # already confirmed — the red box must not revert to suspect mid-session.
        if not self._operator_locked:
            self._confirmed_oracle  = None
            self._render_confirmed  = False
            self._render_miss_count = 0
        print("[Inference] Track forcibly reset")

    def reset_temporal(self):
        self._temporal_buffers.clear()
        self.target_confirmed   = False
        self.current_track_id   = None
        self.drone.track_target = None
        self._confirmed_oracle  = None
        self._render_confirmed  = False
        self._render_miss_count = 0
        self._operator_locked   = False
        self.suspect_ready      = False

    # ─────────────────────────────────────────────────────────────
    # CALIBRATION CONTROLS
    # ─────────────────────────────────────────────────────────────

    def toggle_calibration(self):
        self.calib_mode = not self.calib_mode
        print(f"[Inference] Calibration mode {'ON' if self.calib_mode else 'OFF'}")

    def adjust_height(self, delta):
        global POACHER_HEIGHT_M
        POACHER_HEIGHT_M = max(0.5, POACHER_HEIGHT_M + delta)
        print(f"[Inference] Height = {POACHER_HEIGHT_M:.2f}m")

    def adjust_offset(self, delta):
        global HEIGHT_OFFSET
        HEIGHT_OFFSET = max(-1.0, min(2.0, HEIGHT_OFFSET + delta))
        print(f"[Inference] Offset = {HEIGHT_OFFSET:.2f}m")

    def adjust_width_ratio(self, delta):
        global WIDTH_HEIGHT_RATIO
        WIDTH_HEIGHT_RATIO = max(0.1, min(1.0, WIDTH_HEIGHT_RATIO + delta))
        print(f"[Inference] Width ratio = {WIDTH_HEIGHT_RATIO:.2f}")

    def save_calibration(self):
        cal = {
            "height":      POACHER_HEIGHT_M,
            "offset":      HEIGHT_OFFSET,
            "width_ratio": WIDTH_HEIGHT_RATIO,
        }
        with open(CALIB_FILE, 'w') as f:
            json.dump(cal, f, indent=2)
        print(f"[Inference] Calibration saved to {CALIB_FILE}")