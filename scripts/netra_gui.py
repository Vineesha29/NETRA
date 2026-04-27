

import cv2
import numpy as np
import time
import math
from typing import Optional
from netra_inference import InferenceResult, TEMPORAL_WINDOW

WIN_NAME  = "NETRA — Anti-Poaching UAV System"
FEED_W    = 640
FEED_H    = 640
PANEL_W   = 290
TOTAL_W   = FEED_W + PANEL_W
TOTAL_H   = FEED_H

FENCE_X_MIN, FENCE_X_MAX = -50, 350
FENCE_Y_MIN, FENCE_Y_MAX = -200, 300

# ── Palette ───────────────────────────────────────────────────────────────────
C_BG       = (15,  15,  15)
C_PANEL    = (24,  24,  24)
C_DIVIDER  = (45,  45,  45)
C_WHITE    = (240, 240, 240)
C_OFFWHITE = (200, 200, 200)
C_MUTED    = (110, 110, 110)
C_GREEN    = ( 60, 220,  80)
C_YELLOW   = ( 30, 220, 220)
C_ORANGE   = (  0, 140, 255)   # same as HIGH SUSPECT box colour
C_RED      = ( 50,  50, 240)
C_MAGENTA  = (210,  60, 180)
C_CYAN     = (200, 200,  40)
C_DIM_ORG  = ( 30, 160, 255)

FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


# ── Drawing primitives ────────────────────────────────────────────────────────

def _txt(img, text, pos, size=0.42, col=C_WHITE, thick=1, font=FONT):
    cv2.putText(img, str(text), pos, font, size, col, thick, cv2.LINE_AA)

def _div(img, x0, x1, y, col=C_DIVIDER):
    cv2.line(img, (x0, y), (x1, y), col, 1)

def _rect(img, x1, y1, x2, y2, col, fill=True):
    cv2.rectangle(img, (x1, y1), (x2, y2), col, -1 if fill else 1)

def _bar(img, x, y, w, h, frac, fg, bg=(35, 35, 35)):
    _rect(img, x, y, x + w, y + h, bg)
    fw = int(w * max(0.0, min(1.0, frac)))
    if fw > 0:
        _rect(img, x, y, x + fw, y + h, fg)
    cv2.rectangle(img, (x, y), (x + w, y + h), C_DIVIDER, 1)


class NeTraGUI:
    def __init__(self, drone):
        self.drone             = drone
        self.engine            = None
        self._quit             = False
        self._mode_label       = "HOVER"
        self._last_result      = None
        self._last_frame       = self._blank_feed()
        self._frame_times      = []
        self._gps_history      = []
        self._sar_entry_conf   = None
        self._sar_current_conf = None

        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_NAME, TOTAL_W, TOTAL_H)
        print("[GUI] Window ready.")
        print("[GUI] S=Surveillance  A=SAR  H=Hover  L=Loiter  T=Confirm/Track  Q=Quit")
        print("[GUI] Calib: C=markers  +/-=height  [/]=offset  P/O=width  W=save")

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, result: Optional[InferenceResult]) -> None:
        now = time.time()
        self._frame_times = [t for t in self._frame_times if now - t < 1.0]
        self._frame_times.append(now)

        if result is not None:
            if len(result.frame.shape) == 2:
                result.frame = cv2.cvtColor(result.frame, cv2.COLOR_GRAY2BGR)
            self._last_frame  = cv2.resize(result.frame, (FEED_W, FEED_H))
            self._last_result = result
            if result.oracle:
                self._gps_history.append((result.oracle.lat, result.oracle.lon))
                if len(self._gps_history) > 20:
                    self._gps_history.pop(0)
            if result.detections:
                self._sar_current_conf = result.detections[0].conf

        canvas = self._build()
        self._handle_keys()
        cv2.imshow(WIN_NAME, canvas)

    def should_quit(self) -> bool:
        return self._quit

    def close(self):
        cv2.destroyAllWindows()
        print("[GUI] Closed.")

    # ── Canvas ────────────────────────────────────────────────────────────────

    def _build(self) -> np.ndarray:
        canvas = np.full((TOTAL_H, TOTAL_W, 3), C_BG, dtype=np.uint8)
        canvas[0:FEED_H, 0:FEED_W] = self._last_frame
        cv2.rectangle(canvas, (0, 0), (FEED_W - 1, FEED_H - 1), C_DIVIDER, 1)
        px = FEED_W + 1
        _rect(canvas, px, 0, TOTAL_W, TOTAL_H, C_PANEL)
        cv2.line(canvas, (px, 0), (px, TOTAL_H), (50, 50, 50), 1)
        self._draw_panel(canvas, px)
        return canvas

    # ── Panel ─────────────────────────────────────────────────────────────────

    def _draw_panel(self, canvas, px):
        pw = PANEL_W
        x  = px + 12
        y  = 16
        r  = self._last_result

        # Title
        _txt(canvas, "NETRA", (x, y), 0.72, C_WHITE, 2, FONT_BOLD);           y += 22
        _txt(canvas, "Anti-Poaching UAV System", (x, y), 0.34, C_MUTED);      y += 13
        _div(canvas, px + 8, px + pw - 8, y);                                 y += 10

        # Mode
        mode_col = {
            "SURVEILLANCE": C_GREEN,
            "SAR":          C_YELLOW,
            "TRACK":        C_RED,
            "LOITER":       C_MAGENTA,
        }.get(self._mode_label, C_MUTED)

        _txt(canvas, "OPERATING MODE", (x, y), 0.30, C_MUTED);                y += 13
        _txt(canvas, self._mode_label, (x, y), 0.62, mode_col, 2);            y += 20
        _div(canvas, px + 8, px + pw - 8, y);                                 y += 10

        # Telemetry
        _txt(canvas, "TELEMETRY", (x, y), 0.30, C_MUTED);                     y += 13
        try:
            dx, dy_, dz = self.drone.get_position()
            _txt(canvas, "Altitude", (x, y), 0.35, C_MUTED)
            _txt(canvas, f"{abs(dz):.1f} m", (x + 78, y), 0.38, C_WHITE);    y += 15
            _txt(canvas, f"X {dx:7.1f}   Y {dy_:7.1f}", (x, y),
                 0.34, C_OFFWHITE);                                            y += 14
        except Exception:
            _txt(canvas, "Position unavailable", (x, y), 0.34, C_MUTED);     y += 14
        try:
            lat, lon, _ = self.drone.get_gps()
            _txt(canvas, f"Lat  {lat:.5f}", (x, y), 0.35, C_OFFWHITE);       y += 14
            _txt(canvas, f"Lon  {lon:.5f}", (x, y), 0.35, C_OFFWHITE);       y += 14
        except Exception:
            y += 14
        _div(canvas, px + 8, px + pw - 8, y);                                 y += 10

        # Detection
        _txt(canvas, "DETECTION", (x, y), 0.30, C_MUTED);                     y += 13
        fps = len(self._frame_times)

        suspect_ready    = r.suspect_ready    if r else False
        target_confirmed = r.target_confirmed if r else False   # operator-confirmed

        if r:
            _txt(canvas, f"{fps} fps", (x, y), 0.35, C_OFFWHITE)
            _txt(canvas, f"{r.inference_ms:.0f} ms",
                 (x + 52, y), 0.35, C_MUTED);                                 y += 14

            n    = len(r.detections)
            conf = r.detections[0].conf if r.detections else 0.0

            if n > 0:
                conf_col = (C_GREEN  if conf >= 0.80 else
                            C_YELLOW if conf >= 0.65 else C_DIM_ORG)
                _txt(canvas,
                     f"{n} target{'s' if n > 1 else ''} in frame",
                     (x, y), 0.36, C_WHITE);                                  y += 15

                _txt(canvas, "Confidence", (x, y), 0.34, C_MUTED)
                _txt(canvas, f"{conf:.0%}", (x + 90, y),
                     0.40, conf_col, 1);                                       y += 13
                _bar(canvas, x, y, pw - 26, 7, conf, conf_col);               y += 12

                # SAR vs surveillance delta
                if self._mode_label == "SAR" and self._sar_entry_conf is not None:
                    delta = conf - self._sar_entry_conf
                    if delta > 0.01:
                        dc, ds = C_GREEN,  f"+{delta:.0%} vs patrol alt"
                    elif delta < -0.01:
                        dc, ds = C_DIM_ORG, f"{delta:.0%} vs patrol alt"
                    else:
                        dc, ds = C_MUTED,  "conf similar to patrol alt"
                    _txt(canvas, ds, (x, y), 0.31, dc);                       y += 12
            else:
                _txt(canvas, "No targets in frame",
                     (x, y), 0.35, C_MUTED);                                  y += 15

            # Temporal confidence bar
            _txt(canvas, "Temporal confidence", (x, y), 0.31, C_MUTED);      y += 11
            if target_confirmed:
                bar_col = C_RED
            elif suspect_ready:
                bar_col = C_ORANGE
            else:
                bar_col = C_DIM_ORG
            _bar(canvas, x, y, pw - 26, 7,
                 r.temporal_count / max(1, TEMPORAL_WINDOW), bar_col);        y += 12

            # Status line — the heart of the new flow
            if target_confirmed:
                # Operator confirmed → TRACK mode active
                _txt(canvas, "POACHER CONFIRMED", (x, y),
                     0.40, C_RED, 2);                                          y += 18
            elif suspect_ready:
                # Temporal yes, operator hasn't pressed T yet
                _txt(canvas, "!! SUSPECT READY !!", (x, y),
                     0.40, C_ORANGE, 2);                                       y += 16
                _txt(canvas, "Press T to CONFIRM TARGET",
                     (x, y), 0.32, C_YELLOW);                                  y += 13
            else:
                _txt(canvas, "Awaiting confirmation",
                     (x, y), 0.36, C_MUTED);                                  y += 18
        else:
            _txt(canvas, f"{fps} fps", (x, y), 0.35, C_MUTED);               y += 14
            _txt(canvas, "No targets in frame",
                 (x, y), 0.35, C_MUTED);                                      y += 18

        _div(canvas, px + 8, px + pw - 8, y);                                 y += 10

        # GPS / Target location
        _txt(canvas, "GPS", (x, y), 0.30, C_MUTED);                           y += 13
        variance = self._gps_variance()
        if variance is not None:
            stable = variance < 2.0
            gc     = C_GREEN if stable else C_DIM_ORG
            _txt(canvas,
                 f"{'Stable' if stable else 'Drifting'}  ±{variance:.2f} m",
                 (x, y), 0.36, gc);                                            y += 14
        else:
            _txt(canvas, "Acquiring fix...", (x, y), 0.35, C_MUTED);         y += 14

        if r and r.oracle and target_confirmed:
            y += 3
            _txt(canvas, "TARGET LOCATION", (x, y), 0.31, C_RED);            y += 13
            _txt(canvas, f"{r.oracle.lat:.6f}",
                 (x, y), 0.37, C_WHITE);                                      y += 14
            _txt(canvas, f"{r.oracle.lon:.6f}",
                 (x, y), 0.37, C_WHITE);                                      y += 14
            acc = getattr(r.oracle, 'accuracy_m', None)
            if acc is not None:
                _txt(canvas, f"Est. accuracy  ±{acc:.1f} m",
                     (x, y), 0.33, C_MUTED);                                  y += 13

        _div(canvas, px + 8, px + pw - 8, y);                                 y += 8

        minimap_h = self._draw_minimap(canvas, px, y, pw)
        y += minimap_h + 6

        if r and r.oracle and target_confirmed:
            self._draw_georef(canvas, px, y, pw, r.oracle)

    # ── Minimap ───────────────────────────────────────────────────────────────

    def _draw_minimap(self, canvas, px, y_start, pw):
        mw = pw - 20
        mh = 115
        mx = px + 10
        my = y_start + 4

        _rect(canvas, mx, my, mx + mw, my + mh, (10, 10, 10))
        cv2.rectangle(canvas, (mx, my), (mx + mw, my + mh), C_DIVIDER, 1)
        _txt(canvas, "AREA MAP", (mx + 5, my + 11), 0.29, C_MUTED)

        def ned_to_px(nx, ny):
            u = int((ny - FENCE_Y_MIN) / (FENCE_Y_MAX - FENCE_Y_MIN) * mw) + mx
            v = int((nx - FENCE_X_MIN) / (FENCE_X_MAX - FENCE_X_MIN) * mh) + my
            return (int(np.clip(u, mx + 1, mx + mw - 1)),
                    int(np.clip(v, my + 1, my + mh - 1)))

        # Patrol route
        try:
            from netra_drone import PATROL_WPS
            n = len(PATROL_WPS)
            for i in range(n):
                a = ned_to_px(*PATROL_WPS[i])
                b = ned_to_px(*PATROL_WPS[(i + 1) % n])
                cv2.line(canvas, a, b, (50, 55, 72), 1, cv2.LINE_AA)
            for wp_x, wp_y in PATROL_WPS:
                pt = ned_to_px(wp_x, wp_y)
                cv2.circle(canvas, pt, 3, C_CYAN, -1)
        except Exception:
            pass

        # Confirmed oracle target pin
        try:
            r = self._last_result
            if r and r.oracle and r.target_confirmed:
                home = self.drone.client.getHomeGeoPoint()
                ned_x = (r.oracle.lat - home.latitude) * 111111.0
                ned_y = (r.oracle.lon - home.longitude) * 111111.0 * \
                        math.cos(math.radians(home.latitude))
                tp = ned_to_px(ned_x, ned_y)
                cv2.circle(canvas, tp, 6, C_RED, 1)
                cv2.circle(canvas, tp, 2, C_RED, -1)
        except Exception:
            pass

        # Drone position
        try:
            dx, dy_, _ = self.drone.get_position()
            dp = ned_to_px(dx, dy_)
            cv2.circle(canvas, dp, 5, C_GREEN, -1)
            cv2.circle(canvas, dp, 8, C_GREEN, 1)
        except Exception:
            pass

        return mh + 8

    # ── Georef pin ────────────────────────────────────────────────────────────

    def _draw_georef(self, canvas, px, y, pw, oracle):
        x   = px + 12
        bh  = 52
        by  = y

        _rect(canvas, px + 8, by, px + pw - 8, by + bh, (35, 20, 20))
        cv2.rectangle(canvas, (px + 8, by), (px + pw - 8, by + bh),
                      (80, 40, 40), 1)

        pin_x, pin_y = px + 22, by + 14
        cv2.circle(canvas, (pin_x, pin_y), 5, (50, 50, 240), -1)
        cv2.line(canvas, (pin_x, pin_y + 5), (pin_x, pin_y + 13),
                 (50, 50, 240), 2, cv2.LINE_AA)

        tx = px + 32
        _txt(canvas, "GEO-REFERENCED TARGET",
             (tx, by + 12), 0.30, (180, 100, 100))
        _txt(canvas, f"Lat  {oracle.lat:.6f}",
             (tx, by + 26), 0.36, (240, 240, 240))
        _txt(canvas, f"Lon  {oracle.lon:.6f}",
             (tx, by + 40), 0.36, (240, 240, 240))
        acc = getattr(oracle, 'accuracy_m', None)
        if acc is not None:
            _txt(canvas, f"+-{acc:.1f}m",
                 (px + pw - 52, by + 40), 0.30, (120, 120, 120))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _blank_feed(self):
        img = np.full((FEED_H, FEED_W, 3), (10, 10, 10), dtype=np.uint8)
        _txt(img, "Initialising camera feed...",
             (FEED_W // 2 - 115, FEED_H // 2), 0.48, (50, 50, 50))
        return img

    def _gps_variance(self):
        if len(self._gps_history) < 3:
            return None
        lats  = [g[0] for g in self._gps_history]
        lons  = [g[1] for g in self._gps_history]
        lat_m = sum(lats) / len(lats)
        lon_m = sum(lons) / len(lons)
        lat_a = sum(abs(l - lat_m) for l in lats) / len(lats)
        lon_a = sum(abs(l - lon_m) for l in lons) / len(lons)
        return (lat_a + lon_a) / 2 * 111000

    # ── Key handling ──────────────────────────────────────────────────────────

    def _handle_keys(self):
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            self._quit = True

        elif key == ord("s"):
            self._mode_label     = "SURVEILLANCE"
            self._sar_entry_conf = None
            self.drone.set_mode("surveillance")

        elif key == ord("a"):
            if self._sar_current_conf is not None:
                self._sar_entry_conf = self._sar_current_conf
            self._mode_label = "SAR"
            self.drone.set_mode("sar")

        elif key == ord("h"):
            self._mode_label = "HOVER"
            self.drone.set_mode("hover")
            self.drone.hover()

        elif key == ord("l"):
            r = self._last_result
            # Loiter requires operator-confirmed target (red box)
            if r and r.target_confirmed:
                self._mode_label = "LOITER"
                self.drone.set_mode("loiter")
                self.drone.loiter()
                print("[GUI] Loiter — orbiting over confirmed target")
            else:
                print("[GUI] Loiter requires a confirmed (red) target — press T first")

        elif key == ord("t"):
            r = self._last_result
            # T key has two roles:
            #  1. If not yet confirmed but suspect is ready → confirm_target()
            #     then enter TRACK mode.
            #  2. If already confirmed → just ensure TRACK mode is active.
            if self.engine is not None:
                confirmed = self.engine.confirm_target()
                if confirmed or (r and r.target_confirmed):
                    self._mode_label = "TRACK"
                    self.drone.set_mode("track")
                    print("[GUI] Target confirmed + TRACK mode engaged")
                else:
                    print("[GUI] No verified suspect to confirm — "
                          "wait for a suspect to appear in frame")

        elif self.engine is not None:
            if key == ord("c"):
                self.engine.toggle_calibration()
            elif key in (ord("="), ord("+")):
                self.engine.adjust_height(0.05)
            elif key in (ord("-"), ord("_")):
                self.engine.adjust_height(-0.05)
            elif key == ord("["):
                self.engine.adjust_offset(0.05)
            elif key == ord("]"):
                self.engine.adjust_offset(-0.05)
            elif key == ord("p"):
                self.engine.adjust_width_ratio(0.05)
            elif key == ord("o"):
                self.engine.adjust_width_ratio(-0.05)
            elif key == ord("w"):
                self.engine.save_calibration()