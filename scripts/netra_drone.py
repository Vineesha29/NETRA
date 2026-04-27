

import airsim
import cv2
import numpy as np
import threading
import time
import math
import random


WATCHDOG_INTERVAL_S = 0.4

MOVEMENT_TIMEOUT_S  = 120.0

MODES = {
    "surveillance": {"altitude": 60.0, "speed": 5.0},
    "sar":          {"altitude": 20.0, "speed": 2.0},
    "hover":        {"altitude": None, "speed": 0.0},
    "track":        {"altitude": 60.0, "speed": 3.0},
    "loiter":       {"altitude": None, "speed": 0.0},
}

PATROL_WPS = [
    (40.0,  175.0),
    (222.0, -129.0),
]

# Area boundaries for random placement (NED metres)
FENCE_X_MIN, FENCE_X_MAX = -50, 350
FENCE_Y_MIN, FENCE_Y_MAX = -200, 300

# Patrol-path spawning parameters
PATROL_SEGMENT_SAMPLE_M = 20.0
PATROL_JITTER_M         = 15.0
PATROL_CORRIDOR_M       = 25.0

# BUG-1 FIX: Loiter now uses velocity-based orbit instead of position waypoints.
# LOITER_RADIUS_M   — orbit radius in metres
# LOITER_SPEED_MPS  — tangential speed along the orbit circle
# LOITER_LOOKAHEAD_DEG — how far ahead on the circle to aim the velocity vector;
#                        larger = smoother arc, smaller = tighter tracking
LOITER_RADIUS_M      = 10.0
LOITER_SPEED_MPS     = 2.0
LOITER_LOOKAHEAD_DEG = 20.0   # degrees ahead on circle used for velocity vector
LOITER_CMD_DURATION  = 0.5    # seconds each moveByVelocityZAsync command lasts

# Track-loss tolerance
TRACK_MISS_TOLERANCE = 3

# Patrol waypoint arrival radius
WAYPOINT_ARRIVAL_RADIUS_M = 18.0

# Known poacher actor names
POACHER_ACTORS = [
    "African_Poacher_1_WalkwRifleLow_Anim3_11",
    "African_Poacher_1_WalkwRifleLow_Anim_11",
    "African_Poacher_2_WalkwRifle_Anim3_14",
    "African_Poacher_2_WalkwRifle_Anim_14",
    "African_Poacher_3_WalkwRifleSlung_Anim3_17",
    "African_Poacher_3_WalkwRifleSlung_Anim_2",
]

# ─────────────────────────────────────────────────────────────────
# MODULE-LEVEL HELPERS
# ─────────────────────────────────────────────────────────────────

def _sample_patrol_path(num_points=80):
    """Sample points along patrol route for poacher placement."""
    wps = PATROL_WPS + [PATROL_WPS[0]]
    segments  = []
    total_len = 0.0
    for i in range(len(wps) - 1):
        ax, ay = wps[i]
        bx, by = wps[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        segments.append((ax, ay, bx, by, seg_len))
        total_len += seg_len

    step  = max(total_len / num_points, 1.0)
    pts   = []
    accum = 0.0
    for ax, ay, bx, by, seg_len in segments:
        while accum <= seg_len:
            t = accum / seg_len
            pts.append((ax + t * (bx - ax), ay + t * (by - ay)))
            accum += step
        accum -= seg_len
    return pts

# ─────────────────────────────────────────────────────────────────
# NETRADRONE CLASS
# ─────────────────────────────────────────────────────────────────

class NeTraDrone:
    def __init__(self):
        self.client              = None
        self._lock               = threading.Lock()
        self._watchdog           = None
        self._running            = False
        self._moving             = False
        self.mode                = "hover"
        self._prev_mode          = None
        self.current_alt         = None
        self._wp_idx             = 0
        self.track_target        = None
        self._last_known_track_pos = None
        self._last_raw           = None
        self._patrol_target      = None
        self._last_patrol_target_idx = None
        self._last_track_time    = 0
        self._track_miss_count   = 0
        # Loiter state
        self._loiter_active      = False
        self._loiter_angle       = 0.0   # current angular position on the circle (degrees)
        self._loiter_origin      = None
        # Poacher positions for minimap
        self.poacher_positions   = {}
        # Movement timeout tracking
        self._move_start_time    = None

    # ─────────────────────────────────────────────────────────────
    # CONNECTION & SETUP
    # ─────────────────────────────────────────────────────────────

    def connect(self):
        print("[Drone] Connecting to AirSim...")
        self.client = airsim.MultirotorClient(
                ip="172.21.123.154", timeout_value=10
            )
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        print("[Drone] Connected.")

    def setup_environment(self):
        print("[Drone] Setting up environment...")
        try:
            self.client.simSetTimeOfDay(
                is_enabled=True,
                start_datetime="2023-06-15 06:00:00",
                is_start_datetime_dst=False,
                celestial_clock_speed=0.05,
                update_interval_secs=1.0,
                move_sun=True,
            )
            print("[Drone] Time of day → 06:00 AM")
        except Exception as e:
            print(f"[Drone] ⚠ Time of day failed: {e}")

        try:
            self.client.simEnableWeather(True)
            self.client.simSetWeatherParameter(airsim.WeatherParameter.Fog, 0.05)
            print("[Drone] Weather configured.")
        except Exception as e:
            print(f"[Drone] ⚠ Weather failed: {e}")

        try:
            self.client.simSetVehiclePose(airsim.Pose(), ignore_collision=True)
        except Exception:
            pass

        print("[Drone] Environment ready.")

    def randomize_poacher_positions(self):
        """Place poacher actors in three groups along the patrol corridor."""
        GROUP_CLUSTER_M = 6.0
        MIN_GROUP_SEP_M = 80.0

        print("[Drone] Placing poachers: 2 solos + 1 group of 3...")
        path_pts = _sample_patrol_path(num_points=120)
        ground_z = 0.0
        placed   = []
        n        = len(path_pts)

        early  = path_pts[:n // 3]
        middle = path_pts[n // 3 : 2 * n // 3]
        late   = path_pts[2 * n // 3:]

        def pick_anchor(segment):
            pt = random.choice(segment)
            return (pt[0] + random.uniform(-5, 5),
                    pt[1] + random.uniform(-5, 5))

        def clamp(x, y):
            return (max(FENCE_X_MIN + 5, min(FENCE_X_MAX - 5, x)),
                    max(FENCE_Y_MIN + 5, min(FENCE_Y_MAX - 5, y)))

        def place(name, x, y, label=""):
            nonlocal placed
            x, y = clamp(x, y)
            pose = airsim.Pose(airsim.Vector3r(x, y, ground_z), airsim.Quaternionr())
            try:
                self.client.simSetObjectPose(name, pose, True)
                self.poacher_positions[name] = (x, y)
                placed.append(name)
                tag = f"[{label}] " if label else ""
                print(f"  ✓ {tag}{name} → ({x:.1f}, {y:.1f})")
            except Exception as e:
                print(f"  ✗ {name}: {e}")

        ax1, ay1 = pick_anchor(early)
        place(POACHER_ACTORS[0], ax1, ay1, "SOLO-1")

        ax2, ay2 = pick_anchor(late)
        place(POACHER_ACTORS[1], ax2, ay2, "SOLO-2")

        ax3, ay3 = pick_anchor(middle)
        attempts = 0
        while attempts < 30:
            d1 = math.hypot(ax3 - ax1, ay3 - ay1)
            d2 = math.hypot(ax3 - ax2, ay3 - ay2)
            if d1 >= MIN_GROUP_SEP_M and d2 >= MIN_GROUP_SEP_M:
                break
            ax3, ay3 = pick_anchor(middle)
            attempts += 1

        for i, name in enumerate(POACHER_ACTORS[2:5]):
            ang = random.uniform(0, 2 * math.pi)
            r   = random.uniform(1.5, GROUP_CLUSTER_M)
            gx  = ax3 + r * math.cos(ang)
            gy  = ay3 + r * math.sin(ang)
            place(name, gx, gy, f"GROUP-{i+1}")

        place(POACHER_ACTORS[5],
              FENCE_X_MIN + 2, FENCE_Y_MIN + 2, "PARKED-OFF-PATH")

        print(f"[Drone] Placement done: 2 solos + group of 3.  "
              f"{len(placed)}/{len(POACHER_ACTORS)} actors placed.")

    # ─────────────────────────────────────────────────────────────
    # WATCHDOG
    # ─────────────────────────────────────────────────────────────

    def start_watchdog(self):
        self._running  = True
        self._watchdog = threading.Thread(target=self._watchdog_loop,
                                          daemon=True, name="watchdog")
        self._watchdog.start()
        print("[Drone] Watchdog thread started.")

    def _watchdog_loop(self):
        import airsim as _airsim
        wd_client = _airsim.MultirotorClient()
        wd_client.confirmConnection()
        while self._running:
            if not self._moving and not self._loiter_active:
                if self._lock.acquire(blocking=False):
                    try:
                        wd_client.moveByVelocityAsync(0, 0, 0, 1)
                    except Exception:
                        pass
                    finally:
                        self._lock.release()
            time.sleep(WATCHDOG_INTERVAL_S)

    def stop_watchdog(self):
        self._running = False
        if self._watchdog:
            self._watchdog.join(timeout=2)
        print("[Drone] Watchdog stopped.")

    # ─────────────────────────────────────────────────────────────
    # TAKEOFF & MODE
    # ─────────────────────────────────────────────────────────────

    def takeoff(self, altitude_m=30.0):
        print(f"[Drone] Taking off → {altitude_m}m...")
        with self._lock:
            self.client.takeoffAsync().join()
            self.client.hoverAsync().join()
            self.client.moveToZAsync(-altitude_m, 5).join()
            self.client.hoverAsync().join()
        self.current_alt = altitude_m
        print(f"[Drone] At {altitude_m}m. Ready.")

    def set_mode(self, mode_name):
        if mode_name not in MODES:
            print(f"[Drone] Unknown mode: {mode_name}")
            return

        prev            = self.mode
        self._prev_mode = prev
        self.mode       = mode_name
        cfg             = MODES[mode_name]
        print(f"[Drone] Mode → {mode_name.upper()} "
              f"(alt={cfg['altitude']}m, speed={cfg['speed']}m/s)")

        if prev != mode_name:
            self._cancel_task()

        if mode_name in ("surveillance", "sar"):
            self._moving = False
            self._resume_wp_idx()

        if prev == "loiter" and mode_name != "loiter":
            self._loiter_active = False
            self._loiter_origin = None

        if mode_name == "hover":
            if self._lock.acquire(blocking=False):
                try:
                    self.client.hoverAsync()
                except Exception:
                    pass
                finally:
                    self._lock.release()

        if (cfg["altitude"] is not None
                and self.current_alt is not None
                and cfg["altitude"] != self.current_alt):
            self._move_to_altitude(cfg["altitude"])

    def _move_to_altitude(self, altitude_m):
        with self._lock:
            self.client.moveToZAsync(-altitude_m, 3).join()
            self.client.hoverAsync().join()
        self.current_alt = altitude_m

    def hover(self):
        with self._lock:
            self.client.hoverAsync().join()

    # ─────────────────────────────────────────────────────────────
    # MOVEMENT PRIMITIVES
    # ─────────────────────────────────────────────────────────────

    def _cancel_task(self):
        """
        Cancel any active AirSim flight task and reset movement flags.
        Does NOT call hoverAsync().join() here — that would block the main
        loop and interfere with the velocity-based loiter commands.
        """
        try:
            self.client.cancelLastTask()
        except Exception:
            pass
        self._moving = False
        self._move_start_time = None

    # Alias for backward compatibility
    def _cancel_movement_timer(self):
        self._cancel_task()

    def _resume_wp_idx(self):
        """
        Set _wp_idx to the index of the waypoint we should head to next.

        BUG-3 FIX — fallback now goes to the NEAREST waypoint (was going to
        the far one), so the drone always starts from the closest point on
        the patrol route rather than leaping across the map.
        """
        n = len(PATROL_WPS)

        if self._last_patrol_target_idx is not None:
            self._wp_idx = self._last_patrol_target_idx
            print(f"[Drone] Resuming patrol → WP{self._wp_idx} "
                  f"{PATROL_WPS[self._wp_idx]} (from last index)")
            return

        if self._patrol_target is not None:
            tx, ty = self._patrol_target
            for i, (wx, wy) in enumerate(PATROL_WPS):
                if math.hypot(tx - wx, ty - wy) < 1.0:
                    self._wp_idx = i
                    print(f"[Drone] Resuming patrol → WP{i} "
                          f"{PATROL_WPS[i]} (from target)")
                    return

        # BUG-3 FIX: go to nearest waypoint, not the other one
        try:
            cx, cy, _ = self.get_position()
        except Exception:
            print("[Drone] Cannot get position for resume fallback; "
                  "keeping current wp_idx")
            return

        best_idx = 0
        best_d   = float("inf")
        for i in range(n):
            wx, wy = PATROL_WPS[i]
            d = math.hypot(wx - cx, wy - cy)
            if d < best_d:
                best_d   = d
                best_idx = i

        # Go to the NEAREST waypoint so we follow the correct route order
        self._wp_idx = best_idx
        print(f"[Drone] Resuming patrol → WP{self._wp_idx} "
              f"{PATROL_WPS[self._wp_idx]} (nearest, d={best_d:.0f}m)")

    def patrol_step(self):
        """
        Drive the drone toward the next patrol waypoint.
        BUG-3 FIX: timeout is now 120 s so no leg times out prematurely.
        """
        if self.mode not in ("surveillance", "sar"):
            return

        cfg   = MODES[self.mode]
        speed = cfg["speed"]
        alt   = cfg["altitude"] or self.current_alt

        if self._moving and self._patrol_target is not None:
            try:
                cx, cy, _ = self.get_position()
                dist = math.hypot(self._patrol_target[0] - cx,
                                  self._patrol_target[1] - cy)

                if dist <= WAYPOINT_ARRIVAL_RADIUS_M:
                    print(f"[Drone] Arrived at patrol target "
                          f"({self._patrol_target[0]:.0f}, "
                          f"{self._patrol_target[1]:.0f})")
                    self._cancel_task()
                    self._patrol_target = None
                    self._last_patrol_target_idx = self._wp_idx

                elif self._move_start_time is not None:
                    elapsed = time.time() - self._move_start_time
                    if elapsed > MOVEMENT_TIMEOUT_S:
                        print(f"[Drone] Patrol movement timeout after "
                              f"{elapsed:.1f}s — resetting")
                        self._cancel_task()
                        self._patrol_target = None
            except Exception:
                pass

            if self._patrol_target is not None:
                return

        if not self._moving:
            wp_x, wp_y = PATROL_WPS[self._wp_idx]

            if self._lock.acquire(blocking=False):
                try:
                    self._cancel_task()
                    self.client.moveToPositionAsync(wp_x, wp_y, -alt, speed)
                    self._moving = True
                    self._patrol_target = (wp_x, wp_y)
                    self._last_patrol_target_idx = self._wp_idx
                    self._move_start_time = time.time()
                finally:
                    self._lock.release()
                self._wp_idx = (self._wp_idx + 1) % len(PATROL_WPS)
                print(f"[Drone] Patrol → ({wp_x}, {wp_y}) at {speed}m/s")
            else:
                print("[Drone] ⚠ Could not acquire lock for patrol step")

    # ─────────────────────────────────────────────────────────────
    # LOITER — BUG-1 FIX
    # ─────────────────────────────────────────────────────────────
    #
    # Original code: called moveToPositionAsync to a discrete waypoint on the
    #   circle, then _cancel_task() (which calls hoverAsync().join()) between
    #   each step → the drone hop-stops rather than orbiting smoothly.
    #
    # Fix: use moveByVelocityZAsync with a lookahead vector so the flight
    #   controller receives a continuous tangential velocity command each tick,
    #   producing a smooth circle.  No cancel/hover is issued mid-orbit.
    #   The angular position on the circle (_loiter_angle) advances each tick
    #   based on arc-length travelled since the last update.

    def loiter(self):
        """Begin orbiting the loiter origin with a smooth velocity-based orbit."""
        if self.track_target is None and self._loiter_origin is None:
            print("[Drone] No target to loiter over — hovering instead.")
            self.set_mode("hover")
            return

        tx, ty = self._loiter_origin if self._loiter_origin else self.track_target
        self._loiter_origin   = (tx, ty)
        self._loiter_angle    = 0.0
        self._loiter_active   = True
        self._loiter_last_t   = time.time()

        self.set_mode("loiter")
        print(f"[Drone] Loiter orbit started over ({tx:.1f}, {ty:.1f})  "
              f"r={LOITER_RADIUS_M}m  v={LOITER_SPEED_MPS}m/s")
        # Issue the first velocity command immediately
        self._issue_loiter_velocity()

    def _issue_loiter_velocity(self):
        """
        BUG-1 FIX: Compute a tangential velocity toward a lookahead point on
        the orbit circle and send it as moveByVelocityZAsync.

        Velocity vector = (lookahead_point - current_drone_pos) normalised,
        then scaled to LOITER_SPEED_MPS.  This gives a smooth circular arc
        without any intermediate stops or hover commands.
        """
        if self._loiter_origin is None:
            return

        try:
            cx, cy, cz = self.get_position()
        except Exception:
            return

        tx, ty = self._loiter_origin
        lookahead_rad = math.radians(self._loiter_angle + LOITER_LOOKAHEAD_DEG)
        lx = tx + LOITER_RADIUS_M * math.cos(lookahead_rad)
        ly = ty + LOITER_RADIUS_M * math.sin(lookahead_rad)

        # Vector from current position to lookahead point
        dvx = lx - cx
        dvy = ly - cy
        dist = math.hypot(dvx, dvy)
        if dist < 0.01:
            dist = 0.01
        vx = (dvx / dist) * LOITER_SPEED_MPS
        vy = (dvy / dist) * LOITER_SPEED_MPS

        alt = self.current_alt or MODES["loiter"].get("altitude") or 30.0

        if self._lock.acquire(blocking=False):
            try:
                self.client.moveByVelocityZAsync(
                    vx, vy, -alt, LOITER_CMD_DURATION
                )
                self._moving = True
            finally:
                self._lock.release()

    def service_loiter(self):
        """
        Called every demo-loop tick while in loiter mode.

        BUG-1 FIX: Each tick we advance _loiter_angle by the arc-angle
        corresponding to the distance actually travelled since the last tick
        (arc = speed * dt / radius), then re-issue a fresh velocity command.
        There is no _cancel_task() call between ticks — the new
        moveByVelocityZAsync simply supersedes the previous one in AirSim,
        which is the correct way to maintain continuous motion.
        """
        if not self._loiter_active or self._loiter_origin is None:
            return

        now = time.time()
        dt  = now - getattr(self, "_loiter_last_t", now)
        self._loiter_last_t = now

        # Advance angular position: arc_length = v*dt, angle = arc/r (radians→degrees)
        arc_deg = math.degrees(LOITER_SPEED_MPS * dt / LOITER_RADIUS_M)
        self._loiter_angle = (self._loiter_angle + arc_deg) % 360.0

        self._issue_loiter_velocity()

    # ─────────────────────────────────────────────────────────────
    # TRACK
    # ─────────────────────────────────────────────────────────────

    def track_step(self):
        """Issue move toward track_target."""
        if self.track_target is None:
            return
        cfg    = MODES["track"]
        tx, ty = self.track_target
        alt    = cfg["altitude"]
        speed  = cfg["speed"]

        if self._lock.acquire(blocking=False):
            try:
                self._cancel_task()
                self.client.moveToPositionAsync(tx, ty, -alt, speed)
                self._moving = True
                self._move_start_time = time.time()
            finally:
                self._lock.release()
        else:
            print("[Drone] ⚠ Could not acquire lock for track step")

    # ─────────────────────────────────────────────────────────────
    # STATE QUERIES
    # ─────────────────────────────────────────────────────────────

    def get_pose(self):
        return self.client.getMultirotorState().kinematics_estimated

    def get_position(self):
        p = self.client.getMultirotorState().kinematics_estimated.position
        return (p.x_val, p.y_val, p.z_val)

    def get_gps(self):
        gps = self.client.getGpsData()
        return (
            gps.gnss.geo_point.latitude,
            gps.gnss.geo_point.longitude,
            gps.gnss.geo_point.altitude,
        )

    # ─────────────────────────────────────────────────────────────
    # IMAGE CAPTURE
    # ─────────────────────────────────────────────────────────────

    def capture_rgb_raw(self):
        try:
            r = self.client.simGetImages([
                airsim.ImageRequest("0", airsim.ImageType.Scene, False, True)
            ])[0]
            img = cv2.imdecode(
                np.frombuffer(r.image_data_uint8, np.uint8),
                cv2.IMREAD_COLOR,
            )
            self._last_raw = img
            return self._last_raw
        except Exception as e:
            print(f"[Drone] ⚠ capture failed: {e}")
            if hasattr(self, '_last_raw') and self._last_raw is not None:
                return self._last_raw
            return np.zeros((640, 640, 3), dtype=np.uint8)

    # ─────────────────────────────────────────────────────────────
    # SHUTDOWN
    # ─────────────────────────────────────────────────────────────

    def shutdown(self):
        print("[Drone] Shutting down...")
        self._loiter_active = False
        self.stop_watchdog()
        self._cancel_movement_timer()
        try:
            self.client.landAsync()
            time.sleep(3)
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
        except Exception as e:
            print(f"[Drone] Shutdown error: {e}")
        print("[Drone] Done.")