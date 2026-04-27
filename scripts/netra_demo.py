

import time
import argparse
import traceback

from netra_drone     import NeTraDrone
from netra_inference import NeTraInference
from netra_gui       import NeTraGUI
from netra_logger    import NeTraLogger

DEFAULT_WEIGHTS          = r"D:\NETRA\runs\stage2\weights\best.pt"
TAKEOFF_ALT              = 60.0
LOOP_SLEEP_S             = 0.05
PATROL_INTERVAL          = 45.0
LOITER_REACQUIRE_DWELL_S = 10.0   

def run(weights: str):
    print("=" * 60)
    print("NETRA — Anti-Poaching UAV Demo")
    print("=" * 60)

    drone  = NeTraDrone()
    gui    = NeTraGUI(drone)
    logger = NeTraLogger()

    try:
        drone.connect()
        drone.setup_environment()
        drone.randomize_poacher_positions()
        drone.takeoff(altitude_m=TAKEOFF_ALT)
        drone.start_watchdog()

        engine = NeTraInference(drone, weights=weights)

        gui.engine = engine

        drone.set_mode("surveillance")
        last_patrol_t  = time.time() - PATROL_INTERVAL  
        loiter_start_t = None

        print("\n[Demo] Running.")
        print("[Demo] Keys: S=Surveillance  A=SAR  H=Hover  L=Loiter  T=Track  Q=Quit")
        print("[Demo] Calib: C=markers  +/-=height  [/]=offset  P/O=width  W=save")
        print("=" * 60)

        while not gui.should_quit():
            result = engine.process_frame()

            gui.update(result)
            logger.log(result, mode=drone.mode)
            last_patrol_t, loiter_start_t = _handle_movement(
                drone, engine, last_patrol_t, loiter_start_t
            )
            time.sleep(LOOP_SLEEP_S)

    except KeyboardInterrupt:
        print("\n[Demo] Interrupted by user.")
    except Exception:
        print("\n[Demo] Unexpected error:")
        traceback.print_exc()
    finally:
        print("\n[Demo] Shutting down...")
        logger.close()
        gui.close()
        drone.shutdown()
        print("[Demo] Done.")


def _handle_movement(drone, engine, last_patrol_t, loiter_start_t):
    """
    Central mode-dispatch called every loop tick.
    Returns (last_patrol_t, loiter_start_t) — may be updated internally.
    """
    mode = drone.mode

    # ── HOVER ──────────────────────────────────────────────────────────
    if mode == "hover":
        if drone._prev_mode in ("track", "loiter"):
            print("[Demo] Hover fallback after track/loiter — resuming surveillance.")
            engine.reset_temporal()
            drone._resume_wp_idx()
            drone.set_mode("surveillance")
            return time.time() - PATROL_INTERVAL, None
        return last_patrol_t, None

    # ── LOITER ─────────────────────────────────────────────────────────
    if mode == "loiter":
        drone.service_loiter()

        # Only auto-return if we truly have no target and no origin
        if drone.track_target is None and drone._loiter_origin is None:
            print("[Demo] Loiter: no target — resuming surveillance.")
            engine.reset_temporal()
            drone._resume_wp_idx()
            drone.set_mode("surveillance")
            return time.time() - PATROL_INTERVAL, None

        # No auto-return timer - let user manually exit loiter
        return last_patrol_t, loiter_start_t

    # ── TRACK ──────────────────────────────────────────────────────────
    if mode == "track":
        if engine.target_confirmed and drone.track_target is not None:
            now = time.time()
            if now - drone._last_track_time > 1.0:
                drone.track_step()
                drone._last_track_time = now
            drone._track_miss_count = 0
        else:
            drone._track_miss_count += 1
            from netra_drone import TRACK_MISS_TOLERANCE as _TMT
            if drone._track_miss_count == 1:
                print(f"[Demo] Track miss on '{engine.current_track_id}' "
                      f"(tolerance {_TMT}) — waiting to re-acquire...")
            if drone._track_miss_count >= _TMT:
                print(f"[Demo] Track miss {drone._track_miss_count}/{_TMT} "
                      f"— '{engine.current_track_id}' lost. Falling back to loiter.")
                drone._track_miss_count = 0
                origin = drone.track_target or drone._last_known_track_pos
                if origin is not None:
                    drone._loiter_origin = origin
                engine.force_reset_track()  # Clear the stuck track ID
                drone.loiter()
                return last_patrol_t, time.time()

        return last_patrol_t, None

    # ── SURVEILLANCE / SAR ─────────────────────────────────────────────
    if mode in ("surveillance", "sar"):
        # Call patrol_step() every tick – it handles arrival detection,
        # timeouts, and issuing the next waypoint immediately upon arrival.
        drone.patrol_step()
        # The timer is no longer used; last_patrol_t is kept for compatibility.
        return last_patrol_t, None

    return last_patrol_t, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NETRA Demo")
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help="Path to trained YOLOv8n-P2 weights (stage2 best.pt)",
    )
    args = parser.parse_args()
    run(args.weights)