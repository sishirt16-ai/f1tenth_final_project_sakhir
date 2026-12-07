#!/usr/bin/env python3
"""
Challenge 1 Physics Verification: 5 Static Obstacles on Sakhir (10 Collision-Free Laps)
Runs the official f110_gym physics simulator on Sakhir_obs_map.png.

Author: Sishir Tamang (Group 2 - Sakhir)
"""

import os
import sys
import json
import numpy as np

PROJECT_DIR = "/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir"
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, "/home/user/F1Tenth-Repository/f1tenth_gym/gym")

import gym
from f1tenth_final_project_sakhir.reactive_ftg_controller import ReactiveFTGController, FTGConfig
from f1tenth_final_project_sakhir.lap_tracker import LapTracker


def run_challenge1(cfg: FTGConfig = None, target_laps: int = 10, save_csv: bool = True, verbose: bool = True):
    map_base = os.path.join(PROJECT_DIR, "maps", "Sakhir_obs_map")
    obs_json = os.path.join(PROJECT_DIR, "data", "static_obstacles.json")
    csv_path = os.path.join(PROJECT_DIR, "data", "challenge1_static_10_laps.csv") if save_csv else None

    with open(obs_json, "r") as f:
        obs_meta = json.load(f)
    obstacles = obs_meta["obstacles"]

    env = gym.make(
        "f110_gym:f110-v0",
        map=map_base,
        map_ext=".png",
        num_agents=1,
        disable_env_checker=True,
    ).unwrapped

    sx, sy, stheta = 0.0, 0.0, 1.5248
    obs, _, _, _ = env.reset(np.array([[sx, sy, stheta]]))

    fov = 4.7
    num_beams = 1080
    angle_min = -fov / 2.0
    angle_inc = fov / num_beams

    if cfg is None:
        cfg = FTGConfig(
            max_speed=9.5,
            min_speed=2.65,
            a_brake=6.3,
            d_margin=1.85,
            fov_degrees=135.0,
            bubble_radius=0.38,
            bubble_trigger_dist=2.6,
            car_width_half=0.30,
            disparity_threshold=0.35,
            gap_distance_threshold=1.15,
            adaptive_gap_ratio=0.52,
            adaptive_gap_cap=3.4,
            min_gap_beams=12,
            alpha_blend=0.70,
            steer_rate_limit=0.16,
            lateral_guard_dist=0.28,
            overtake_mode=False,
            use_ttc_guard=False,
        )

    controller = ReactiveFTGController(cfg)
    tracker = LapTracker(
        robot_name="ego_racecar",
        target_laps=target_laps,
        arm_distance_m=15.0,
        gate_radius_m=2.5,
        min_lap_time_s=20.0,
        csv_path=csv_path,
    )

    sim_time = 0.0
    collided = False
    max_speed_seen = 0.0
    min_obs_clearance = {o["id"]: 999.0 for o in obstacles}

    if verbose:
        print("=" * 72)
        print("CHALLENGE 1 VERIFICATION: 5 STATIC OBSTACLES ON SAKHIR (10 LAPS)")
        print(f"Max Speed: {cfg.max_speed:.2f} m/s | Min Speed: {cfg.min_speed:.2f} m/s")
        print("=" * 72)

    while tracker.lap_count < target_laps and sim_time < 1200.0:
        scan = obs["scans"][0]
        steer, speed, _ = controller.compute_control(scan, angle_min, angle_inc)
        obs, step_dt, _, _ = env.step(np.array([[steer, speed]]))
        sim_time += float(step_dt)

        x = float(obs["poses_x"][0])
        y = float(obs["poses_y"][0])
        vx = float(obs["linear_vels_x"][0])
        max_speed_seen = max(max_speed_seen, abs(vx))

        for o in obstacles:
            d = float(np.hypot(x - o["x"], y - o["y"])) - (o["size_m"] / 2.0)
            if d < min_obs_clearance[o["id"]]:
                min_obs_clearance[o["id"]] = d

        if obs["collisions"][0] > 0.0:
            collided = True
            if verbose:
                print(f"[COLLISION] t={sim_time:.2f}s at ({x:.2f}, {y:.2f}) during Lap {tracker.lap_count + 1}")
            break

        lap_info = tracker.update(x, y, sim_time)
        if lap_info:
            theta_cur = float(obs["poses_theta"][0])
            heading_dot = float(np.cos(theta_cur - stheta))
            if heading_dot < 0.5 or not (400.0 <= lap_info["lap_distance_m"] <= 475.0):
                collided = True
                if verbose:
                    print(f"[INVALID LAP] Lap {lap_info['lap']} dist={lap_info['lap_distance_m']:.1f}m heading_dot={heading_dot:.2f}")
                break
            if verbose:
                print(
                    f"  Lap {lap_info['lap']:2d}/{target_laps} | "
                    f"Time: {lap_info['lap_time_s']:7.3f}s | "
                    f"Best: {lap_info['best_lap_s']:7.3f}s | "
                    f"Dist: {lap_info['lap_distance_m']:6.2f}m | "
                    f"AvgV: {lap_info['avg_speed_mps']:5.2f} m/s"
                )

    result = {
        "success": (not collided) and (tracker.lap_count >= target_laps),
        "collided": collided,
        "laps_completed": tracker.lap_count,
        "lap_times": [round(t, 4) for t in tracker.lap_times],
        "best_lap_s": round(min(tracker.lap_times), 4) if tracker.lap_times else None,
        "avg_lap_s": round(float(np.mean(tracker.lap_times)), 4) if tracker.lap_times else None,
        "total_time_s": round(sim_time, 3),
        "max_speed_mps": round(max_speed_seen, 3),
        "min_obstacle_clearance_m": {k: round(v, 3) for k, v in min_obs_clearance.items()},
    }

    if verbose:
        print("-" * 72)
        if result["success"]:
            print(
                f"PASS! 10/10 Collision-Free Laps with 5 Static Obstacles | "
                f"Best Lap: {result['best_lap_s']:.3f}s | Avg: {result['avg_lap_s']:.3f}s | "
                f"Peak Speed: {result['max_speed_mps']:.2f} m/s"
            )
            print(f"Min clearance per obstacle (m): {result['min_obstacle_clearance_m']}")
        else:
            print(f"FAIL: collided={collided}, laps={tracker.lap_count}/{target_laps}")
        print("=" * 72)

    if save_csv and result["success"]:
        with open(os.path.join(PROJECT_DIR, "data", "challenge1_summary.json"), "w") as f:
            json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    res = run_challenge1()
    sys.exit(0 if res["success"] else 1)
