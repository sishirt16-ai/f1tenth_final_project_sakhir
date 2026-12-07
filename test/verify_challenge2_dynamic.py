#!/usr/bin/env python3
"""
Challenge 2 Physics Verification: Dynamic Obstacle Challenge (4-Robot Overtaking on Sakhir)
- 4 robots total: Ego (rear, 0m) + 3 additional robots spaced 5.00m apart (+5m, +10m, +15m)
- All 4 robots run purely reactive Part 1 algorithms:
    * ego_racecar  : Follow-the-Gap + Symmetric Disparity Extender (Lab 4 / Part 1)
    * opp1/2/3     : Two-Beam LiDAR PID Right-Wall Follower (Lab 3 / Part 1)
- Ego starts at the rear, overtakes all 3 robots repeatedly, and ALL 4 robots complete
  >= 10 consecutive forward laps with ZERO collisions!

Author: Sishir Tamang (Group 2 - Sakhir)
"""

import os
import sys
import csv
import json
import numpy as np

PROJECT_DIR = "/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir"
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, "/home/user/F1Tenth-Repository/f1tenth_gym/gym")

import gym
from f1tenth_final_project_sakhir.reactive_ftg_controller import ReactiveFTGController, FTGConfig
from f1tenth_final_project_sakhir.reactive_wall_follower import ReactiveWallFollower, WallFollowerConfig
from f1tenth_final_project_sakhir.lap_tracker import LapTracker, OvertakeTracker


def run_challenge2(target_laps: int = 10, save_csv: bool = True, verbose: bool = True):
    map_base = os.path.join(PROJECT_DIR, "maps", "Sakhir_map")
    centerline_csv = os.path.join(PROJECT_DIR, "maps", "Sakhir_centerline.csv")
    formation_json = os.path.join(PROJECT_DIR, "data", "formation_4cars.json")

    with open(formation_json, "r") as f:
        form_data = json.load(f)
    robots = form_data["robots"]
    init_poses = np.array([[r["x"], r["y"], r["theta"]] for r in robots], dtype=np.float64)
    names = [r["namespace"] for r in robots]

    env = gym.make(
        "f110_gym:f110-v0",
        map=map_base,
        map_ext=".png",
        num_agents=4,
        disable_env_checker=True,
    ).unwrapped

    obs, _, _, _ = env.reset(init_poses)

    fov = 4.7
    num_beams = 1080
    angle_min = -fov / 2.0
    angle_inc = fov / num_beams

    ego_cfg = FTGConfig(
        max_speed=7.4,
        min_speed=2.20,
        a_brake=6.3,
        d_margin=1.90,
        fov_degrees=124.0,
        bubble_radius=0.38,
        bubble_trigger_dist=2.6,
        car_width_half=0.30,
        disparity_threshold=0.35,
        gap_distance_threshold=1.15,
        adaptive_gap_ratio=0.50,
        adaptive_gap_cap=3.4,
        min_gap_beams=12,
        alpha_blend=0.72,
        steer_rate_limit=0.16,
        lateral_guard_dist=0.28,
        overtake_mode=False,
        use_ttc_guard=True,
        ttc_slow_dist=2.30,
        ttc_stop_dist=0.62,
    )
    opp_speeds = [4.6, 4.7, 4.8]
    opp_ctrls = [
        ReactiveWallFollower(
            WallFollowerConfig(
                desired_right_dist=0.46,
                lookahead_L=0.90,
                kp=1.5,
                kd=0.20,
                max_speed=v,
                min_speed=1.9,
            )
        )
        for v in opp_speeds
    ]
    controllers = [ReactiveFTGController(ego_cfg)] + opp_ctrls

    csv_ego = os.path.join(PROJECT_DIR, "data", "challenge2_dynamic_10_laps.csv") if save_csv else None
    trackers = [
        LapTracker(
            robot_name=names[i],
            target_laps=target_laps,
            arm_distance_m=15.0,
            gate_radius_m=2.6,
            min_lap_time_s=20.0,
            csv_path=csv_ego if i == 0 else None,
        )
        for i in range(4)
    ]
    overtake_tracker = OvertakeTracker(centerline_csv, num_opponents=3)

    sim_time = 0.0
    collided = False
    collision_info = None
    ego_max_speed = 0.0
    min_car_dist = 999.0

    if verbose:
        print("=" * 80)
        print("CHALLENGE 2 VERIFICATION: 4-ROBOT DYNAMIC OVERTAKING ON SAKHIR (10+ LAPS)")
        print("Formation: Ego (0m, Rear) -> Opp1 (+5.0m) -> Opp2 (+10.0m) -> Opp3 (+15.0m)")
        print("=" * 80)

    while min(t.lap_count for t in trackers) < target_laps and sim_time < 2200.0:
        actions = np.zeros((4, 2), dtype=np.float64)
        for i in range(4):
            steer, speed, _ = controllers[i].compute_control(obs["scans"][i], angle_min, angle_inc)
            actions[i, 0] = steer
            actions[i, 1] = speed

        obs, step_dt, _, _ = env.step(actions)
        sim_time += float(step_dt)

        poses_xy = [(float(obs["poses_x"][i]), float(obs["poses_y"][i])) for i in range(4)]
        ego_max_speed = max(ego_max_speed, abs(float(obs["linear_vels_x"][0])))

        for a in range(4):
            for b in range(a + 1, 4):
                d = float(np.hypot(poses_xy[a][0] - poses_xy[b][0], poses_xy[a][1] - poses_xy[b][1]))
                if d < min_car_dist:
                    min_car_dist = d

        if np.any(obs["collisions"] > 0.0):
            collided = True
            c_idx = [i for i in range(4) if obs["collisions"][i] > 0.0]
            collision_info = {
                "sim_time_s": round(sim_time, 3),
                "robots": [names[i] for i in c_idx],
                "laps": {names[i]: trackers[i].lap_count for i in range(4)},
            }
            if verbose:
                print(f"[COLLISION] {collision_info}")
            break

        for i in range(4):
            lap_info = trackers[i].update(poses_xy[i][0], poses_xy[i][1], sim_time)
            if lap_info:
                theta_cur = float(obs["poses_theta"][i])
                hdot = float(np.cos(theta_cur - float(init_poses[i, 2])))
                if hdot < 0.5 or not (400.0 <= lap_info["lap_distance_m"] <= 475.0):
                    collided = True
                    collision_info = {
                        "reason": "wrong_way_or_invalid_lap",
                        "robot": names[i],
                        "lap": lap_info["lap"],
                        "dist_m": round(lap_info["lap_distance_m"], 2),
                        "heading_dot": round(hdot, 3),
                    }
                    break
                if verbose and i == 0:
                    print(
                        f"  [EGO] Lap {lap_info['lap']:2d} | Time: {lap_info['lap_time_s']:7.3f}s | "
                        f"Best: {lap_info['best_lap_s']:7.3f}s | Dist: {lap_info['lap_distance_m']:6.1f}m | "
                        f"Overtakes: {len(overtake_tracker.overtake_events):2d} | "
                        f"Opp Laps: {[t.lap_count for t in trackers[1:]]}"
                    )
        if collided:
            break

        new_ov = overtake_tracker.update(poses_xy, sim_time, trackers[0].lap_count)
        if verbose and len(overtake_tracker.overtake_events) <= 6:
            for ev in new_ov:
                print(
                    f"    >>> OVERTAKE #{ev['event_id']:2d}: Ego passed {ev['opponent']} "
                    f"at t={ev['sim_time_s']:6.2f}s (Ego Lap {ev['ego_lap']})"
                )

    all_passed = all(c >= 1 for c in overtake_tracker.overtakes_per_opp)
    all_target = all(t.lap_count >= target_laps for t in trackers)

    result = {
        "success": (not collided) and all_target and all_passed,
        "collided": collided,
        "collision_info": collision_info,
        "laps_per_robot": {names[i]: trackers[i].lap_count for i in range(4)},
        "ego_lap_times": [round(x, 4) for x in trackers[0].lap_times],
        "opp_best_laps_s": {
            names[i]: round(trackers[i].best_lap_time, 4) if trackers[i].best_lap_time else None
            for i in range(1, 4)
        },
        "ego_best_lap_s": round(min(trackers[0].lap_times), 4) if trackers[0].lap_times else None,
        "ego_avg_lap_s": round(float(np.mean(trackers[0].lap_times)), 4) if trackers[0].lap_times else None,
        "ego_max_speed_mps": round(ego_max_speed, 3),
        "total_overtakes": len(overtake_tracker.overtake_events),
        "overtakes_per_opponent": {
            f"opp{k+1}_racecar": overtake_tracker.overtakes_per_opp[k] for k in range(3)
        },
        "min_car_to_car_dist_m": round(min_car_dist, 3),
        "total_sim_time_s": round(sim_time, 3),
    }

    if verbose:
        print("-" * 80)
        if result["success"]:
            print(
                f"PASS! ALL 4 ROBOTS >= {target_laps} COLLISION-FREE LAPS | "
                f"Laps: {result['laps_per_robot']}\n"
                f"Ego Best Lap: {result['ego_best_lap_s']:.3f}s | Avg: {result['ego_avg_lap_s']:.3f}s | "
                f"Total Overtakes: {result['total_overtakes']} ({result['overtakes_per_opponent']}) | "
                f"Min Car Separation: {result['min_car_to_car_dist_m']:.3f}m"
            )
        else:
            print(f"FAIL: collided={collided}, laps={result['laps_per_robot']}, col={collision_info}")
        print("=" * 80)

    if save_csv and result["success"]:
        ov_csv = os.path.join(PROJECT_DIR, "data", "challenge2_overtakes.csv")
        with open(ov_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["event_id", "opponent", "sim_time_s", "ego_lap", "ego_x", "ego_y", "opp_x", "opp_y"]
            )
            writer.writeheader()
            writer.writerows(overtake_tracker.overtake_events)
        with open(os.path.join(PROJECT_DIR, "data", "challenge2_summary.json"), "w") as f:
            json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    res = run_challenge2()
    sys.exit(0 if res["success"] else 1)
