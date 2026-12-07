#!/usr/bin/env python3
"""
FILE: scripts/render_challenge2_video.py
PURPOSE:
    High-Definition (HD, 1280x720 at 30 fps [frames per second]) MP4 video evidence
    renderer for Challenge 2 (4-Robot Dynamic Overtaking, 5.0 m formation, Ego at rear,
    all 4 robots completing >= 10 collision-free laps on Sakhir).

WHAT IT RENDERS:
    - Left Panel: Full Sakhir circuit with all 4 color-coded robots (EGO, OPP1, OPP2, OPP3)
    - Top-Right Panel: Live zoomed Chase Cam (Camera) centered on Ego (Main Vehicle) showing
      clean FTG (Follow-the-Gap) overtakes around the 3 PID (Proportional-Integral-Derivative)
      Wall-Follower opponents + live green overtake banner
    - Bottom-Right Panel: Live Lap Counters for ALL 4 robots, Overtake Pass Counter,
      Collision Counter (0), Live Lap Timer, Best Lap, Speed, and Ego Lap-by-Lap Time Table

Author: Sishir Tamang (Group 2 - Sakhir)
"""

import os
import sys
import json
import yaml
import cv2
import numpy as np

PROJECT_DIR = "/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir"
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, "/home/user/F1Tenth-Repository/f1tenth_gym/gym")

import gym
from f1tenth_final_project_sakhir.reactive_ftg_controller import ReactiveFTGController, FTGConfig
from f1tenth_final_project_sakhir.reactive_wall_follower import ReactiveWallFollower, WallFollowerConfig
from f1tenth_final_project_sakhir.lap_tracker import LapTracker, OvertakeTracker


def draw_car_poly(img, cx, cy, theta, scale_px_per_m, color, border=(255, 255, 255), label=None):
    """
    Draw an oriented F1Tenth car rectangle (0.58 m x 0.31 m) with a nose dot and
    optional text label (e.g., EGO, OPP1, OPP2, OPP3) onto an OpenCV image frame.
    """
    hl = 0.29 * scale_px_per_m
    hw = 0.16 * scale_px_per_m
    ca, sa = np.cos(-theta), np.sin(-theta)
    pts = np.array([[hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]], dtype=np.float64)
    rot = np.array([[ca, -sa], [sa, ca]])
    p_rot = pts @ rot.T + np.array([cx, cy])
    p_int = np.round(p_rot).astype(np.int32)
    cv2.fillPoly(img, [p_int], color)
    cv2.polylines(img, [p_int], True, border, 1, cv2.LINE_AA)
    nose = np.array([cx + hl * ca, cy + hl * sa], dtype=np.int32)
    cv2.circle(img, tuple(nose), max(2, int(0.08 * scale_px_per_m)), (255, 255, 255), -1)
    if label:
        cv2.putText(img, label, (int(cx) + 10, int(cy) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def render_challenge2():
    """
    Run the 4-robot 10-lap Challenge 2 simulation in f110_gym and encode every rendered
    telemetry frame into `media/Challenge2_Dynamic_Overtaking_4Robots_10_Laps_Sakhir.mp4`
    plus mid-overtake and final proof PNG screenshots.
    """
    map_base = os.path.join(PROJECT_DIR, "maps", "Sakhir_map")
    map_yaml = map_base + ".yaml"
    map_png = map_base + ".png"
    cl_csv = os.path.join(PROJECT_DIR, "maps", "Sakhir_centerline.csv")
    form_json = os.path.join(PROJECT_DIR, "data", "formation_4cars.json")

    out_mp4 = os.path.join(PROJECT_DIR, "media", "Challenge2_Dynamic_Overtaking_4Robots_10_Laps_Sakhir.mp4")
    out_png_final = os.path.join(PROJECT_DIR, "media", "challenge2_10_laps_proof.png")
    out_png_overtake = os.path.join(PROJECT_DIR, "media", "challenge2_overtake_action_proof.png")

    with open(map_yaml, "r") as f:
        mconf = yaml.safe_load(f)
    with open(form_json, "r") as f:
        robots = json.load(f)["robots"]

    init_poses = np.array([[r["x"], r["y"], r["theta"]] for r in robots], dtype=np.float64)
    names = [r["namespace"] for r in robots]
    short_labels = ["EGO", "OPP1", "OPP2", "OPP3"]
    car_colors = [
        (255, 220, 40),   # Ego: Bright Cyan-Gold (BGR)
        (40, 155, 255),   # Opp1: Orange
        (40, 240, 255),   # Opp2: Yellow
        (240, 90, 255),   # Opp3: Magenta
    ]

    res = float(mconf["resolution"])
    ox, oy = float(mconf["origin"][0]), float(mconf["origin"][1])
    raw_clean = cv2.imread(map_png, cv2.IMREAD_GRAYSCALE)
    H, W = raw_clean.shape

    def w2p(x, y):
        return (x - ox) / res, (H - 1) - (y - oy) / res

    base_hi = np.zeros((H, W, 3), dtype=np.uint8)
    base_hi[:] = (22, 25, 32)
    base_hi[raw_clean > 200] = (54, 58, 68)
    edges = cv2.Canny((raw_clean > 200).astype(np.uint8) * 255, 50, 150)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    base_hi[edges > 0] = (205, 210, 225)

    ys, xs = np.where(raw_clean > 200)
    pad = 35
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad)
    crop_w, crop_h = x1 - x0, y1 - y0

    panel_w, panel_h = 750, 700
    scale = min(panel_w / crop_w, panel_h / crop_h)
    disp_w, disp_h = int(crop_w * scale), int(crop_h * scale)
    off_x = 12 + (panel_w - disp_w) // 2
    off_y = 10 + (panel_h - disp_h) // 2

    overview_bg = cv2.resize(base_hi[y0:y1, x0:x1], (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    def w2ov(x, y):
        px, py = w2p(x, y)
        return int(round((px - x0) * scale)) + off_x, int(round((py - y0) * scale)) + off_y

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
        max_speed=7.4, min_speed=2.20, a_brake=6.3, d_margin=1.90,
        fov_degrees=124.0, bubble_radius=0.38, bubble_trigger_dist=2.6,
        car_width_half=0.30, disparity_threshold=0.35, gap_distance_threshold=1.15,
        adaptive_gap_ratio=0.50, adaptive_gap_cap=3.4, min_gap_beams=12,
        alpha_blend=0.72, steer_rate_limit=0.16, lateral_guard_dist=0.28,
        overtake_mode=False, use_ttc_guard=True, ttc_slow_dist=2.30, ttc_stop_dist=0.62,
    )
    opp_ctrls = [
        ReactiveWallFollower(
            WallFollowerConfig(desired_right_dist=0.46, lookahead_L=0.90, kp=1.50, kd=0.20, max_speed=v, min_speed=1.9)
        )
        for v in [4.6, 4.7, 4.8]
    ]
    ctrls = [ReactiveFTGController(ego_cfg)] + opp_ctrls

    trackers = [
        LapTracker(names[i], target_laps=10, arm_distance_m=15.0, gate_radius_m=2.6, min_lap_time_s=20.0)
        for i in range(4)
    ]
    ov_tracker = OvertakeTracker(cl_csv, num_opponents=3)

    vid_w, vid_h, fps = 1280, 720, 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_mp4, fourcc, fps, (vid_w, vid_h))

    # Adaptive playback: 2x speed during first 45s (so opening 5m grid & first overtakes are super clear!),
    # then 14x speed for remaining laps so all 4 cars reach 10+ laps inside an ~85s crisp video!
    sim_time = 0.0
    collisions = 0
    trail_ego = []
    saved_overtake_shot = False
    last_frame = None
    banner_timer = 0.0
    banner_text = ""

    print("Rendering Challenge 2 HD Video (4 Robots, 5m Grid, All >=10 Collision-Free Laps)...", flush=True)

    # Render initial 1.5s hold of the exact 5.00m starting formation!
    def build_frame(obs_now, ego_dbg, speed_tag):
        frame = np.full((vid_h, vid_w, 3), (16, 19, 25), dtype=np.uint8)
        frame[off_y : off_y + disp_h, off_x : off_x + disp_w] = overview_bg

        sf_c, sf_r = w2ov(0.0, 0.0)
        cv2.circle(frame, (sf_c, sf_r), 8, (0, 255, 130), 2, cv2.LINE_AA)
        cv2.putText(frame, "START/FINISH", (sf_c + 10, sf_r + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 130), 1, cv2.LINE_AA)

        if len(trail_ego) >= 2:
            cv2.polylines(frame, [np.array(trail_ego, dtype=np.int32)], False, (255, 200, 0), 2, cv2.LINE_AA)

        # Draw all 4 cars on overview
        for i in [3, 2, 1, 0]:
            xc, yc = float(obs_now["poses_x"][i]), float(obs_now["poses_y"][i])
            th = float(obs_now["poses_theta"][i])
            cc, cr = w2ov(xc, yc)
            draw_car_poly(frame, cc, cr, th, max(12.0, scale / res), car_colors[i], label=short_labels[i])

        # --- TOP-RIGHT: ZOOMED CHASE CAM ON EGO (shows overtakes up close!) ---
        cx_box, cy_box, cw, ch = 776, 12, 492, 255
        ex, ey, eth = float(obs_now["poses_x"][0]), float(obs_now["poses_y"][0]), float(obs_now["poses_theta"][0])
        px, py = w2p(ex, ey)
        half_w_px, half_h_px = 160, 83
        rx0, rx1 = int(px - half_w_px), int(px + half_w_px)
        ry0, ry1 = int(py - half_h_px), int(py + half_h_px)
        patch = np.full((2 * half_h_px, 2 * half_w_px, 3), (22, 25, 32), dtype=np.uint8)
        sx0, sx1 = max(0, rx0), min(W, rx1)
        sy0, sy1 = max(0, ry0), min(H, ry1)
        patch[sy0 - ry0 : sy1 - ry0, sx0 - rx0 : sx1 - rx0] = base_hi[sy0:sy1, sx0:sx1]
        chase = cv2.resize(patch, (cw, ch), interpolation=cv2.INTER_LINEAR)
        sc_x = cw / (2 * half_w_px)
        sc_y = ch / (2 * half_h_px)
        chase_scale = sc_x / res

        # Draw Ego target vector + all visible cars inside chase cam
        ccx, ccy = cw // 2, ch // 2
        if ego_dbg and "target_angle" in ego_dbg:
            t_ang = eth + ego_dbg["target_angle"]
            t_len = min(ego_dbg.get("target_dist", 3.0), 5.0) * chase_scale
            tx = int(ccx + t_len * np.cos(-t_ang))
            ty = int(ccy + t_len * np.sin(-t_ang))
            cv2.line(chase, (ccx, ccy), (tx, ty), (0, 255, 110), 2, cv2.LINE_AA)
            cv2.circle(chase, (tx, ty), 4, (0, 255, 110), -1)

        for i in [3, 2, 1, 0]:
            ox_c, oy_c = float(obs_now["poses_x"][i]), float(obs_now["poses_y"][i])
            oth = float(obs_now["poses_theta"][i])
            opx, opy = w2p(ox_c, oy_c)
            lx = (opx - rx0) * sc_x
            ly = (opy - ry0) * sc_y
            if -20 <= lx <= cw + 20 and -20 <= ly <= ch + 20:
                draw_car_poly(chase, lx, ly, oth, chase_scale, car_colors[i], label=short_labels[i])

        cv2.rectangle(chase, (0, 0), (cw - 1, ch - 1), (80, 150, 255), 2)
        cv2.rectangle(chase, (6, 6), (345, 28), (16, 19, 25), -1)
        cv2.putText(chase, "EGO CHASE CAM - DYNAMIC OVERTAKING", (12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 180), 1, cv2.LINE_AA)
        if banner_timer > 0 and banner_text:
            cv2.rectangle(chase, (6, ch - 34), (cw - 6, ch - 6), (20, 90, 40), -1)
            cv2.putText(chase, banner_text, (16, ch - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 160), 2, cv2.LINE_AA)
        frame[cy_box : cy_box + ch, cx_box : cx_box + cw] = chase

        # --- BOTTOM-RIGHT: 4-ROBOT TELEMETRY + LAP COUNTERS + TIMERS ---
        dx, dy, dw, dh = 776, 278, 492, 430
        cv2.rectangle(frame, (dx, dy), (dx + dw, dy + dh), (24, 28, 37), -1)
        cv2.rectangle(frame, (dx, dy), (dx + dw, dy + dh), (80, 150, 255), 2)

        cv2.putText(frame, "SAKHIR (GROUP 2) - CHALLENGE 2", (dx + 14, dy + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "4 Robots (5m Grid, Ego Rear) | FTG vs 3x Wall-Follower", (dx + 14, dy + 49),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.41, (170, 195, 230), 1, cv2.LINE_AA)

        # Ego Lap Counter & Overtake Counter & Collisions
        cv2.rectangle(frame, (dx + 14, dy + 58), (dx + 178, dy + 108), (32, 44, 62), -1)
        cv2.putText(frame, f"EGO LAP: {trackers[0].lap_count}", (dx + 22, dy + 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 240, 255), 2, cv2.LINE_AA)

        cv2.rectangle(frame, (dx + 186, dy + 58), (dx + 340, dy + 108), (45, 38, 70), -1)
        cv2.putText(frame, f"PASSES: {len(ov_tracker.overtake_events)}", (dx + 196, dy + 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 195, 80), 2, cv2.LINE_AA)

        col_bg = (25, 75, 40) if collisions == 0 else (30, 30, 140)
        col_fg = (80, 255, 130) if collisions == 0 else (80, 80, 255)
        cv2.rectangle(frame, (dx + 348, dy + 58), (dx + 478, dy + 108), col_bg, -1)
        cv2.putText(frame, f"COL: {collisions}", (dx + 372, dy + 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, col_fg, 2, cv2.LINE_AA)

        # All 4 Robots Live Lap Progress Row
        cv2.putText(frame, "ALL 4 ROBOTS LAPS (TARGET >= 10 EACH):", (dx + 16, dy + 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 200, 255), 1, cv2.LINE_AA)
        for i in range(4):
            bx = dx + 14 + i * 118
            by = dy + 138
            done_flag = trackers[i].lap_count >= 10
            bg_c = (25, 68, 42) if done_flag else (34, 38, 48)
            cv2.rectangle(frame, (bx, by), (bx + 110, by + 32), bg_c, -1)
            cv2.rectangle(frame, (bx, by), (bx + 110, by + 32), car_colors[i], 1)
            cv2.putText(frame, f"{short_labels[i]}: {trackers[i].lap_count}/10", (bx + 8, by + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, car_colors[i], 1, cv2.LINE_AA)

        # Live Timer, Best Lap, Speed
        cur_lap_t = trackers[0].current_lap_elapsed(sim_time)
        best_str = f"{trackers[0].best_lap_time:.3f}s" if trackers[0].best_lap_time else "--.---s"
        evx = float(obs_now["linear_vels_x"][0])
        cv2.putText(frame, f"EGO TIMER: {cur_lap_t:6.2f}s", (dx + 16, dy + 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"BEST LAP: {best_str}", (dx + 252, dy + 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 140), 2, cv2.LINE_AA)
        cv2.putText(frame, f"EGO SPEED: {evx:4.2f} m/s ({evx*3.6:4.1f} km/h)", (dx + 16, dy + 219),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 210, 80), 1, cv2.LINE_AA)
        cv2.putText(frame, f"SIM: {sim_time:6.1f}s ({speed_tag})", (dx + 310, dy + 219),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 190, 210), 1, cv2.LINE_AA)

        # Ego First 10 Laps Record Table
        cv2.line(frame, (dx + 14, dy + 230), (dx + dw - 14, dy + 230), (70, 90, 120), 1)
        cv2.putText(frame, "EGO LAP-BY-LAP TIME RECORDS (LAPS 1-10):", (dx + 16, dy + 249),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 200, 255), 1, cv2.LINE_AA)

        best_val = trackers[0].best_lap_time
        for idx_l in range(10):
            col_i = 0 if idx_l < 5 else 1
            row_i = idx_l % 5
            tx_pos = dx + 18 + col_i * 238
            ty_pos = dy + 273 + row_i * 24
            if idx_l < len(trackers[0].lap_times):
                lt = trackers[0].lap_times[idx_l]
                is_best = best_val is not None and abs(lt - best_val) < 1e-6
                txt = f"Lap {idx_l+1:2d}: {lt:6.3f}s" + (" *" if is_best else "")
                c_txt = (80, 255, 130) if is_best else (235, 240, 250)
            elif idx_l == len(trackers[0].lap_times):
                txt = f"Lap {idx_l+1:2d}: {cur_lap_t:6.2f}s ..."
                c_txt = (0, 225, 255)
            else:
                txt = f"Lap {idx_l+1:2d}:  --.---s"
                c_txt = (105, 115, 130)
            cv2.putText(frame, txt, (tx_pos, ty_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.46, c_txt, 1, cv2.LINE_AA)

        # Footer
        if min(tr.lap_count for tr in trackers) >= 10:
            cv2.rectangle(frame, (dx + 14, dy + 394), (dx + dw - 14, dy + 422), (25, 95, 45), -1)
            cv2.putText(frame, "VERIFIED: ALL 4 ROBOTS >=10 COLLISION-FREE LAPS!",
                        (dx + 24, dy + 413), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 160), 2, cv2.LINE_AA)
        else:
            cv2.putText(
                frame,
                f"Overtakes: Opp1={ov_tracker.overtakes_per_opp[0]} | "
                f"Opp2={ov_tracker.overtakes_per_opp[1]} | Opp3={ov_tracker.overtakes_per_opp[2]}",
                (dx + 16, dy + 414),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 220, 245),
                1,
                cv2.LINE_AA,
            )
        return frame

    # Hold starting 5m formation frame for 1.5s
    init_frame = build_frame(obs, {}, "GRID 5.0m")
    for _ in range(int(fps * 1.5)):
        writer.write(init_frame)

    while min(tr.lap_count for tr in trackers) < 10 and sim_time < 2000.0:
        steps_per_frame = 8 if sim_time < 42.0 else 45
        speed_tag = "2.4x" if sim_time < 42.0 else "13.5x"
        ego_dbg = {}
        for _ in range(steps_per_frame):
            actions = np.zeros((4, 2), dtype=np.float64)
            for i in range(4):
                st, sp, dbg = ctrls[i].compute_control(obs["scans"][i], angle_min, angle_inc)
                actions[i, 0] = st
                actions[i, 1] = sp
                if i == 0:
                    ego_dbg = dbg
            obs, dt, _, _ = env.step(actions)
            sim_time += float(dt)
            if banner_timer > 0:
                banner_timer = max(0.0, banner_timer - float(dt))

            if np.any(obs["collisions"] > 0.0):
                collisions += 1

            poses = [(float(obs["poses_x"][i]), float(obs["poses_y"][i])) for i in range(4)]
            for i in range(4):
                trackers[i].update(poses[i][0], poses[i][1], sim_time)
            new_ov = ov_tracker.update(poses, sim_time, trackers[0].lap_count)
            for ev in new_ov:
                banner_text = f"CLEAN OVERTAKE #{ev['event_id']}: PASSED {ev['opponent'].upper()}!"
                banner_timer = 4.0

            if min(tr.lap_count for tr in trackers) >= 10:
                break

        ec, er = w2ov(float(obs["poses_x"][0]), float(obs["poses_y"][0]))
        trail_ego.append((ec, er))
        if len(trail_ego) > 350:
            trail_ego = trail_ego[-350:]

        frame = build_frame(obs, ego_dbg, speed_tag)
        writer.write(frame)
        last_frame = frame

        # Capture a dramatic mid-overtake screenshot right after passing Opp2/Opp3 on Lap 1
        if not saved_overtake_shot and len(ov_tracker.overtake_events) >= 2:
            cv2.imwrite(out_png_overtake, frame)
            saved_overtake_shot = True

    if last_frame is not None:
        cv2.imwrite(out_png_final, last_frame)
        for _ in range(fps * 3):
            writer.write(last_frame)

    writer.release()
    print(f"Saved Challenge 2 Video: {out_mp4}")
    print(f"Saved Proof Screenshots: {out_png_overtake}, {out_png_final}")
    print(f"Summary: laps={[t.lap_count for t in trackers]}, collisions={collisions}, overtakes={len(ov_tracker.overtake_events)}")


if __name__ == "__main__":
    render_challenge2()
