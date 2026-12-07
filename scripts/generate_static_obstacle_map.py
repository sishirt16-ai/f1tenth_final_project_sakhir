#!/usr/bin/env python3
"""
Generate Sakhir Centerline, Sakhir Static Obstacle Map (5 obstacles), and
exact 5.000m-spaced 4-robot starting formation poses for the F1Tenth Final Project.

Author: Sishir Tamang (Group 2 - Sakhir)
"""

import os
import json
import shutil
import cv2
import yaml
import numpy as np
from scipy.spatial import cKDTree

SRC_MAPS_DIR = "/home/user/F1Tenth-Repository/src/f1tenth_gym_ros/maps"
SRC_MAP_PNG = os.path.join(SRC_MAPS_DIR, "Sakhir_map.png")
SRC_MAP_YAML = os.path.join(SRC_MAPS_DIR, "Sakhir_map.yaml")

PROJECT_DIR = "/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir"
MAPS_DIR = os.path.join(PROJECT_DIR, "maps")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MEDIA_DIR = os.path.join(PROJECT_DIR, "media")


def world_to_pixel(x, y, ox, oy, res, height):
    c = int(round((x - ox) / res))
    r = int(round(height - 1 - (y - oy) / res))
    return c, r


def extract_sakhir_centerline(img_gray, ox, oy, res):
    """
    Extract an ordered, uniformly resampled (~0.40m) closed centerline for Sakhir
    from the inner and outer wall contours, starting near (0, 0) in the forward
    direction (angle ~ -0.353 rad, going down-right along the main straight).
    """
    H, W = img_gray.shape
    free = (img_gray > 200).astype(np.uint8)
    c0, r0 = world_to_pixel(0.0, 0.0, ox, oy, res, H)
    _, labels = cv2.connectedComponents(free)
    track_mask = (labels == labels[r0, c0]).astype(np.uint8)

    contours, _ = cv2.findContours(track_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if len(contours) != 2:
        raise RuntimeError(f"Expected 2 track wall contours (outer & inner), got {len(contours)}")

    c_a = contours[0].reshape(-1, 2).astype(np.float64)
    c_b = contours[1].reshape(-1, 2).astype(np.float64)

    # For every point on contour A, find nearest point on contour B -> geometric midpoint
    tree_b = cKDTree(c_b)
    dists_px, nn_idx = tree_b.query(c_a)
    mids_px = 0.5 * (c_a + c_b[nn_idx])

    # Convert pixel (col, row) to world (x, y)
    wx = ox + mids_px[:, 0] * res
    wy = oy + (H - 1.0 - mids_px[:, 1]) * res
    pts = np.column_stack([wx, wy])

    # Periodic Gaussian-like smoothing (wrap-around) to remove 1-pixel staircase noise
    win = 15
    pad_pts = np.vstack([pts[-win:], pts, pts[:win]])
    kernel = np.ones(2 * win + 1) / (2 * win + 1)
    sx = np.convolve(pad_pts[:, 0], kernel, mode="valid")
    sy = np.convolve(pad_pts[:, 1], kernel, mode="valid")
    pts_smooth = np.column_stack([sx, sy])

    # Ensure direction at (0,0) goes toward (-0.353 rad, i.e., +dx, -dy)
    d2 = np.sum((pts_smooth - np.array([0.0, 0.0])) ** 2, axis=1)
    i0 = int(np.argmin(d2))
    pts_smooth = np.roll(pts_smooth, -i0, axis=0)
    nxt = pts_smooth[5] - pts_smooth[0]
    if nxt[0] < 0:  # flip so it heads toward +x, -y (-0.353 rad)
        pts_smooth = np.vstack([pts_smooth[0:1], pts_smooth[1:][::-1]])

    # Resample uniformly at ~0.40 m spacing along closed loop
    closed = np.vstack([pts_smooth, pts_smooth[0:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s_raw = np.concatenate([[0.0], np.cumsum(seg)])
    total_len = float(s_raw[-1])
    n_samples = int(round(total_len / 0.40))
    s_uni = np.linspace(0.0, total_len, n_samples, endpoint=False)
    ux = np.interp(s_uni, s_raw, closed[:, 0])
    uy = np.interp(s_uni, s_raw, closed[:, 1])
    # Shift so index 0 is (0,0)
    ux = ux - ux[0]
    uy = uy - uy[0]
    return np.column_stack([ux, uy])


def compute_centerline_geometry(pts):
    n = len(pts)
    xy = pts[:, :2]
    diffs = np.diff(xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_lens)])

    tangents = np.zeros((n, 2))
    curvatures = np.zeros(n)
    for i in range(n):
        prev_i = (i - 2) % n
        next_i = (i + 2) % n
        v = xy[next_i] - xy[prev_i]
        tangents[i] = v / max(np.linalg.norm(v), 1e-9)

        v1 = xy[i] - xy[(i - 4) % n]
        v2 = xy[(i + 4) % n] - xy[i]
        h1 = np.arctan2(v1[1], v1[0])
        h2 = np.arctan2(v2[1], v2[0])
        dh = np.arctan2(np.sin(h2 - h1), np.cos(h2 - h1))
        ds = np.linalg.norm(v1) + np.linalg.norm(v2)
        curvatures[i] = abs(dh) / max(ds, 1e-6)

    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    return s, tangents, normals, curvatures


def main():
    os.makedirs(MAPS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MEDIA_DIR, exist_ok=True)

    with open(SRC_MAP_YAML, "r") as f:
        map_conf = yaml.safe_load(f)

    res = float(map_conf["resolution"])
    ox, oy = float(map_conf["origin"][0]), float(map_conf["origin"][1])
    img = cv2.imread(SRC_MAP_PNG, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read {SRC_MAP_PNG}")
    H, W = img.shape

    # Extract & save Sakhir centerline CSV
    cl_xy = extract_sakhir_centerline(img, ox, oy, res)
    cl_out = np.column_stack([cl_xy, np.full(len(cl_xy), 1.1), np.full(len(cl_xy), 1.1)])
    cl_csv = os.path.join(MAPS_DIR, "Sakhir_centerline.csv")
    np.savetxt(
        cl_csv,
        cl_out,
        delimiter=", ",
        header="x_m, y_m, w_tr_right_m, w_tr_left_m",
        fmt="%.6f",
    )

    s, tangents, normals, curvatures = compute_centerline_geometry(cl_xy)
    total_len = float(s[-1])

    shutil.copy2(SRC_MAP_PNG, os.path.join(MAPS_DIR, "Sakhir_map.png"))
    shutil.copy2(SRC_MAP_YAML, os.path.join(MAPS_DIR, "Sakhir_map.yaml"))

    # Place 5 alternating static obstacles on straight / low-curvature sections around Sakhir
    target_fracs = [0.09, 0.28, 0.48, 0.68, 0.88]
    sides = [1.0, -1.0, 1.0, -1.0, 1.0]
    lateral_offset_m = 0.40
    obs_size_m = 0.42

    obs_img = img.copy()
    obstacles = []

    for idx_o, (frac, side) in enumerate(zip(target_fracs, sides), start=1):
        target_s = frac * total_len
        window = np.where(np.abs(s - target_s) <= 14.0)[0]
        best_i = int(window[np.argmin(curvatures[window])])

        cx, cy = cl_xy[best_i, 0], cl_xy[best_i, 1]
        tx, ty = tangents[best_i]
        nx, ny = normals[best_i]
        theta = float(np.arctan2(ty, tx))

        ox_w = float(cx + side * lateral_offset_m * nx)
        oy_w = float(cy + side * lateral_offset_m * ny)

        half = obs_size_m / 2.0
        local_corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
        rot = np.array([[tx, -ty], [ty, tx]])
        world_corners = (local_corners @ rot.T) + np.array([ox_w, oy_w])
        px_corners = np.array([world_to_pixel(wx, wy, ox, oy, res, H) for wx, wy in world_corners], dtype=np.int32)
        cv2.fillPoly(obs_img, [px_corners], color=0)

        obstacles.append({
            "id": idx_o,
            "name": f"Obstacle_{idx_o}",
            "s_m": round(float(s[best_i]), 2),
            "side": "left" if side > 0 else "right",
            "lateral_offset_m": round(float(side * lateral_offset_m), 3),
            "size_m": obs_size_m,
            "x": round(ox_w, 4),
            "y": round(oy_w, 4),
            "theta": round(theta, 4),
            "curvature": round(float(curvatures[best_i]), 5),
        })

    obs_png_proj = os.path.join(MAPS_DIR, "Sakhir_obs_map.png")
    obs_yaml_proj = os.path.join(MAPS_DIR, "Sakhir_obs_map.yaml")
    cv2.imwrite(obs_png_proj, obs_img)

    obs_conf = dict(map_conf)
    obs_conf["image"] = "Sakhir_obs_map.png"
    with open(obs_yaml_proj, "w") as f:
        yaml.safe_dump(obs_conf, f, sort_keys=False)

    shutil.copy2(obs_png_proj, os.path.join(SRC_MAPS_DIR, "Sakhir_obs_map.png"))
    shutil.copy2(obs_yaml_proj, os.path.join(SRC_MAPS_DIR, "Sakhir_obs_map.yaml"))

    with open(os.path.join(DATA_DIR, "static_obstacles.json"), "w") as f:
        json.dump({
            "track": "Sakhir",
            "total_length_m": round(total_len, 2),
            "num_obstacles": len(obstacles),
            "obstacles": obstacles,
        }, f, indent=2)

    # Exact 5.000m spaced 4-robot starting formation (Ego at rear s = 0.0 m)
    formation_targets = [
        ("ego_racecar", "Ego (Rear)", 0.0),
        ("opp1_racecar", "Opp 1 (+5m)", 5.0),
        ("opp2_racecar", "Opp 2 (+10m)", 10.0),
        ("opp3_racecar", "Opp 3 (+15m)", 15.0),
    ]
    formation = []
    for ns, label, target_s in formation_targets:
        x_i = float(np.interp(target_s, s, cl_xy[:, 0]))
        y_i = float(np.interp(target_s, s, cl_xy[:, 1]))
        x_a = float(np.interp(target_s + 0.5, s, cl_xy[:, 0]))
        y_a = float(np.interp(target_s + 0.5, s, cl_xy[:, 1]))
        theta = float(np.arctan2(y_a - y_i, x_a - x_i))
        formation.append({
            "namespace": ns,
            "label": label,
            "s_m": target_s,
            "x": round(x_i, 4),
            "y": round(y_i, 4),
            "theta": round(theta, 4),
        })

    for k in range(len(formation) - 1):
        d = np.hypot(formation[k + 1]["x"] - formation[k]["x"], formation[k + 1]["y"] - formation[k]["y"])
        formation[k + 1]["dist_from_prev_m"] = round(float(d), 4)

    with open(os.path.join(DATA_DIR, "formation_4cars.json"), "w") as f:
        json.dump({"track": "Sakhir", "spacing_m": 5.0, "robots": formation}, f, indent=2)

    # Render track setup overview image
    free_mask = (img > 200)
    ys, xs = np.where(free_mask)
    pad = 40
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)

    crop_obs = obs_img[y0:y1, x0:x1]
    vis = np.zeros((crop_obs.shape[0], crop_obs.shape[1], 3), dtype=np.uint8)
    vis[:] = (22, 24, 30)
    vis[crop_obs > 200] = (55, 60, 72)
    edges = cv2.Canny((img[y0:y1, x0:x1] > 200).astype(np.uint8) * 255, 50, 150)
    vis[edges > 0] = (200, 205, 220)

    cl_px = np.array([
        (world_to_pixel(px, py, ox, oy, res, H)[0] - x0,
         world_to_pixel(px, py, ox, oy, res, H)[1] - y0)
        for px, py in cl_xy
    ], dtype=np.int32)
    cv2.polylines(vis, [cl_px], isClosed=True, color=(95, 110, 130), thickness=1)

    for ob in obstacles:
        pc, pr = world_to_pixel(ob["x"], ob["y"], ox, oy, res, H)
        pc -= x0
        pr -= y0
        cv2.circle(vis, (pc, pr), 14, (50, 50, 255), 2)
        cv2.circle(vis, (pc, pr), 6, (0, 60, 255), -1)
        cv2.putText(vis, f"OBS {ob['id']} ({ob['side'][0].upper()})",
                    (pc + 16, pr + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 140, 255), 2)

    colors = [(255, 210, 0), (0, 165, 255), (0, 255, 255), (255, 80, 255)]
    for rob, col in zip(formation, colors):
        pc, pr = world_to_pixel(rob["x"], rob["y"], ox, oy, res, H)
        pc -= x0
        pr -= y0
        cv2.circle(vis, (pc, pr), 9, col, -1)
        cv2.circle(vis, (pc, pr), 11, (255, 255, 255), 2)
        cv2.putText(vis, rob["label"], (pc + 15, pr + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2)

    vis_out = cv2.resize(vis, (1280, int(1280 * vis.shape[0] / vis.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.rectangle(vis_out, (15, 15), (610, 105), (15, 18, 25), -1)
    cv2.rectangle(vis_out, (15, 15), (610, 105), (80, 160, 255), 2)
    cv2.putText(vis_out, "SAKHIR CIRCUIT (GROUP 2) - SISHIR TAMANG",
                (28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(vis_out, f"Challenge 1: 5 Static Obstacles (Red) | Length: {total_len:.1f}m",
                (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 160, 255), 1)
    cv2.putText(vis_out, "Challenge 2: 4-Robot Grid (5.0m spacing, Ego at Rear)",
                (28, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 1)

    cv2.imwrite(os.path.join(MEDIA_DIR, "sakhir_track_setup_overview.png"), vis_out)

    print(f"Generated Sakhir centerline ({len(cl_xy)} pts, {total_len:.2f}m) & Sakhir_obs_map!")
    for ob in obstacles:
        print(f"  OBS #{ob['id']}: s={ob['s_m']:6.2f}m | side={ob['side']:5s} | pos=({ob['x']:7.3f}, {ob['y']:7.3f})")
    print("4-Robot Formation:")
    for rob in formation:
        print(f"  {rob['label']:14s}: s={rob['s_m']:5.1f}m | pos=({rob['x']:7.4f}, {rob['y']:7.4f}) | theta={rob['theta']:.4f} | dist_prev={rob.get('dist_from_prev_m', 0.0):.3f}m")


if __name__ == "__main__":
    main()
