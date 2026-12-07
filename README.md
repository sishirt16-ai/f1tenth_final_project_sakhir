# Final Project — Reactive Controller Competition in F1Tenth (Sakhir Circuit)

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-brightgreen.svg)](https://docs.ros.org/en/humble/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![F1Tenth](https://img.shields.io/badge/F1Tenth-Gym%20ROS-red.svg)](https://f1tenth.org/)
[![Challenge 1](https://img.shields.io/badge/Challenge%201-10%2F10%20Laps%20(54.10s%20Best)-success.svg)](data/challenge1_static_10_laps.csv)
[![Challenge 2](https://img.shields.io/badge/Challenge%202-4%20Robots%20%E2%89%A510%20Laps%20(53%20Overtakes)-success.svg)](data/challenge2_dynamic_10_laps.csv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

- **Student:** Sishir Tamang
- **Course:** Autonomous Vehicles — Final Project (40 Points)
- **Assigned Track:** **Sakhir** — **Group 2**
- **Simulator:** Official [F1Tenth ROS 2 Simulator (`widegonz/F1Tenth-Repository`)](https://github.com/widegonz/F1Tenth-Repository) extended to support 1–4 simultaneous agents

---

## Table of Contents

1. [Project Overview & Verified Results](#1-project-overview--verified-results)
2. [Track Setup: 5 Static Obstacles & 4-Robot 5.0m Grid](#2-track-setup-5-static-obstacles--4-robot-50m-grid)
3. [Reactive Control Approach & Mathematical Formulation](#3-reactive-control-approach--mathematical-formulation)
4. [ROS 2 System Architecture (1-Car & 4-Car Multi-Agent)](#4-ros-2-system-architecture-1-car--4-car-multi-agent)
5. [Lap Counter, Lap Timer & Overtake Telemetry](#5-lap-counter-lap-timer--overtake-telemetry)
6. [Repository Code Structure](#6-repository-code-structure)
7. [Installation, Build & Execution Instructions](#7-installation-build--execution-instructions)
8. [ROS 2 Bag Recording, Inspection & Replay](#8-ros-2-bag-recording-inspection--replay)
9. [Experimental Results & Video Evidence](#9-experimental-results--video-evidence)
10. [Oral Project Defense Preparation](#10-oral-project-defense-preparation)

---

## 1. Project Overview & Verified Results

This repository delivers a complete, individually engineered **Reactive Follow-the-Gap (FTG) + Symmetric Disparity Extender** autonomous racing stack for the **Sakhir** circuit (`438.93 m` lap length, `~2.28 m` corridor width), validated across both official Final Project competition challenges:

| Metric | Challenge 1 (5 Static Obstacles) | Challenge 2 (4-Robot Dynamic Overtaking) |
| :--- | :---: | :---: |
| **Track Map** | `Sakhir_obs_map.png` (5 embedded obstacles) | `Sakhir_map.png` (4 robots, `5.00 m` spacing) |
| **Consecutive Laps Completed** | **10 / 10** (strict forward heading) | **Ego: 19**, **Opp1: 10**, **Opp2: 10**, **Opp3: 10** |
| **Total Collisions** | **0** | **0** (across all 4 robots) |
| **Ego Fastest Lap** | **54.100 s** | **63.720 s** (while overtaking 3 moving robots) |
| **Ego Average Lap** | **54.370 s** | **64.021 s** |
| **Ego Peak Speed** | **9.50 m/s (34.2 km/h)** | **7.40 m/s (26.6 km/h)** |
| **Minimum Safety Clearance** | **0.479 – 0.596 m** around all 5 obstacles | **0.657 m** minimum car-to-car separation |
| **Clean Overtakes (Ego from Rear)** | N/A | **53 total** (`Opp1: 20`, `Opp2: 17`, `Opp3: 16`) |

---

## 2. Track Setup: 5 Static Obstacles & 4-Robot 5.0m Grid

![Sakhir Final Project Track Setup](media/sakhir_track_setup_overview.png)

### Challenge 1 — 5 Static Obstacles (`maps/Sakhir_obs_map.png`)
Five `0.42 m × 0.42 m` static obstacle blocks are embedded directly into the occupancy grid PNG (`0` = occupied, matching `Spielberg_obs_map.png`) by [`scripts/generate_static_obstacle_map.py`](scripts/generate_static_obstacle_map.py), alternating left and right across all sectors so the reactive controller must actively weave around each barrier:

| Obstacle | Arc-Length `s` (m) | Side | Lateral Offset (m) | World Pose `(x, y)` (m) | Verified Min Clearance (m) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **OBS 1** | 52.78 | Left | +0.40 | `(1.943, 52.738)` | **0.560 m** |
| **OBS 2** | 114.33 | Right | -0.40 | `(54.572, 50.518)` | **0.532 m** |
| **OBS 3** | 205.87 | Left | +0.40 | `(24.406, 31.623)` | **0.540 m** |
| **OBS 4** | 301.41 | Right | -0.40 | `(32.756, -3.198)` | **0.479 m** |
| **OBS 5** | 376.57 | Left | +0.40 | `(23.214, -27.431)` | **0.596 m** |

### Challenge 2 — 4-Robot Consecutive 5.00 m Formation (`data/formation_4cars.json`)
The original robot (`ego_racecar`) starts at the **rear of the formation** (`s = 0.0 m`), behind three additional robots spaced exactly **5.000 m** apart along the Sakhir centerline:

| Robot Namespace | Role & Algorithm (Part 1) | Arc-Length `s` | World Pose `(x, y, θ)` | Distance from Previous |
| :--- | :--- | :---: | :---: | :---: |
| `ego_racecar` | **Rear (Overtaker)** — Follow-the-Gap + Disparity Extender (`7.4 m/s`) | `0.0 m` | `(0.0000, 0.0000, 1.5248)` | — |
| `opp1_racecar` | **Opponent 1** — PID Right-Wall Follower (`4.6 m/s`) | `5.0 m` | `(0.2268, 4.9948, 1.5242)` | **5.000 m** |
| `opp2_racecar` | **Opponent 2** — PID Right-Wall Follower (`4.7 m/s`) | `10.0 m` | `(0.4524, 9.9897, 1.5233)` | **5.000 m** |
| `opp3_racecar` | **Opponent 3** — PID Right-Wall Follower (`4.8 m/s`) | `15.0 m` | `(0.6784, 14.9846, 1.5247)` | **5.000 m** |

---

## 3. Reactive Control Approach & Mathematical Formulation

Both controllers are **100% purely reactive** (computing steering and velocity exclusively from live 2D `LaserScan` readings without global path cheating):

### A. Ego Controller — 7-Stage Follow-the-Gap + Symmetric Disparity Extender (`reactive_ftg_controller.py`)
1. **Frontal FOV Windowing & Sanitization:** Crops the 1080-beam LiDAR scan to the frontal cone (`135°` in Challenge 1, `124°` in Challenge 2) and clamps `NaN`/`±∞` to `[0, 10.0 m]`.
2. **5-Point Moving Average Smoothing:** Filters single-ray quantization noise via convolution.
3. **Symmetric UNC Disparity Extender (Non-Cascading):** Detects depth jumps `|r_smooth[i+1] - r_smooth[i]| > 0.35 m` on the immutable smoothed scan and extends the closer range across `W_half = 0.30 m`:
   $$\Delta\theta = \arctan\!\left(\frac{W_{half}}{d_{closer}}\right), \qquad N_{ext} = \left\lceil\frac{\Delta\theta}{\Delta\alpha}\right\rceil$$
4. **Forward-Prioritized Dynamic Safety Bubble:** Zeros rays within `R_bubble = 0.38 m` around the closest obstacle.
5. **Adaptive Depth-Aware Gap Detection & Hybrid Target Blending:** Computes `τ = min(3.4 m, 0.52 · P95(proc))` so mid-corridor obstacles and slower robots split the open passing lane **3.4+ m early**, then blends gap center (`70–72%`) with deepest beam (`28–30%`).
6. **Lateral Tail-Strike Guard & Slew-Rate Limiter:** Dampens steering (`× 0.45`) if side clearance (`|angle| > 65°`) `< 0.28 m`; rate-limits steering (`0.16 rad/step`) within `±0.4189 rad`.
7. **Curvature Speed Law + Kinematic Lookahead Braking (+ TTC Guard in Multi-Agent Mode):**
   $$v_{brake} = \sqrt{v_{min}^2 + 2\,a_{brake}\,(d_{eff} - d_{margin})}$$

### B. Opponent Controllers — Part 1 Lab 3 Two-Beam PID Right-Wall Follower (`reactive_wall_follower.py`)
Each of the 3 opponent robots independently tracks `d_ref = 0.46 m` from the right wall using beams at `-90°` and `-45°` (`θ = 45°`):
$$\alpha = \arctan\!\left(\frac{a\cos\theta - b}{a\sin\theta}\right), \quad D_{t+1} = b\cos\alpha + L\sin\alpha, \quad \delta_t = K_p (d_{ref} - D_{t+1}) + K_d \Delta e$$

---

## 4. ROS 2 System Architecture (1-Car & 4-Car Multi-Agent)

`f1tenth_gym_ros/gym_bridge.py` (backed up in [`simulator_patch/`](simulator_patch/)) is extended from 1–2 agents to **1–4 simultaneous agents**, each with its own LiDAR topic, odometry topic, Ackermann drive topic, TF tree, and color-coded URDF model.

---

## 5. Lap Counter, Lap Timer & Overtake Telemetry

Implemented in [`f1tenth_final_project_sakhir/lap_tracker.py`](f1tenth_final_project_sakhir/lap_tracker.py) with spatial hysteresis (`arm_distance_m = 15.0 m`, `gate_radius_m = 2.5–2.6 m`), `20.0 s` debounce, CSV logging, live RViz2 3D HUD (`/ftg_hud_marker`), and always-on-top PyQt5 overlay (`rviz_telemetry_hud.py`).

---

## 6. Repository Code Structure

```text
f1tenth_final_project_sakhir/
├── README.md / LICENSE / package.xml / setup.py / setup.cfg
├── f1tenth_final_project_sakhir/
│   ├── reactive_ftg_controller.py             # 7-Stage FTG + Symmetric Disparity Extender
│   ├── reactive_wall_follower.py              # Part 1 Lab 3 Two-Beam PID Wall Follower
│   ├── lap_tracker.py                         # Lap Counter, Lap Timer & Overtake Detector
│   ├── static_ftg_node.py                     # ROS 2 Node — Challenge 1 (5 Static Obstacles)
│   ├── multi_agent_ftg_node.py                # ROS 2 Node — Challenge 2 (4-Robot Overtaking)
│   └── rviz_telemetry_hud.py                  # Always-on-top Live Speed/Timer/Lap HUD
├── config/                                    # 1-car & 4-car YAML + RViz2 config
├── launch/                                    # challenge1_static & challenge2_dynamic launch
├── maps/                                      # Sakhir_map, Sakhir_obs_map, Sakhir_centerline
├── simulator_patch/                           # Multi-agent (1..4) gym_bridge + xacros
├── scripts/                                   # Map gen, HD video renderers, rosbag & RViz2 scripts
├── test/                                      # Automated 10-lap Challenge 1 & 2 verification
├── data/                                      # Lap CSVs, overtake logs, obstacle & grid JSONs
├── rosbags/                                   # f1tenth_run_01 & f1tenth_run_02 info & manifests
├── media/                                     # HD MP4 Videos + Proof PNGs
└── docs/ORAL_DEFENSE_GUIDE.md                 # Oral defense Q&A guide
```

---

## 7. Installation, Build & Execution Instructions

```bash
# Link & build in ~/F1Tenth-Repository
cp maps/Sakhir_obs_map.* ~/F1Tenth-Repository/src/f1tenth_gym_ros/maps/
cp simulator_patch/gym_bridge.py ~/F1Tenth-Repository/src/f1tenth_gym_ros/f1tenth_gym_ros/
cp simulator_patch/opp*_racecar.xacro ~/F1Tenth-Repository/src/f1tenth_gym_ros/launch/
ln -sfn "$(pwd)" ~/F1Tenth-Repository/src/f1tenth_final_project_sakhir

source /opt/ros/humble/setup.bash
cd ~/F1Tenth-Repository
colcon build --packages-select f1tenth_gym_ros f1tenth_final_project_sakhir --symlink-install
source install/setup.bash

# Launch Challenge 1 (5 Static Obstacles + RViz2 + Live Telemetry HUD)
ros2 launch f1tenth_final_project_sakhir challenge1_static.launch.py

# Launch Challenge 2 (4 Robots in 5.0m Grid + RViz2 + Live Telemetry HUD)
ros2 launch f1tenth_final_project_sakhir challenge2_dynamic.launch.py
```

---

## 8. ROS 2 Bag Recording, Inspection & Replay

```bash
mkdir -p rosbags && cd rosbags
ros2 bag record -a -o f1tenth_run_01
# Press Ctrl + C when done
ros2 bag info f1tenth_run_01
ros2 bag play f1tenth_run_01
ros2 bag play f1tenth_run_01 --rate 0.5
```

---

## 9. Experimental Results & Video Evidence

- **Challenge 1 Video:** [`media/Challenge1_Static_Obstacles_10_Laps_Sakhir.mp4`](media/Challenge1_Static_Obstacles_10_Laps_Sakhir.mp4) (`10/10` laps, `0` collisions, `54.100 s` best lap)
- **Challenge 2 Video:** [`media/Challenge2_Dynamic_Overtaking_4Robots_10_Laps_Sakhir.mp4`](media/Challenge2_Dynamic_Overtaking_4Robots_10_Laps_Sakhir.mp4) (`Ego: 19`, `Opp1/2/3: 10/10/10`, `0` collisions, `53` overtakes)

| Challenge 1 (10/10 Laps, 5 Obstacles) | Challenge 2 (4 Robots >= 10 Laps, 53 Overtakes) |
| :---: | :---: |
| ![Challenge 1 Proof](media/challenge1_10_laps_proof.png) | ![Challenge 2 Proof](media/challenge2_10_laps_proof.png) |

---

## 10. Oral Project Defense Preparation

See [`docs/ORAL_DEFENSE_GUIDE.md`](docs/ORAL_DEFENSE_GUIDE.md) for detailed technical answers covering ROS 2 architecture, symmetric Disparity Extender math, adaptive depth-aware gap splitting, PID wall-following opponents, spatial-hysteresis lap counting, and `ros2 bag` workflows.
## yt code
https://youtu.be/rZmoVrlLeXg?si=X27tf9uYLNAkM8wS
