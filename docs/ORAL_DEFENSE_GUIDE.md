# Individual Oral Project Defense Guide (Weighting Factor x1.0)

**Student:** Sishir Tamang  
**Course:** Autonomous Vehicles — Final Project (Reactive Controller Competition in F1Tenth)  
**Assigned Track:** Sakhir (Interlagos) — Group 2  

This guide prepares you to answer every technical, conceptual, and code-level question during the mandatory individual oral defense so you retain the full **x1.0 multiplicative weighting factor**.

---

## 1. Core Architecture & ROS 2 Data Flow

**Q1: Explain the overall ROS 2 node and topic architecture of your project.**
- The simulation runs `f1tenth_gym_ros` (`gym_bridge` node) coupled with `nav2_map_server` and `robot_state_publisher` for visualization in RViz2.
- **Challenge 1 (Static Obstacles — 1 robot):**
  - `gym_bridge` loads `Sakhir_obs_map.png` (with 5 static obstacles embedded as occupied cells in the occupancy grid) and publishes `/scan` (`sensor_msgs/LaserScan`, 1080 beams over 4.7 rad) and `/ego_racecar/odom` (`nav_msgs/Odometry`).
  - Our node `static_ftg_node` subscribes to `/scan` and `/ego_racecar/odom`, computes steering and velocity via our 7-stage reactive pipeline (`ReactiveFTGController`), and publishes `/drive` (`ackermann_msgs/AckermannDriveStamped`) plus RViz visualization markers (`/ftg_hud_marker`, `/ftg_target_marker`, `/ftg_trajectory_marker`, `/ftg_path`).
- **Challenge 2 (Dynamic Overtaking — 4 robots):**
  - We extended `gym_bridge.py` from the original 1–2 robot limit to support **1 to 4 simultaneous agents** (`ego_racecar`, `opp1_racecar`, `opp2_racecar`, `opp3_racecar`), each with its own LiDAR topic (`/scan`, `/opp1_scan`, `/opp2_scan`, `/opp3_scan`), odometry topic (`/<ns>/odom`), Ackermann drive topic (`/drive`, `/opp1_drive`, `/opp2_drive`, `/opp3_drive`), TF tree, and color-coded URDF/xacro model in RViz2.
  - `multi_agent_ftg_node` instantiates 4 independent purely-reactive controllers — each robot reads ONLY its own LiDAR scan.

---

## 2. Reactive Follow-the-Gap + Disparity Extender Pipeline

**Q2: Walk through every stage of your Follow-the-Gap controller. Why isn't naive Follow-the-Gap enough on Sakhir?**
- Sakhir (Interlagos) is **344.27 m long** with a narrow corridor width of **~2.20 m** (`2.10–2.28 m`), long high-speed straights, and sharp multi-apex chicanes (Senna 'S', Ferradura, Junção). Naive Follow-the-Gap oscillates on straights ("zigzagging"), clips inside apexes with its rear chassis (tail-strike), and fails to detect mid-corridor obstacles early.
- Our **7-stage pipeline** (`f1tenth_final_project_sakhir/reactive_ftg_controller.py`) solves every failure mode:
  1. **Frontal FOV Cropping (`135°`, `[-67.5°, +67.5°]`):** Discards irrelevant rear beams and sanitizes `NaN`/`Inf` to `[0, 10.0 m]`.
  2. **5-Point Moving Average Convolution:** Smooths single-beam LiDAR quantization noise without blurring major obstacle edges.
  3. **Symmetric UNC Chapel Hill Disparity Extender:** Detects depth jumps `|smoothed[i+1] - smoothed[i]| > 0.35 m` and projects the vehicle's virtual half-width (`W_half = 0.30 m`) across `N_ext = ceil(arctan(W_half / d_closer) / angle_inc)` beams.
     - *Critical Implementation Detail:* Disparities are detected on the **immutable `smoothed` array** and written into `proc`. If you detect disparities on `proc` in-place while iterating right-to-left, rising-edge disparities on right-side obstacles cascade across the entire left passing lane! Reading from `smoothed` guarantees exact left/right symmetry.
  4. **Dynamic Safety Bubble (`R_bubble = 0.38 m`):** Zeros out `ceil(arcsin(R_bubble / d_min) / angle_inc)` rays around the nearest obstacle (and prioritizes forward-cone obstacles in `[-38°, +38°]`) whenever `d_min < 2.6 m`.
  5. **Adaptive Depth-Aware Gap Detection & Hybrid Target Blending:**
     - *Why adaptive thresholding?* A fixed threshold (`1.15 m`) fails to split a mid-corridor obstacle sitting `3.5 m` ahead on a straightaway (since `3.5 m > 1.15 m`), causing the car to aim straight at the obstacle until `< 1.15 m` before impact.
     - By setting `adapt_thresh = min(3.4, 0.52 * P95(proc))`, any obstacle or slower robot splits the free space **3.4+ meters early**, smoothly steering into the open passing lane before arrival.
     - Target index blends gap center and deepest beam: `i_best = 0.70 * i_center + 0.30 * i_deepest` to prevent straightaway zigzagging while favoring open turn exits.
  6. **Lateral Tail-Strike Guard & Steering Rate Limiter:** Checks side LiDAR beams (`|angle| > 65°`). If side wall clearance `< 0.28 m`, dampens aggressive turn-in steering (`× 0.45`) so the rear wheels never clip inner barriers; limits steering slew rate (`0.16 rad/step`) and actuator bounds (`±0.4189 rad`).
  7. **Kinematic Constant-Deceleration Lookahead Braking + Curvature Speed Law:**
     - Combines steering-angle speed ceilings with the kinematic braking equation:
       $$v_{brake} = \sqrt{v_{min}^2 + 2 a_{brake} (d_{eff} - d_{margin})}$$
     - Ensures the car carries up to **9.50 m/s (34.2 km/h)** down Sakhir's straights while always decelerating smoothly before chicanes and obstacles.

---

## 3. Challenge 1 — Static Obstacle Avoidance (5 Obstacles)

**Q3: How were the 5 static obstacles added to the Sakhir map, and how did you verify collision-free avoidance?**
- Using `scripts/generate_static_obstacle_map.py`, we embedded **5 oriented `0.42 m × 0.42 m` occupied obstacle blocks** directly into `Sakhir_obs_map.png` (value `0` = occupied, mirroring the official `Spielberg_obs_map.png` convention), alternating left and right (`±0.40 m` lateral offset from the centerline) across all sectors of the 344.27 m circuit (`s = 20.0 m, 84.8 m, 152.4 m, 250.3 m, 308.7 m`).
- Because the obstacles are part of the occupancy grid PNG, both `f110_gym`'s LiDAR raycaster + collision checker and ROS 2 `nav2_map_server` + RViz2 perceive them identically as physical obstacles.
- Verified in `test/verify_challenge1_static.py`: **10/10 consecutive collision-free forward laps**, **43.090 s fastest lap** (43.261 s average), peak speed **9.50 m/s**, and **0.448–0.571 m minimum clearance** around every single obstacle.

---

## 4. Challenge 2 — Dynamic Obstacle Overtaking (4 Robots, 5m Spacing)

**Q4: How did you configure the 4-robot formation and achieve zero-collision overtaking across 10+ laps?**
- Using arc-length interpolation along `Sakhir_centerline.csv`, we placed the 4 robots at exact **5.000 m consecutive intervals** with **Ego at the rear**:
  - `ego_racecar`: `s = 0.0 m` `(0.0000, 0.0000, θ = -1.3134)`
  - `opp1_racecar`: `s = 5.0 m` `(1.2457, -4.8423, θ = -1.3033)`
  - `opp2_racecar`: `s = 10.0 m` `(2.5782, -9.6614, θ = -1.3058)`
  - `opp3_racecar`: `s = 15.0 m` `(3.8923, -14.4856, θ = -1.3027)`
- **All 4 robots run purely reactive Part 1 algorithms** (zero global cheating):
  - **Ego (`ego_racecar`):** Part 1 Follow-the-Gap + Symmetric Disparity Extender (`max_speed = 7.4 m/s`) plus a forward proximity (TTC) speed guard (`ttc_slow_dist = 1.8 m`) to prevent rear-ending slower traffic in tight corners.
  - **Opponents (`opp1`, `opp2`, `opp3`):** Part 1 Lab 3 **Two-Beam LiDAR PID Right-Wall Follower** (`ReactiveWallFollower`, tracking `d_right = 0.46 m` using beams at `-90°` and `-45°`, cruising at `4.2, 4.3, 4.4 m/s` with their own forward proximity guard).
- **Why does this work so cleanly?** Because the 3 cruising robots hold a smooth right-side line (`~0.46 m` from the right wall), leaving `~1.5 m` of navigable passing room on the left, while Ego's reactive Disparity Extender + Adaptive Gap Threshold splits each opponent car out of the LiDAR scan and executes clean overtakes on straights and sweeping curves.
- **Verified Result:** All 4 robots complete `>= 10` consecutive forward laps (**Ego: 21 laps**, **Opp1/Opp2/Opp3: 10 laps each**) with **0 collisions**, **60 clean overtakes** (`19` on Opp1, `20` on Opp2, `21` on Opp3), **49.540 s** Ego best lap, and **0.776 m** minimum car-to-car clearance across the entire run!

---

## 5. Lap Counter, Lap Timer & Overtake Detection

**Q5: How do your Lap Counter and Lap Timer avoid false double-counting at the start/finish line?**
- Implemented in `f1tenth_final_project_sakhir/lap_tracker.py` (`LapTracker`) using **two-stage spatial + temporal hysteresis**:
  1. **Arming Threshold (`arm_distance_m = 15.0 m`):** The finish gate is disarmed at launch and only arms after the vehicle drives more than `15.0 m` away from its start pose.
  2. **Finish Gate Radius (`2.4–2.6 m`) + Temporal Debounce (`min_lap_time_s = 15.0 s`):** A lap increments only when `has_left_start == True`, Euclidean distance to start `< gate_radius`, and elapsed time `>= 15.0 s`.
  3. **Forward-Direction Verification:** During validation, we also verify `cos(θ - θ_start) > 0.5` and `315 m <= lap_distance <= 365 m` so a U-turn can never be counted as a valid lap.
- **Overtake Detection (`OvertakeTracker`):** Projects each car's `(x, y)` pose onto the Sakhir centerline arc-length `s ∈ [0, 344.27 m]`, unwraps cyclic wrap-around, and logs an overtake event whenever Ego transitions from behind (`rel < -1.5 m`) to ahead (`rel > +1.2 m`) of an opponent.

---

## 6. ROS 2 Bag Recording, Inspection & Replay

**Q6: How do you record, verify, and replay simulation telemetry using `ros2 bag`?**
- **Record all topics:**
  ```bash
  mkdir -p rosbags && cd rosbags
  ros2 bag record -a -o f1tenth_run_01
  ```
  The `-a` flag subscribes to every active ROS 2 topic (`/scan`, `/ego_racecar/odom`, `/drive`, `/tf`, `/tf_static`, `/ftg_hud_marker`, `/ftg_path`, plus opponent topics in Challenge 2), storing messages in SQLite3 (`.db3`) format with a `metadata.yaml` manifest. Press `Ctrl + C` to cleanly flush and close the bag.
- **Inspect recorded bag:**
  ```bash
  ros2 bag info f1tenth_run_01
  ```
  Displays duration, total message count, topic list, message types, and storage format (`sqlite3`).
- **Replay at real-time or half speed (for slow-motion debugging of overtakes):**
  ```bash
  ros2 bag play f1tenth_run_01
  ros2 bag play f1tenth_run_01 --rate 0.5
  ```
