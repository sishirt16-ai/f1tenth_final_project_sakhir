#!/usr/bin/env python3
"""
FILE: reactive_ftg_controller.py
PURPOSE:
    Core purely reactive FTG (Follow-the-Gap) + Disparity Extender steering and
    speed controller for the F1Tenth Autonomous Racing Final Project on the
    Sakhir (Interlagos) circuit (Group 2).

HOW IT WORKS (7-STAGE PIPELINE):
    This file takes raw 2D (Two-Dimensional) LiDAR (Light Detection and Ranging)
    distance readings and outputs a safe steering angle and velocity command
    without needing a pre-computed global map or path.
      Stage 1: Crop LiDAR to frontal FOV (Field of View) and clean NaN (Not a Number) / Inf (Infinity)
      Stage 2: Smooth noisy LiDAR beams using a 5-point moving average filter
      Stage 3: Symmetric UNC (University of North Carolina) Disparity Extender to inflate obstacle/wall edges
      Stage 4: Dynamic Safety Bubble around the closest obstacle so the car avoids grazing it
      Stage 5: Adaptive depth-aware free-space gap detection & target angle blending
      Stage 6: Lateral tail-strike guard (protects rear wheels from clipping walls) + steering rate limit
      Stage 7: Curvature speed schedule + kinematic lookahead braking + optional TTC (Time-To-Collision) guard

USED BY:
    - Challenge 1 (Static Obstacles): Ego (Main Controlled Vehicle) navigating 5 static obstacles
    - Challenge 2 (Dynamic Overtaking): Ego overtaking 3 opponent robots

Author: Sishir Tamang (Group 2 - Sakhir)
"""

from dataclasses import dataclass
import numpy as np  # np (NumPy - Numerical Python array library)


@dataclass
class FTGConfig:
    """
    Configuration dataclass holding all tunable parameters for the FTG (Follow-the-Gap) controller.
    Every parameter controls a physical safety margin or speed behavior of the 1/10-scale car.
    """
    max_speed: float = 8.8               # Maximum straight-line velocity in m/s (meters per second)
    min_speed: float = 2.45              # Minimum cornering velocity in m/s (meters per second)
    a_brake: float = 6.0                 # Assumed braking deceleration in m/s^2 (meters per second squared)
    d_margin: float = 1.85               # Safety lookahead distance buffer before braking in m (meters)
    fov_degrees: float = 135.0           # Frontal LiDAR FOV (Field of View) cone width in deg (degrees)
    max_lidar_dist: float = 10.0         # Maximum LiDAR range cap in m (meters) to ignore distant noise
    bubble_radius: float = 0.42          # Safety bubble radius around closest obstacle in m (meters)
    bubble_trigger_dist: float = 2.5     # Distance threshold in m (meters) below which safety bubble activates
    car_width_half: float = 0.31         # Half-width of car + safety margin in m (meters) for Disparity Extender
    disparity_threshold: float = 0.38    # Depth jump in m (meters) between adjacent rays that marks an edge
    gap_distance_threshold: float = 1.15 # Baseline minimum depth in m (meters) to consider a ray "free space"
    # Adaptive depth thresholding splits mid-corridor obstacles & slower cars early (3+ meters ahead)
    adaptive_gap_ratio: float = 0.78     # Fraction of P95 (95th Percentile) depth used as dynamic gap threshold
    adaptive_gap_cap: float = 6.0        # Upper cap in m (meters) on the adaptive gap threshold
    min_gap_beams: int = 12              # Minimum contiguous LiDAR beams needed to count as a passable gap
    alpha_blend: float = 0.65            # Weight between gap center (alpha) and deepest beam (1 - alpha)
    steer_rate_limit: float = 0.16       # Max steering change per step in rad (radians) for smooth motion
    max_steer: float = 0.4189            # Physical Ackermann steering limit (~24 deg / 0.4189 rad)
    lateral_guard_dist: float = 0.28     # Side wall clearance in m (meters) triggering tail-strike damping
    # Multi-agent overtaking & car-following safety options (used in Challenge 2)
    overtake_mode: bool = False          # Enables multi-gap passing lane scoring when True
    use_ttc_guard: bool = False          # Enables TTC (Time-To-Collision) forward proximity braking when True
    ttc_slow_dist: float = 1.75          # Distance in m (meters) ahead to start slowing down behind another car
    ttc_stop_dist: float = 0.72          # Emergency close-range distance in m (meters) for minimum creep speed
    wall_bias_offset: float = 0.0        # Optional small steering bias (+left / -right) in rad (radians)
    gap_lane_frac: float = 0.50          # Position inside chosen gap: 0.50=center, <0.5=right lane, >0.5=left lane


class ReactiveFTGController:
    """
    7-Stage Reactive FTG (Follow-the-Gap) Controller with Symmetric Disparity Extender,
    Dynamic Safety Bubble, Anti-Zigzag Target Blending, Lateral Tail-Strike Protection,
    and Kinematic Lookahead Braking.
    """

    def __init__(self, config: FTGConfig = None):
        """
        Initialize the FTG (Follow-the-Gap) controller with an FTGConfig object.
        Stores previous steering state for rate limiting and debug telemetry for visualization.
        """
        self.cfg = config if config is not None else FTGConfig()  # cfg (Configuration)
        self.prev_steer = 0.0         # Previous steering command in rad (radians)
        self.last_target_angle = 0.0  # Last chosen gap target heading in rad (radians)
        self.last_target_dist = 0.0   # Distance to last chosen gap target in m (meters)
        self.last_min_front = 10.0    # Minimum clearance directly ahead in m (meters)

    def reset(self):
        """Reset internal controller memory (previous steering and debug values) before a new run."""
        self.prev_steer = 0.0
        self.last_target_angle = 0.0
        self.last_target_dist = 0.0
        self.last_min_front = 10.0

    @staticmethod
    def _extract_gaps(mask: np.ndarray, min_width: int = 1):
        """
        Scan a boolean free-space mask and return all contiguous (unbroken) safe gaps.

        Args:
            mask: 1D (One-Dimensional) boolean array where True means a LiDAR beam is safe/open.
            min_width: Minimum number of consecutive True beams required to keep a gap.

        Returns:
            List of (start_index, end_index) tuples representing each valid gap.
        """
        gaps = []
        in_gap = False
        g_start = 0  # g_start (Gap Start Index)
        n = len(mask)
        for i in range(n):
            if mask[i]:
                if not in_gap:
                    in_gap = True
                    g_start = i
            else:
                if in_gap:
                    in_gap = False
                    if (i - g_start) >= min_width:
                        gaps.append((g_start, i - 1))
        # Close the final gap if the array ends while still inside free space
        if in_gap and (n - g_start) >= min_width:
            gaps.append((g_start, n - 1))
        return gaps

    def compute_control(self, ranges: np.ndarray, angle_min: float, angle_inc: float):
        """
        Main control function: compute (steering_angle, speed) purely from a 2D LiDAR scan.

        Args:
            ranges: 1D array of raw LiDAR (Light Detection and Ranging) distances in m (meters).
            angle_min: Angle of the first LiDAR beam (index 0) in rad (radians).
            angle_inc: Angular spacing (angle increment) between consecutive beams in rad (radians).

        Returns:
            steer (float): Ackermann steering command in rad (radians), +left / -right.
            speed (float): Target longitudinal speed in m/s (meters per second).
            debug (dict): Dictionary containing target angle, target distance, and clearances.
        """
        ranges = np.asarray(ranges, dtype=np.float64)
        num_beams = len(ranges)
        if num_beams == 0:
            return 0.0, 0.0, {"target_angle": 0.0, "target_dist": 0.0, "min_front": 0.0}

        # Build the exact angle (in radians) for every LiDAR beam
        scan_angles = angle_min + np.arange(num_beams, dtype=np.float64) * angle_inc
        fov_half = np.radians(self.cfg.fov_degrees) / 2.0  # Half of frontal FOV (Field of View)

        # --- STAGE 1: Frontal FOV (Field of View) Cropping & NaN/Inf Sanitization ---
        # Keep only beams inside [-fov/2, +fov/2] and replace invalid sensor readings safely
        fov_mask = np.abs(scan_angles) <= fov_half
        sub_ranges = ranges[fov_mask]   # sub_ranges (Cropped frontal range subset)
        sub_angles = scan_angles[fov_mask]
        n_sub = len(sub_ranges)
        if n_sub < 5:
            return 0.0, 0.0, {"target_angle": 0.0, "target_dist": 0.0, "min_front": 0.0}

        sub_ranges = np.nan_to_num(sub_ranges, nan=0.0, posinf=self.cfg.max_lidar_dist, neginf=0.0)
        sub_ranges = np.clip(sub_ranges, 0.0, self.cfg.max_lidar_dist)

        # --- STAGE 2: 5-Point Moving Average Spatial Smoothing ---
        # Reduces single-ray sensor jitter while preserving sharp wall/obstacle edges
        kernel = np.ones(5, dtype=np.float64) / 5.0
        smoothed = np.convolve(sub_ranges, kernel, mode="same")
        proc = smoothed.copy()  # proc (Processed LiDAR array that will hold inflated obstacles)

        # --- STAGE 3: Symmetric UNC (University of North Carolina) Disparity Extender ---
        # When adjacent beams jump by > disparity_threshold, extend the closer distance sideways
        # by car_width_half so the car's physical body will never clip an obstacle corner.
        # IMPORTANT: Always read diffs from immutable `smoothed` (not `proc`) to prevent cascading!
        disp_thresh = self.cfg.disparity_threshold  # disp_thresh (Disparity Threshold)
        half_w = self.cfg.car_width_half            # half_w (Vehicle Half-Width Safety Margin)
        for i in range(n_sub - 1):
            diff = smoothed[i + 1] - smoothed[i]
            if abs(diff) > disp_thresh:
                if diff > 0.0:
                    # Beam i is closer than beam i+1 -> extend beam i's distance leftward (higher indices)
                    d_closer = smoothed[i]
                    if d_closer > 0.05:
                        ext_angle = np.arctan(half_w / d_closer)
                        n_ext = int(np.ceil(ext_angle / angle_inc))
                        end_i = min(n_sub, i + 1 + n_ext)
                        proc[i + 1 : end_i] = np.minimum(proc[i + 1 : end_i], d_closer)
                else:
                    # Beam i+1 is closer than beam i -> extend beam i+1's distance rightward (lower indices)
                    d_closer = smoothed[i + 1]
                    if d_closer > 0.05:
                        ext_angle = np.arctan(half_w / d_closer)
                        n_ext = int(np.ceil(ext_angle / angle_inc))
                        start_i = max(0, i - n_ext)
                        proc[start_i : i + 1] = np.minimum(proc[start_i : i + 1], d_closer)

        # --- STAGE 4: Dynamic Safety Bubble Around Closest Obstacle ---
        # Zero out all rays within angular radius arcsin(bubble_radius / closest_dist)
        closest_idx = int(np.argmin(proc))
        closest_dist = float(proc[closest_idx])
        if 0.05 < closest_dist < self.cfg.bubble_trigger_dist:
            bubble_angle = np.arcsin(min(1.0, self.cfg.bubble_radius / closest_dist))
            n_bubble = int(np.ceil(bubble_angle / angle_inc))
            b_start = max(0, closest_idx - n_bubble)
            b_end = min(n_sub, closest_idx + n_bubble + 1)
            proc[b_start:b_end] = 0.0

        # Secondary forward-cone bubble protects against an obstacle directly ahead ([-38 deg, +38 deg])
        # so a close side wall cannot "steal" the only safety bubble during static obstacle runs
        if not self.cfg.overtake_mode:
            front_cone = np.abs(sub_angles) <= np.radians(38.0)
            if np.any(front_cone):
                front_indices = np.where(front_cone)[0]
                front_vals = proc[front_indices]
                pos_mask = front_vals > 0.05
                if np.any(pos_mask):
                    rel_min = int(np.argmin(np.where(pos_mask, front_vals, 999.0)))
                    f_idx = int(front_indices[rel_min])
                    f_dist = float(proc[f_idx])
                    if 0.05 < f_dist < self.cfg.bubble_trigger_dist:
                        b_ang = np.arcsin(min(1.0, (self.cfg.bubble_radius * 0.90) / f_dist))
                        n_b = int(np.ceil(b_ang / angle_inc))
                        proc[max(0, f_idx - n_b) : min(n_sub, f_idx + n_b + 1)] = 0.0

        # --- STAGE 5: Adaptive Depth-Aware Gap Detection & Hybrid Target Selection ---
        # Compute P95 (95th Percentile) range to distinguish open straights from tight corners
        p95 = float(np.percentile(smoothed, 95))
        is_straight_corridor = (p95 >= 5.5) and (abs(self.prev_steer) < 0.12)

        gaps = []
        use_adaptive = self.cfg.adaptive_gap_ratio > 0.0
        if self.cfg.overtake_mode and not is_straight_corridor:
            # In tight corners during overtake_mode, disable aggressive splitting to follow safely
            use_adaptive = False

        if use_adaptive:
            # Raise free-space threshold dynamically so mid-track obstacles split the gap 3+ meters early
            p95_proc = float(np.percentile(proc, 95))
            adapt_thresh = min(self.cfg.adaptive_gap_cap, self.cfg.adaptive_gap_ratio * p95_proc)
            if adapt_thresh > self.cfg.gap_distance_threshold:
                gaps = self._extract_gaps(proc >= adapt_thresh, min_width=self.cfg.min_gap_beams)

        # Fallback to baseline gap threshold if adaptive threshold found no wide gap (e.g., tight hairpin)
        if not gaps:
            gaps = self._extract_gaps(proc >= self.cfg.gap_distance_threshold, min_width=1)

        if not gaps:
            # Emergency fallback: aim at the single deepest smoothed ray
            best_idx = int(np.argmax(smoothed))
        else:
            if self.cfg.overtake_mode and len(gaps) > 1:
                def gap_score(g):
                    """Score each candidate gap by width, depth, and forward alignment (cos^3)."""
                    gs, ge = g
                    width = ge - gs + 1
                    seg = proc[gs : ge + 1]
                    depth = float(np.percentile(seg, 85))
                    mid_angle = float(sub_angles[(gs + ge) // 2])
                    fwd_align = max(0.15, float(np.cos(mid_angle)) ** 3)
                    return width * (0.45 + 0.55 * depth) * fwd_align
                chosen_gap = max(gaps, key=gap_score)
            else:
                # Standard Follow-the-Gap: select the widest contiguous navigable corridor
                chosen_gap = max(gaps, key=lambda g: g[1] - g[0])

            gs, ge = chosen_gap  # gs (Gap Start Index), ge (Gap End Index)
            center_idx = int(round(gs + self.cfg.gap_lane_frac * (ge - gs)))
            deepest_idx = gs + int(np.argmax(proc[gs : ge + 1]))
            # Anti-zigzag blend between gap center and deepest ray inside the gap
            best_idx = int(round(self.cfg.alpha_blend * center_idx + (1.0 - self.cfg.alpha_blend) * deepest_idx))
            best_idx = int(np.clip(best_idx, 0, n_sub - 1))

        raw_steer = float(sub_angles[best_idx])
        if self.cfg.wall_bias_offset != 0.0 and abs(raw_steer) < 0.14:
            raw_steer += self.cfg.wall_bias_offset

        # --- STAGE 6: Lateral Tail-Strike Guard & Steering Rate Limiter ---
        # Inspect side beams (> +65 deg left, < -65 deg right) so rear wheels do not clip inner walls
        full_clean = np.nan_to_num(ranges, nan=self.cfg.max_lidar_dist, posinf=self.cfg.max_lidar_dist, neginf=0.0)
        lat_left_mask = scan_angles > np.radians(65.0)
        lat_right_mask = scan_angles < np.radians(-65.0)
        min_left = float(np.min(full_clean[lat_left_mask])) if np.any(lat_left_mask) else 1.0
        min_right = float(np.min(full_clean[lat_right_mask])) if np.any(lat_right_mask) else 1.0

        if raw_steer > 0.12 and min_left < self.cfg.lateral_guard_dist:
            raw_steer = max(0.0, raw_steer * 0.45)
        elif raw_steer < -0.12 and min_right < self.cfg.lateral_guard_dist:
            raw_steer = min(0.0, raw_steer * 0.45)

        if self.cfg.overtake_mode:
            if min_left < 0.25 and min_right > 0.35:
                raw_steer = min(raw_steer, -0.07)
            elif min_right < 0.25 and min_left > 0.35:
                raw_steer = max(raw_steer, 0.07)

        # Smooth steering transitions using slew-rate clamping and physical servo limits
        steer_diff = raw_steer - self.prev_steer
        steer = self.prev_steer + float(np.clip(steer_diff, -self.cfg.steer_rate_limit, self.cfg.steer_rate_limit))
        steer = float(np.clip(steer, -self.cfg.max_steer, self.cfg.max_steer))
        self.prev_steer = steer

        # --- STAGE 7: Curvature Speed Mapping + Kinematic Lookahead Braking ---
        abs_steer = abs(steer)
        steer_deg = float(np.degrees(abs_steer))
        target_dist = float(sub_ranges[best_idx])

        # Check narrow forward cone ([-7 deg, +7 deg]) to gauge straight-ahead stopping distance
        fwd_mask = np.abs(sub_angles) < np.radians(7.0)
        fwd_dist = float(np.mean(sub_ranges[fwd_mask])) if np.any(fwd_mask) else 3.0
        min_front = float(np.min(sub_ranges[fwd_mask])) if np.any(fwd_mask) else target_dist
        effective_clearance = min(fwd_dist, target_dist)

        # Speed ceiling based on steering sharpness (prevents lateral tire slip in turns)
        if steer_deg < 4.0:
            v_curv = self.cfg.max_speed
        elif steer_deg < 8.0:
            v_curv = self.cfg.max_speed * 0.90
        elif steer_deg < 13.0:
            v_curv = self.cfg.max_speed * 0.70
        elif steer_deg < 18.0:
            v_curv = self.cfg.max_speed * 0.50
        else:
            v_curv = self.cfg.min_speed

        # Kinematic constant-deceleration braking law: v = sqrt(v_min^2 + 2 * a_brake * (d - d_margin))
        if effective_clearance <= self.cfg.d_margin:
            v_brake = self.cfg.min_speed
        else:
            v_brake = float(np.sqrt(self.cfg.min_speed ** 2 + 2.0 * self.cfg.a_brake * (effective_clearance - self.cfg.d_margin)))

        speed = max(self.cfg.min_speed, min(self.cfg.max_speed, min(v_curv, v_brake)))

        # Optional TTC (Time-To-Collision) forward proximity guard for multi-car traffic
        if self.cfg.use_ttc_guard:
            cone_deg = 9.0 if (not self.cfg.overtake_mode or is_straight_corridor) else 16.0
            bumper_mask = np.abs(sub_angles) <= np.radians(cone_deg)
            narrow_min = float(np.min(sub_ranges[bumper_mask])) if np.any(bumper_mask) else min_front
            eff_slow = self.cfg.ttc_slow_dist if is_straight_corridor else (self.cfg.ttc_slow_dist + 0.55)
            if narrow_min < self.cfg.ttc_stop_dist:
                speed = min(speed, 0.70)
            elif narrow_min < eff_slow:
                ratio = (narrow_min - self.cfg.ttc_stop_dist) / max(eff_slow - self.cfg.ttc_stop_dist, 1e-3)
                v_prox = 0.70 + (ratio ** 1.1) * (self.cfg.max_speed - 0.70)
                speed = min(speed, v_prox)

        self.last_target_angle = float(sub_angles[best_idx])
        self.last_target_dist = target_dist
        self.last_min_front = min_front

        return steer, float(speed), {
            "target_angle": self.last_target_angle,
            "target_dist": target_dist,
            "min_front": min_front,
            "closest_dist": closest_dist,
            "num_gaps": len(gaps),
        }
