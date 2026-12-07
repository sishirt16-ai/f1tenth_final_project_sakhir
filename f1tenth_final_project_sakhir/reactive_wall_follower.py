#!/usr/bin/env python3
"""
FILE: reactive_wall_follower.py
PURPOSE:
    Purely reactive 2D (Two-Dimensional) LiDAR (Light Detection and Ranging)
    PID (Proportional-Integral-Derivative) Right-Wall Follower controller
    based on F1Tenth Part 1 Lab 3 (Wall Follower).

USED BY:
    - Challenge 2 (Dynamic Overtaking): Controls the 3 additional opponent
      robots (opp1_racecar, opp2_racecar, opp3_racecar) so they smoothly track
      a fixed clearance along the right wall (~0.46 m), leaving a clean left
      passing corridor for Ego (Main Controlled Vehicle) to overtake safely.

Author: Sishir Tamang (Group 2 - Sakhir)
"""

from dataclasses import dataclass
import numpy as np  # np (NumPy - Numerical Python array library)


@dataclass
class WallFollowerConfig:
    """Tunable parameters for the PD/PID (Proportional-Derivative) Right-Wall Follower."""
    desired_right_dist: float = 0.46  # Target distance from right wall in m (meters)
    lookahead_L: float = 0.85         # Forward projection distance L in m (meters) to anticipate turns
    kp: float = 1.65                  # Kp (Proportional Gain) on lateral distance error
    kd: float = 0.18                  # Kd (Derivative Gain) damping steering oscillation
    max_speed: float = 4.6            # Cruising straight-line velocity in m/s (meters per second)
    min_speed: float = 2.0            # Minimum cornering velocity in m/s (meters per second)
    max_steer: float = 0.4189         # Physical Ackermann steering clamp (~24 deg / 0.4189 rad)
    steer_rate_limit: float = 0.16    # Maximum steering change per step in rad (radians)
    ttc_slow_dist: float = 2.4        # TTC (Time-To-Collision) distance in m (meters) to begin braking
    ttc_stop_dist: float = 0.65       # Close-range distance in m (meters) for minimum creep speed


class ReactiveWallFollower:
    """
    Classic F1Tenth Lab 3 Two-Beam LiDAR (Light Detection and Ranging) Right-Wall Follower.
    Uses beam b at -90 deg (perpendicular right) and beam a at -45 deg (front-right) to
    estimate wall heading error (alpha) and predicted future distance to the wall.
    """

    def __init__(self, config: WallFollowerConfig = None):
        """Initialize the wall-follower with a WallFollowerConfig and zeroed controller state."""
        self.cfg = config if config is not None else WallFollowerConfig()  # cfg (Configuration)
        self.prev_error = 0.0  # Previous lateral wall error in m (meters) for derivative term
        self.prev_steer = 0.0  # Previous steering angle in rad (radians) for slew-rate limiting

    def reset(self):
        """Reset error and steering memory before starting a new simulation episode."""
        self.prev_error = 0.0
        self.prev_steer = 0.0

    @staticmethod
    def _get_range(ranges: np.ndarray, angle_min: float, angle_inc: float, angle_rad: float) -> float:
        """
        Safely sample the LiDAR distance at a specific target angle using a 5-beam median filter.

        Args:
            ranges: 1D LiDAR range array in m (meters).
            angle_min: Angle of beam index 0 in rad (radians).
            angle_inc: Angular increment per beam in rad (radians).
            angle_rad: Desired beam angle in rad (radians).

        Returns:
            Median valid distance in m (meters), or 10.0 m if no finite reading exists.
        """
        idx = int(round((angle_rad - angle_min) / angle_inc))
        idx = int(np.clip(idx, 0, len(ranges) - 1))
        lo = max(0, idx - 2)
        hi = min(len(ranges), idx + 3)
        vals = ranges[lo:hi]
        vals = vals[np.isfinite(vals) & (vals > 0.05)]
        return float(np.median(vals)) if len(vals) > 0 else 10.0

    def compute_control(self, ranges: np.ndarray, angle_min: float, angle_inc: float):
        """
        Compute (steering_angle, speed) from two right-side LiDAR beams plus frontal TTC check.

        Args:
            ranges: 1D array of LiDAR range measurements in m (meters).
            angle_min: Minimum scan angle in rad (radians).
            angle_inc: Angular step between adjacent LiDAR rays in rad (radians).

        Returns:
            steer (float): Ackermann steering angle in rad (radians).
            speed (float): Target longitudinal velocity in m/s (meters per second).
            debug (dict): Current right-wall distance (d_right) and frontal clearance (min_front).
        """
        ranges = np.asarray(ranges, dtype=np.float64)
        if len(ranges) == 0:
            return 0.0, 0.0, {}

        # Step 1: Sample two beams on the right wall: b (-90 deg) and a (-45 deg), separated by theta = 45 deg
        theta = np.radians(45.0)
        b = min(self._get_range(ranges, angle_min, angle_inc, -np.radians(90.0)), 4.0)
        a = min(self._get_range(ranges, angle_min, angle_inc, -np.radians(45.0)), 5.0)

        # Step 2: Standard F1Tenth trigonometric wall-following geometry
        # alpha = car heading angle relative to the right wall
        alpha = float(np.arctan2(a * np.cos(theta) - b, a * np.sin(theta)))
        d_curr = b * np.cos(alpha)                                # Current perpendicular distance to right wall
        d_future = d_curr + self.cfg.lookahead_L * np.sin(alpha)  # Predicted distance after moving lookahead_L

        # Step 3: PD (Proportional-Derivative) steering law
        # Positive error (too close to right wall) -> steer LEFT (+steer)
        error = self.cfg.desired_right_dist - d_future
        d_err = error - self.prev_error
        self.prev_error = error
        raw_steer = self.cfg.kp * error + self.cfg.kd * d_err

        # Step 4: Check narrow forward cone ([-10 deg, +10 deg]) for cars directly ahead
        scan_angles = angle_min + np.arange(len(ranges), dtype=np.float64) * angle_inc
        clean = np.nan_to_num(ranges, nan=10.0, posinf=10.0, neginf=0.0)
        front_mask = np.abs(scan_angles) <= np.radians(10.0)
        min_front = float(np.min(clean[front_mask])) if np.any(front_mask) else 10.0

        # Step 5: Apply steering slew-rate limiter and physical Ackermann bounds
        steer = self.prev_steer + float(
            np.clip(raw_steer - self.prev_steer, -self.cfg.steer_rate_limit, self.cfg.steer_rate_limit)
        )
        steer = float(np.clip(steer, -self.cfg.max_steer, self.cfg.max_steer))
        self.prev_steer = steer

        # Step 6: Curvature-based speed schedule (slow down cleanly for sharp corners)
        abs_s = np.degrees(abs(steer))
        if abs_s < 5.0:
            speed = self.cfg.max_speed
        elif abs_s < 11.0:
            speed = self.cfg.min_speed + 0.65 * (self.cfg.max_speed - self.cfg.min_speed)
        elif abs_s < 17.0:
            speed = self.cfg.min_speed + 0.35 * (self.cfg.max_speed - self.cfg.min_speed)
        else:
            speed = self.cfg.min_speed

        # Step 7: Forward TTC (Time-To-Collision) proximity guard to prevent rear-ending another robot
        if min_front < self.cfg.ttc_stop_dist:
            speed = min(speed, 0.70)
        elif min_front < self.cfg.ttc_slow_dist:
            ratio = (min_front - self.cfg.ttc_stop_dist) / max(self.cfg.ttc_slow_dist - self.cfg.ttc_stop_dist, 1e-3)
            speed = min(speed, 0.70 + ratio * (self.cfg.max_speed - 0.70))

        return steer, float(speed), {"d_right": d_curr, "min_front": min_front}
