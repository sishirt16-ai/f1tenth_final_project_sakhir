#!/usr/bin/env python3
"""
FILE: lap_tracker.py
PURPOSE:
    Provides two reusable telemetry classes required by Part B of the grading rubric:
      1. LapTracker: Automatic odometry-based Lap Counter, microsecond-precision Lap Timer,
         Euclidean distance integrator, and CSV (Comma-Separated Values) logger.
      2. OvertakeTracker: Centerline arc-length progress tracker that accurately counts
         every clean overtake of Opp1/Opp2/Opp3 (Opponent 1/2/3) by Ego (Main Vehicle).

Author: Sishir Tamang (Group 2 - Sakhir)
"""

import csv  # csv (Comma-Separated Values file writer)
import os   # os (Operating System file/path utilities)
import numpy as np  # np (NumPy - Numerical Python array library)


class LapTracker:
    """
    Odometry-based Lap Counter & Lap Timer using two-stage spatial + temporal hysteresis
    (prevents accidental double-counting at the start/finish line):
      1. Arms only after the robot travels > `arm_distance_m` away from its starting pose.
      2. Increments the lap count when returning within `gate_radius_m` of the start pose
         after at least `min_lap_time_s` seconds (debounce filter).
    """

    def __init__(
        self,
        robot_name: str = "ego_racecar",
        target_laps: int = 10,
        arm_distance_m: float = 15.0,
        gate_radius_m: float = 2.4,
        min_lap_time_s: float = 12.0,
        csv_path: str = None,
    ):
        """
        Initialize LapTracker state and optionally create the CSV (Comma-Separated Values) log header.

        Args:
            robot_name: Namespace/identifier of the tracked vehicle (e.g. 'ego_racecar').
            target_laps: Competition goal (10 consecutive laps).
            arm_distance_m: Distance in m (meters) the robot must leave start before finish gate arms.
            gate_radius_m: Radius in m (meters) around start pose that triggers lap completion.
            min_lap_time_s: Minimum valid lap time in s (seconds) to filter jitter/double triggers.
            csv_path: Optional file path to save lap-by-lap timing records.
        """
        self.robot_name = robot_name
        self.target_laps = target_laps
        self.arm_distance_m = arm_distance_m
        self.gate_radius_m = gate_radius_m
        self.min_lap_time_s = min_lap_time_s
        self.csv_path = csv_path

        self.start_pose = None        # Initial (x, y) position in map frame
        self.last_pose = None         # Previous (x, y) position for step-by-step distance integration
        self.lap_count = 0            # Number of completed laps
        self.lap_times = []           # List of completed lap durations in s (seconds)
        self.lap_distances = []       # List of driven distances per lap in m (meters)
        self.lap_start_time = None    # Simulation timestamp when the current lap began
        self.current_lap_distance = 0.0
        self.total_distance = 0.0
        self.has_left_start = False   # Spatial hysteresis flag (True once vehicle is > arm_distance_m away)

        if self.csv_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.csv_path)), exist_ok=True)
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Robot",
                    "Lap",
                    "Lap_Time_s",
                    "Best_Lap_s",
                    "Lap_Distance_m",
                    "Avg_Speed_mps",
                    "Sim_Time_s",
                ])

    def update(self, x: float, y: float, sim_time: float):
        """
        Update the lap counter and timer with the robot's latest (x, y) pose and timestamp.

        Args:
            x: Current world X coordinate in m (meters).
            y: Current world Y coordinate in m (meters).
            sim_time: Current ROS 2 (Robot Operating System 2) or simulator time in s (seconds).

        Returns:
            summary (dict or None): Lap timing summary dict on the exact step a lap finishes, else None.
        """
        pos = np.array([x, y], dtype=np.float64)
        if self.start_pose is None:
            # First observation locks in the start/finish reference gate
            self.start_pose = pos.copy()
            self.last_pose = pos.copy()
            self.lap_start_time = sim_time
            return None

        # Integrate Euclidean path length while ignoring unrealistic teleport/reset jumps (> 5 m)
        step_dist = float(np.linalg.norm(pos - self.last_pose))
        if step_dist < 5.0:
            self.current_lap_distance += step_dist
            self.total_distance += step_dist
        self.last_pose = pos

        # Spatial hysteresis: arm finish gate once vehicle clears the start area
        dist_to_start = float(np.linalg.norm(pos - self.start_pose))
        if dist_to_start > self.arm_distance_m:
            self.has_left_start = True

        # Check finish-line crossing when armed
        if self.has_left_start and dist_to_start < self.gate_radius_m:
            lap_duration = sim_time - self.lap_start_time
            if lap_duration >= self.min_lap_time_s:
                self.lap_count += 1
                self.lap_times.append(lap_duration)
                self.lap_distances.append(self.current_lap_distance)
                best_lap = min(self.lap_times)
                avg_speed = self.current_lap_distance / max(lap_duration, 1e-6)

                summary = {
                    "robot": self.robot_name,
                    "lap": self.lap_count,
                    "lap_time_s": lap_duration,
                    "best_lap_s": best_lap,
                    "lap_distance_m": self.current_lap_distance,
                    "avg_speed_mps": avg_speed,  # mps (meters per second)
                    "sim_time_s": sim_time,
                }

                # Append completed lap record to CSV (Comma-Separated Values) file
                if self.csv_path:
                    with open(self.csv_path, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            self.robot_name,
                            self.lap_count,
                            f"{lap_duration:.4f}",
                            f"{best_lap:.4f}",
                            f"{self.current_lap_distance:.2f}",
                            f"{avg_speed:.3f}",
                            f"{sim_time:.4f}",
                        ])

                # Reset per-lap accumulators for the next lap
                self.lap_start_time = sim_time
                self.current_lap_distance = 0.0
                self.has_left_start = False
                return summary

        return None

    def current_lap_elapsed(self, sim_time: float) -> float:
        """Return elapsed time in s (seconds) for the currently active lap."""
        if self.lap_start_time is None:
            return 0.0
        return max(0.0, sim_time - self.lap_start_time)

    @property
    def best_lap_time(self):
        """Return the fastest completed lap time in s (seconds), or None if 0 laps completed."""
        return min(self.lap_times) if self.lap_times else None


class OvertakeTracker:
    """
    Tracks continuous unwrapped arc-length progress `s` along the Sakhir track centerline
    for all 4 robots (Ego + Opp1 + Opp2 + Opp3) and records every clean overtake by Ego.
    """

    def __init__(self, centerline_csv: str, num_opponents: int = 3):
        """
        Load track centerline waypoints and initialize cumulative arc-length tracking.

        Args:
            centerline_csv: Path to SaoPaulo_centerline.csv (x_m, y_m, w_tr_right_m, w_tr_left_m).
            num_opponents: Number of opponent vehicles on track (3 for Challenge 2).
        """
        pts = np.loadtxt(centerline_csv, delimiter=",", comments="#")
        self.xy = pts[:, :2]
        diffs = np.diff(self.xy, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        self.s_vals = np.concatenate([[0.0], np.cumsum(seg_lens)])  # Cumulative arc length s in m
        self.track_len = float(self.s_vals[-1])
        self.num_opponents = num_opponents

        self.prev_s = None
        self.unwrapped_s = None
        self.ego_behind = [True] * num_opponents  # Ego starts at rear behind all 3 opponents
        self.overtake_events = []                 # Full log of overtake timestamps and positions
        self.overtakes_per_opp = [0] * num_opponents

    def _project_s(self, x: float, y: float) -> float:
        """Project a world (x, y) coordinate onto the nearest centerline point's arc-length s (m)."""
        d2 = (self.xy[:, 0] - x) ** 2 + (self.xy[:, 1] - y) ** 2
        idx = int(np.argmin(d2))
        return float(self.s_vals[idx])

    def update(self, poses_xy, sim_time: float, ego_lap: int):
        """
        Update unwrapped track progress for [ego, opp1, opp2, opp3] and detect new overtakes.

        Args:
            poses_xy: List of 4 (x, y) tuples for [ego, opp1, opp2, opp3].
            sim_time: Current simulation time in s (seconds).
            ego_lap: Ego's current completed lap count.

        Returns:
            new_events (list[dict]): Any overtake events triggered on this exact step.
        """
        cur_s = np.array([self._project_s(p[0], p[1]) for p in poses_xy], dtype=np.float64)
        if self.prev_s is None:
            self.prev_s = cur_s.copy()
            self.unwrapped_s = cur_s.copy()
            for k in range(self.num_opponents):
                self.ego_behind[k] = (self.unwrapped_s[0] < self.unwrapped_s[k + 1])
            return []

        # Unwrap cyclic progress across the start/finish wrap-around point (0 m <-> 344.27 m)
        delta = cur_s - self.prev_s
        delta = np.where(delta < -0.5 * self.track_len, delta + self.track_len, delta)
        delta = np.where(delta >  0.5 * self.track_len, delta - self.track_len, delta)
        self.unwrapped_s += delta
        self.prev_s = cur_s

        # Hysteresis overtake detection: behind (< -1.5 m) transitioning to ahead (> +1.2 m)
        new_events = []
        ego_s = self.unwrapped_s[0]
        for k in range(self.num_opponents):
            opp_s = self.unwrapped_s[k + 1]
            rel = ((ego_s - opp_s + 0.5 * self.track_len) % self.track_len) - 0.5 * self.track_len
            if rel < -1.5:
                self.ego_behind[k] = True
            elif self.ego_behind[k] and rel > 1.2:
                self.ego_behind[k] = False
                self.overtakes_per_opp[k] += 1
                ev = {
                    "event_id": len(self.overtake_events) + 1,
                    "opponent": f"opp{k+1}_racecar",
                    "sim_time_s": round(sim_time, 3),
                    "ego_lap": ego_lap + 1,
                    "ego_x": round(float(poses_xy[0][0]), 3),
                    "ego_y": round(float(poses_xy[0][1]), 3),
                    "opp_x": round(float(poses_xy[k + 1][0]), 3),
                    "opp_y": round(float(poses_xy[k + 1][1]), 3),
                }
                self.overtake_events.append(ev)
                new_events.append(ev)

        return new_events
