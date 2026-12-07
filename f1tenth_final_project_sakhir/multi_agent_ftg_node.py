#!/usr/bin/env python3
"""
FILE: multi_agent_ftg_node.py
PURPOSE:
    ROS 2 (Robot Operating System 2) Humble node for Challenge 2 (Dynamic Obstacle Challenge —
    4-Robot Overtaking) on the Sakhir (Interlagos) circuit (Group 2).

HOW ALL 4 ROBOTS ARE CONTROLLED (PURELY REACTIVE PART 1 ALGORITHMS):
    - ego_racecar  (Ego / Main Vehicle, rear of 5m grid):
        Subscribes `/scan` -> Runs `ReactiveFTGController` (Follow-the-Gap + Disparity Extender) -> Publishes `/drive`
    - opp1_racecar (Opponent 1, +5m ahead):
        Subscribes `/opp1_scan` -> Runs `ReactiveWallFollower` (PID [Proportional-Integral-Derivative] Wall-Follower) -> Publishes `/opp1_drive`
    - opp2_racecar (Opponent 2, +10m ahead):
        Subscribes `/opp2_scan` -> Runs `ReactiveWallFollower` (PID Wall-Follower) -> Publishes `/opp2_drive`
    - opp3_racecar (Opponent 3, +15m ahead):
        Subscribes `/opp3_scan` -> Runs `ReactiveWallFollower` (PID Wall-Follower) -> Publishes `/opp3_drive`

TELEMETRY & VISUALIZATION:
    - Independent `LapTracker` for all 4 cars (verifies every robot reaches 10+ laps)
    - Real-time `OvertakeTracker` logging every pass of Opp1, Opp2, and Opp3 by Ego
    - Publishes RViz2 (ROS Visualization 2) HUD (Heads-Up Display) + Ego trajectory path

Author: Sishir Tamang (Group 2 - Sakhir)
"""

import os
import numpy as np  # np (NumPy - Numerical Python array library)
import rclpy        # rclpy (ROS 2 Client Library for Python)
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA

from f1tenth_final_project_sakhir.reactive_ftg_controller import ReactiveFTGController, FTGConfig
from f1tenth_final_project_sakhir.reactive_wall_follower import ReactiveWallFollower, WallFollowerConfig
from f1tenth_final_project_sakhir.lap_tracker import LapTracker, OvertakeTracker


class MultiAgentFTGNode(Node):
    """
    ROS 2 (Robot Operating System 2) node coordinating 4 independent purely-reactive
    vehicle controllers, lap timers, and overtake detection for Challenge 2.
    """

    def __init__(self):
        """Initialize parameters, 4 independent controllers, 4 lap trackers, and ROS 2 topics."""
        super().__init__('multi_agent_ftg_node')

        # Declare ROS 2 parameters for speeds, target laps, and file paths
        self.declare_parameter('target_laps', 10)
        self.declare_parameter('ego_max_speed', 7.4)   # Ego (Main Vehicle) top speed in m/s (meters per second)
        self.declare_parameter('ego_min_speed', 2.20)  # Ego minimum corner speed in m/s
        self.declare_parameter('opp1_max_speed', 4.6)  # Opp1 (Opponent 1) cruising speed in m/s
        self.declare_parameter('opp2_max_speed', 4.7)  # Opp2 (Opponent 2) cruising speed in m/s
        self.declare_parameter('opp3_max_speed', 4.8)  # Opp3 (Opponent 3) cruising speed in m/s
        self.declare_parameter('opp_right_dist', 0.46) # Right-wall target clearance for opponents in m (meters)
        self.declare_parameter(
            'centerline_csv',
            '/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir/maps/Sakhir_centerline.csv',
        )
        self.declare_parameter('csv_log_path', 'data/ros2_challenge2_laps.csv')

        self.target_laps = int(self.get_parameter('target_laps').value)
        centerline_csv = str(self.get_parameter('centerline_csv').value)
        csv_path = str(self.get_parameter('csv_log_path').value)

        # Ego controller configuration: Part 1 FTG (Follow-the-Gap) + Disparity Extender + TTC (Time-To-Collision) guard
        ego_cfg = FTGConfig(
            max_speed=float(self.get_parameter('ego_max_speed').value),
            min_speed=float(self.get_parameter('ego_min_speed').value),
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

        # 3 Opponent controllers: Part 1 Lab 3 Two-Beam LiDAR PID (Proportional-Integral-Derivative) Wall-Followers
        d_r = float(self.get_parameter('opp_right_dist').value)
        opp_speeds = [
            float(self.get_parameter('opp1_max_speed').value),
            float(self.get_parameter('opp2_max_speed').value),
            float(self.get_parameter('opp3_max_speed').value),
        ]
        opp_ctrls = [
            ReactiveWallFollower(
                WallFollowerConfig(
                    desired_right_dist=d_r,
                    lookahead_L=0.90,
                    kp=1.5,
                    kd=0.20,
                    max_speed=v,
                    min_speed=1.9,
                )
            )
            for v in opp_speeds
        ]

        # Topic and namespace mapping for all 4 vehicles
        self.namespaces = ['ego_racecar', 'opp1_racecar', 'opp2_racecar', 'opp3_racecar']
        self.scan_topics = ['/scan', '/opp1_scan', '/opp2_scan', '/opp3_scan']
        self.drive_topics = ['/drive', '/opp1_drive', '/opp2_drive', '/opp3_drive']
        self.odom_topics = [
            '/ego_racecar/odom',
            '/opp1_racecar/odom',
            '/opp2_racecar/odom',
            '/opp3_racecar/odom',
        ]

        self.controllers = [ReactiveFTGController(ego_cfg)] + opp_ctrls
        self.trackers = [
            LapTracker(
                robot_name=self.namespaces[i],
                target_laps=self.target_laps,
                arm_distance_m=15.0,
                gate_radius_m=2.6,
                min_lap_time_s=15.0,
                csv_path=csv_path if i == 0 else None,
            )
            for i in range(4)
        ]
        self.overtake_tracker = (
            OvertakeTracker(centerline_csv, num_opponents=3) if os.path.exists(centerline_csv) else None
        )

        self.latest_poses = [None, None, None, None]
        self.current_speeds = [0.0, 0.0, 0.0, 0.0]
        self.last_ego_traj = None
        self.last_path_pub_time = 0.0  # Throttle RViz2 Path/Trail publishing to 2 Hz (keeps rosbags compact)

        self.drive_pubs = []
        self.scan_subs = []
        self.odom_subs = []

        # Create independent scan subscriber, odom (Odometry) subscriber, and drive publisher per car
        for idx in range(4):
            pub = self.create_publisher(AckermannDriveStamped, self.drive_topics[idx], 10)
            self.drive_pubs.append(pub)
            self.scan_subs.append(
                self.create_subscription(
                    LaserScan,
                    self.scan_topics[idx],
                    lambda msg, i=idx: self._scan_cb(i, msg),
                    10,
                )
            )
            self.odom_subs.append(
                self.create_subscription(
                    Odometry,
                    self.odom_topics[idx],
                    lambda msg, i=idx: self._odom_cb(i, msg),
                    10,
                )
            )

        # RViz2 (ROS Visualization 2) telemetry publishers
        self.hud_pub = self.create_publisher(Marker, '/ftg_hud_marker', 10)
        self.traj_pub = self.create_publisher(Marker, '/ftg_trajectory_marker', 10)
        self.path_pub = self.create_publisher(Path, '/ftg_path', 10)

        self.path_msg = Path()
        self.path_msg.header.frame_id = 'map'
        self.traj_marker = Marker()
        self.traj_marker.header.frame_id = 'map'
        self.traj_marker.ns = 'ego_overtake_trajectory'
        self.traj_marker.id = 0
        self.traj_marker.type = Marker.LINE_STRIP
        self.traj_marker.action = Marker.ADD
        self.traj_marker.scale.x = 0.08
        self.traj_marker.color = ColorRGBA(r=0.0, g=0.85, b=1.0, a=0.9)

        self.get_logger().info(
            'MultiAgentFTGNode active | 4 Robots on Sakhir (5.0m Formation, Ego at Rear)'
        )

    def _scan_cb(self, idx: int, msg: LaserScan):
        """
        LiDAR (Light Detection and Ranging) callback for robot `idx` (0=Ego, 1..3=Opponents).
        Computes reactive steering & velocity and publishes to that robot's `/drive` topic.
        """
        steer, speed, _ = self.controllers[idx].compute_control(
            np.asarray(msg.ranges, dtype=np.float64),
            float(msg.angle_min),
            float(msg.angle_increment),
        )
        self.current_speeds[idx] = speed

        cmd = AckermannDriveStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = f'{self.namespaces[idx]}/base_link'
        cmd.drive.steering_angle = float(steer)
        cmd.drive.speed = float(speed)
        self.drive_pubs[idx].publish(cmd)

    def _odom_cb(self, idx: int, msg: Odometry):
        """
        Odometry callback for robot `idx`. Updates that robot's lap counter/timer,
        detects overtakes when all 4 poses are available, and refreshes RViz2 visuals.
        """
        now_s = self.get_clock().now().nanoseconds / 1e9
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        self.latest_poses[idx] = (x, y)

        lap_info = self.trackers[idx].update(x, y, now_s)
        if lap_info:
            self.get_logger().info(
                f"[{self.namespaces[idx]}] LAP {lap_info['lap']}/{self.target_laps} | "
                f"Time: {lap_info['lap_time_s']:.3f}s | Best: {lap_info['best_lap_s']:.3f}s"
            )

        # When Ego's odometry updates, also run overtake detection and publish RViz2 HUD/path
        if idx == 0:
            if self.overtake_tracker is not None and all(p is not None for p in self.latest_poses):
                new_evs = self.overtake_tracker.update(self.latest_poses, now_s, self.trackers[0].lap_count)
                for ev in new_evs:
                    self.get_logger().info(
                        f"OVERTAKE #{ev['event_id']}: Ego passed {ev['opponent']} on Lap {ev['ego_lap']}"
                    )

            cur = np.array([x, y])
            if (self.last_ego_traj is None or np.linalg.norm(cur - self.last_ego_traj) >= 0.50) and (now_s - self.last_path_pub_time >= 0.5):
                self.last_ego_traj = cur
                self.last_path_pub_time = now_s
                self.traj_marker.points.append(Point(x=x, y=y, z=0.05))
                if len(self.traj_marker.points) > 600:
                    self.traj_marker.points = self.traj_marker.points[-600:]
                self.traj_marker.header.stamp = msg.header.stamp
                self.traj_pub.publish(self.traj_marker)

                ps = PoseStamped()
                ps.header = msg.header
                ps.pose = msg.pose.pose
                self.path_msg.poses.append(ps)
                if len(self.path_msg.poses) > 600:
                    self.path_msg.poses = self.path_msg.poses[-600:]
                self.path_msg.header.stamp = msg.header.stamp
                self.path_pub.publish(self.path_msg)

            self._publish_hud(now_s)

    def _publish_hud(self, now_s: float):
        """Publish a floating 3D HUD above ego_racecar + track-center scoreboard in RViz2."""
        ego_tr = self.trackers[0]
        elapsed = ego_tr.current_lap_elapsed(now_s)
        best = f"{ego_tr.best_lap_time:.3f}s" if ego_tr.best_lap_time else "--.---s"
        ov_cnt = len(self.overtake_tracker.overtake_events) if self.overtake_tracker else 0
        lap_log = " | ".join(f"L{i+1}:{t:.2f}s" for i, t in enumerate(ego_tr.lap_times[-4:]))

        m = Marker()
        m.header.frame_id = 'ego_racecar/base_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'ftg_hud'
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.z = 1.65
        m.pose.orientation.w = 1.0
        m.scale.z = 0.52
        m.color = ColorRGBA(r=0.0, g=0.95, b=1.0, a=1.0)
        m.text = (
            f"SAKHIR - CHALLENGE 2 (4 ROBOTS)\n"
            f"EGO LAP: {ego_tr.lap_count}/{self.target_laps} | OPP: "
            f"{self.trackers[1].lap_count}/{self.trackers[2].lap_count}/{self.trackers[3].lap_count} | PASSES: {ov_cnt}\n"
            f"TIME: {elapsed:.2f}s | BEST: {best} | {self.current_speeds[0] * 3.6:.1f} km/h"
            + (f"\n{lap_log}" if lap_log else "")
        )
        self.hud_pub.publish(m)

        # Fixed track-center scoreboard visible in wide RViz2 camera view
        all_laps = "\n".join(f"Lap {i+1:2d}: {t:6.3f}s" for i, t in enumerate(ego_tr.lap_times[:10]))
        sb = Marker()
        sb.header.frame_id = 'map'
        sb.header.stamp = m.header.stamp
        sb.ns = 'ftg_scoreboard'
        sb.id = 2
        sb.type = Marker.TEXT_VIEW_FACING
        sb.action = Marker.ADD
        sb.pose.position.x = 22.0
        sb.pose.position.y = 3.0
        sb.pose.position.z = 2.5
        sb.pose.orientation.w = 1.0
        sb.scale.z = 1.35
        sb.color = ColorRGBA(r=0.2, g=0.95, b=1.0, a=1.0)
        sb.text = (
            f"SAKHIR - CH.2 (4 ROBOTS)\n"
            f"EGO: {ego_tr.lap_count}/10 | OPP: {self.trackers[1].lap_count}/{self.trackers[2].lap_count}/{self.trackers[3].lap_count}\n"
            f"OVERTAKES: {ov_cnt} | TIMER: {elapsed:.2f}s | BEST: {best}"
            + (f"\n{all_laps}" if all_laps else "")
        )
        self.hud_pub.publish(sb)


def main(args=None):
    """Entry point for `ros2 run f1tenth_final_project_sakhir multi_agent_ftg_node`."""
    rclpy.init(args=args)
    node = MultiAgentFTGNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
