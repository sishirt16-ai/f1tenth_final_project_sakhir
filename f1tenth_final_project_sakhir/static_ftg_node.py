#!/usr/bin/env python3
"""
FILE: static_ftg_node.py
PURPOSE:
    ROS 2 (Robot Operating System 2) Humble node for Challenge 1 (Static Obstacle Challenge)
    on the Sakhir (Interlagos) circuit with 5 static obstacles (`Sakhir_obs_map`).

WHAT THIS NODE DOES:
    - Subscribes to `/scan` (2D LiDAR [Light Detection and Ranging] sensor data)
    - Subscribes to `/ego_racecar/odom` (Odometry pose of Ego [Main Controlled Vehicle])
    - Runs `ReactiveFTGController` (Follow-the-Gap + Disparity Extender) on every scan
    - Publishes `/drive` (Ackermann steering & velocity commands to the simulator)
    - Tracks laps & lap times via `LapTracker` and logs to CSV (Comma-Separated Values)
    - Publishes 3D (Three-Dimensional) markers to RViz2 (ROS Visualization 2):
        * `/ftg_hud_marker`        : Floating HUD (Heads-Up Display) showing lap, time, speed
        * `/ftg_target_marker`     : Green sphere marking the selected free-space gap target
        * `/ftg_trajectory_marker` : Continuous cyan line tracing the vehicle's driven path
        * `/ftg_path`              : Standard ROS 2 nav_msgs/Path for RViz2 Path display

Author: Sishir Tamang (Group 2 - Sakhir)
"""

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
from f1tenth_final_project_sakhir.lap_tracker import LapTracker


class StaticObstacleFTGNode(Node):
    """
    ROS 2 (Robot Operating System 2) node that wraps the reactive FTG (Follow-the-Gap)
    controller and automatic lap telemetry for Challenge 1 (5 Static Obstacles).
    """

    def __init__(self):
        """Declare ROS 2 parameters, initialize controller/lap tracker, and create topics."""
        super().__init__('static_ftg_node')

        # Declare tunable ROS 2 (Robot Operating System 2) parameters (can be overridden in launch files)
        self.declare_parameter('max_speed', 9.5)                # Max straight speed in m/s (meters per second)
        self.declare_parameter('min_speed', 2.65)               # Min corner speed in m/s (meters per second)
        self.declare_parameter('a_brake', 6.3)                  # Braking deceleration in m/s^2
        self.declare_parameter('d_margin', 1.85)                # Lookahead braking buffer in m (meters)
        self.declare_parameter('fov_degrees', 135.0)            # LiDAR FOV (Field of View) in deg (degrees)
        self.declare_parameter('bubble_radius', 0.38)           # Safety bubble radius in m (meters)
        self.declare_parameter('bubble_trigger_dist', 2.6)      # Bubble activation range in m (meters)
        self.declare_parameter('car_width_half', 0.30)          # Half-width inflation for Disparity Extender (m)
        self.declare_parameter('disparity_threshold', 0.35)     # Depth jump threshold for edge detection (m)
        self.declare_parameter('gap_distance_threshold', 1.15)  # Baseline free-space distance threshold (m)
        self.declare_parameter('adaptive_gap_ratio', 0.52)      # Dynamic threshold ratio of P95 (95th Percentile)
        self.declare_parameter('adaptive_gap_cap', 3.4)         # Upper limit of adaptive gap threshold (m)
        self.declare_parameter('alpha_blend', 0.70)             # Center vs deepest ray blending factor
        self.declare_parameter('steer_rate_limit', 0.16)        # Steering rate clamp in rad (radians)
        self.declare_parameter('target_laps', 10)               # Required consecutive collision-free laps
        self.declare_parameter('csv_log_path', 'data/ros2_challenge1_laps.csv')  # CSV (Comma-Separated Values)

        # Build FTGConfig (Follow-the-Gap Configuration) from ROS 2 parameters
        cfg = FTGConfig(
            max_speed=float(self.get_parameter('max_speed').value),
            min_speed=float(self.get_parameter('min_speed').value),
            a_brake=float(self.get_parameter('a_brake').value),
            d_margin=float(self.get_parameter('d_margin').value),
            fov_degrees=float(self.get_parameter('fov_degrees').value),
            bubble_radius=float(self.get_parameter('bubble_radius').value),
            bubble_trigger_dist=float(self.get_parameter('bubble_trigger_dist').value),
            car_width_half=float(self.get_parameter('car_width_half').value),
            disparity_threshold=float(self.get_parameter('disparity_threshold').value),
            gap_distance_threshold=float(self.get_parameter('gap_distance_threshold').value),
            adaptive_gap_ratio=float(self.get_parameter('adaptive_gap_ratio').value),
            adaptive_gap_cap=float(self.get_parameter('adaptive_gap_cap').value),
            alpha_blend=float(self.get_parameter('alpha_blend').value),
            steer_rate_limit=float(self.get_parameter('steer_rate_limit').value),
            overtake_mode=False,
            use_ttc_guard=False,
        )

        self.target_laps = int(self.get_parameter('target_laps').value)
        csv_path = str(self.get_parameter('csv_log_path').value)

        # Instantiate reactive controller and odometry-based lap counter/timer
        self.controller = ReactiveFTGController(cfg)
        self.tracker = LapTracker(
            robot_name='ego_racecar',
            target_laps=self.target_laps,
            arm_distance_m=15.0,
            gate_radius_m=2.4,
            min_lap_time_s=15.0,
            csv_path=csv_path,
        )

        self.current_speed = 0.0
        self.last_traj_pos = None
        self.last_path_pub_time = 0.0  # Throttle RViz2 Path/Trail publishing to 2 Hz (keeps rosbags compact)

        # ROS 2 Subscribers: LiDAR (Light Detection and Ranging) scan & vehicle odom (Odometry)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_callback, 10)

        # ROS 2 Publishers: vehicle control command & RViz2 (ROS Visualization 2) visual telemetry
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.hud_pub = self.create_publisher(Marker, '/ftg_hud_marker', 10)
        self.target_pub = self.create_publisher(Marker, '/ftg_target_marker', 10)
        self.traj_pub = self.create_publisher(Marker, '/ftg_trajectory_marker', 10)
        self.path_pub = self.create_publisher(Path, '/ftg_path', 10)

        # Pre-allocate persistent Path and LINE_STRIP trajectory messages
        self.path_msg = Path()
        self.path_msg.header.frame_id = 'map'

        self.traj_marker = Marker()
        self.traj_marker.header.frame_id = 'map'
        self.traj_marker.ns = 'ftg_trajectory'  # ns (Namespace)
        self.traj_marker.id = 0
        self.traj_marker.type = Marker.LINE_STRIP
        self.traj_marker.action = Marker.ADD
        self.traj_marker.scale.x = 0.08
        self.traj_marker.color = ColorRGBA(r=0.0, g=0.85, b=1.0, a=0.9)

        self.get_logger().info(
            f'StaticObstacleFTGNode started | Sakhir (5 Static Obstacles) | '
            f'max_speed={cfg.max_speed} m/s | target_laps={self.target_laps}'
        )

    def scan_callback(self, msg: LaserScan):
        """
        Callback triggered on every incoming `/scan` LiDAR (Light Detection and Ranging) message.
        Computes steering & velocity via FTG (Follow-the-Gap) and publishes to `/drive`.
        """
        steer, speed, debug = self.controller.compute_control(
            np.asarray(msg.ranges, dtype=np.float64),
            float(msg.angle_min),
            float(msg.angle_increment),
        )
        self.current_speed = speed

        # Package Ackermann drive command (steering angle in rad + speed in m/s)
        cmd = AckermannDriveStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'ego_racecar/base_link'
        cmd.drive.steering_angle = float(steer)
        cmd.drive.speed = float(speed)
        self.drive_pub.publish(cmd)

        # Draw a green 3D sphere in RViz2 at the currently chosen navigable gap target
        self._publish_target_marker(debug['target_angle'], min(debug['target_dist'], 6.0))

    def odom_callback(self, msg: Odometry):
        """
        Callback triggered on every `/ego_racecar/odom` (Odometry) message.
        Updates lap counter, lap timer, trajectory trail, and floating RViz2 HUD (Heads-Up Display).
        """
        now_s = self.get_clock().now().nanoseconds / 1e9  # Convert ns (nanoseconds) to s (seconds)
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)

        # Update spatial-hysteresis lap counter and timer
        lap_info = self.tracker.update(x, y, now_s)
        if lap_info:
            self.get_logger().info(
                f"LAP {lap_info['lap']}/{self.target_laps} COMPLETED | "
                f"Time: {lap_info['lap_time_s']:.3f}s | Best: {lap_info['best_lap_s']:.3f}s | "
                f"Dist: {lap_info['lap_distance_m']:.1f}m | AvgV: {lap_info['avg_speed_mps']:.2f} m/s"
            )

        # Append a new point to the RViz2 trajectory line every 0.50 m and publish at 2 Hz
        cur = np.array([x, y])
        if (self.last_traj_pos is None or np.linalg.norm(cur - self.last_traj_pos) >= 0.50) and (now_s - self.last_path_pub_time >= 0.5):
            self.last_traj_pos = cur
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

        # Refresh the floating 3D HUD (Heads-Up Display) above the car
        self._publish_hud_marker(now_s)

    def _publish_hud_marker(self, now_s: float):
        """Publish a floating 3D HUD above ego_racecar + track-center scoreboard in RViz2."""
        elapsed = self.tracker.current_lap_elapsed(now_s)
        best = f"{self.tracker.best_lap_time:.3f}s" if self.tracker.best_lap_time else "--.---s"
        last = f"{self.tracker.lap_times[-1]:.3f}s" if self.tracker.lap_times else "--.---s"
        lap_log = " | ".join(f"L{i+1}:{t:.2f}s" for i, t in enumerate(self.tracker.lap_times[-5:]))

        m = Marker()
        m.header.frame_id = 'ego_racecar/base_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'ftg_hud'
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.z = 1.55
        m.pose.orientation.w = 1.0
        m.scale.z = 0.52
        m.color = ColorRGBA(r=0.0, g=1.0, b=0.45, a=1.0)
        m.text = (
            f"SAKHIR - CHALLENGE 1 (5 OBSTACLES)\n"
            f"LAP: {self.tracker.lap_count}/{self.target_laps} | TIME: {elapsed:.2f}s | BEST: {best}\n"
            f"SPEED: {self.current_speed * 3.6:.1f} km/h | LAST: {last}"
            + (f"\n{lap_log}" if lap_log else "")
        )
        self.hud_pub.publish(m)

        # Fixed track-center scoreboard visible in wide RViz2 camera view
        all_laps = "\n".join(f"Lap {i+1:2d}: {t:6.3f}s" for i, t in enumerate(self.tracker.lap_times))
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
            f"SAKHIR (GROUP 2) - CH.1\n"
            f"LAP: {self.tracker.lap_count}/{self.target_laps} | TIMER: {elapsed:.2f}s\n"
            f"BEST: {best} | SPEED: {self.current_speed * 3.6:.1f} km/h"
            + (f"\n{all_laps}" if all_laps else "")
        )
        self.hud_pub.publish(sb)

    def _publish_target_marker(self, angle: float, dist: float):
        """Publish a green 3D sphere in RViz2 showing where the FTG (Follow-the-Gap) controller aims."""
        m = Marker()
        m.header.frame_id = 'ego_racecar/base_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'ftg_target'
        m.id = 1
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = float(dist * np.cos(angle))
        m.pose.position.y = float(dist * np.sin(angle))
        m.pose.position.z = 0.12
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.28
        m.color = ColorRGBA(r=0.1, g=1.0, b=0.2, a=0.9)
        self.target_pub.publish(m)


def main(args=None):
    """Entry point for `ros2 run f1tenth_final_project_sakhir static_ftg_node`."""
    rclpy.init(args=args)
    node = StaticObstacleFTGNode()
    try:
        rclpy.spin(node)  # Keep node alive processing callbacks until Ctrl+C
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
