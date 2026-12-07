# MIT License
# Copyright (c) 2020 Hongrui Zheng
#
# FILE: gym_bridge.py (also backed up in simulator_patch/gym_bridge.py)
# PURPOSE:
#   ROS 2 (Robot Operating System 2) bridge node connecting the Python `f110_gym`
#   physics simulator to ROS 2 topics and TF (Transform Frame) trees.
#   EXTENDED from the original 1-2 robot limit to support 1 to 4 simultaneous
#   F1Tenth vehicles (Ego [Main Vehicle] + Opp1 + Opp2 + Opp3 [Opponents 1-3])
#   for Challenge 2 (Dynamic Obstacle / Robot Overtaking) on Sao Paulo.

import rclpy  # rclpy (ROS 2 Client Library for Python)
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from geometry_msgs.msg import Twist
from geometry_msgs.msg import TransformStamped
from geometry_msgs.msg import Transform
from ackermann_msgs.msg import AckermannDriveStamped
from tf2_ros import TransformBroadcaster  # tf2 (Transform Library v2)

import gym          # gym (OpenAI Gym physics simulator interface)
import numpy as np  # np (NumPy - Numerical Python array library)
from transforms3d import euler  # Converts Euler angles (roll, pitch, yaw) <-> Quaternions


class GymBridge(Node):
    """
    ROS 2 (Robot Operating System 2) simulator bridge node supporting 1 to 4 cars.
    Steps `f110_gym` physics at 100 Hz (every 0.01 s) and publishes LiDAR (Light Detection
    and Ranging) scans, Odometry, and TF (Transform Frame) trees at 250 Hz (every 0.004 s).
    """

    def __init__(self):
        """Declare parameters, spawn `f110_gym` with `num_agent` cars, and wire up ROS 2 pub/sub."""
        super().__init__('gym_bridge')

        # Ego (Main Controlled Vehicle) topic & namespace parameters
        self.declare_parameter('ego_namespace', 'ego_racecar')
        self.declare_parameter('ego_odom_topic', 'odom')
        self.declare_parameter('ego_opp_odom_topic', 'opp_odom')
        self.declare_parameter('ego_scan_topic', 'scan')
        self.declare_parameter('ego_drive_topic', 'drive')

        # Opp1 (Opponent 1 — backward-compatible with original 2-car `opp_*` naming)
        self.declare_parameter('opp_namespace', 'opp_racecar')
        self.declare_parameter('opp_odom_topic', 'odom')
        self.declare_parameter('opp_ego_odom_topic', 'opp_odom')
        self.declare_parameter('opp_scan_topic', 'opp_scan')
        self.declare_parameter('opp_drive_topic', 'opp_drive')

        # Opp2 (Opponent 2)
        self.declare_parameter('opp2_namespace', 'opp2_racecar')
        self.declare_parameter('opp2_odom_topic', 'odom')
        self.declare_parameter('opp2_scan_topic', 'opp2_scan')
        self.declare_parameter('opp2_drive_topic', 'opp2_drive')

        # Opp3 (Opponent 3)
        self.declare_parameter('opp3_namespace', 'opp3_racecar')
        self.declare_parameter('opp3_odom_topic', 'odom')
        self.declare_parameter('opp3_scan_topic', 'opp3_scan')
        self.declare_parameter('opp3_drive_topic', 'opp3_drive')

        # LiDAR (Light Detection and Ranging) sensor & map parameters
        self.declare_parameter('scan_distance_to_base_link', 0.0)
        self.declare_parameter('scan_fov', 4.7)     # FOV (Field of View) in rad (radians)
        self.declare_parameter('scan_beams', 1080)  # Number of rays per 2D scan

        self.declare_parameter('map_path', '')
        self.declare_parameter('map_img_ext', '.png')
        self.declare_parameter('num_agent', 1)      # Supports 1, 2, 3, or 4 simultaneous cars

        # Initial starting poses (sx, sy in m [meters]; stheta heading in rad [radians])
        self.declare_parameter('sx', 0.0)
        self.declare_parameter('sy', 0.0)
        self.declare_parameter('stheta', 0.0)

        self.declare_parameter('sx1', 0.0)
        self.declare_parameter('sy1', 0.0)
        self.declare_parameter('stheta1', 0.0)

        self.declare_parameter('sx2', 0.0)
        self.declare_parameter('sy2', 0.0)
        self.declare_parameter('stheta2', 0.0)

        self.declare_parameter('sx3', 0.0)
        self.declare_parameter('sy3', 0.0)
        self.declare_parameter('stheta3', 0.0)

        self.declare_parameter('kb_teleop', False)  # kb_teleop (Keyboard Teleoperation)

        # Validate requested agent count (extended from 1..2 to 1..4)
        self.num_agents = int(self.get_parameter('num_agent').value)
        if self.num_agents < 1 or self.num_agents > 4:
            raise ValueError('num_agent should be between 1 and 4.')

        # Instantiate the underlying F1Tenth Gym RK4 (Runge-Kutta 4th Order) physics backend
        try:
            self.env = gym.make(
                'f110_gym:f110-v0',
                map=self.get_parameter('map_path').value,
                map_ext=self.get_parameter('map_img_ext').value,
                num_agents=self.num_agents,
                disable_env_checker=True,
            ).unwrapped
        except (TypeError, AttributeError):
            self.env = gym.make(
                'f110_gym:f110-v0',
                map=self.get_parameter('map_path').value,
                map_ext=self.get_parameter('map_img_ext').value,
                num_agents=self.num_agents,
            )
            if hasattr(self.env, 'unwrapped'):
                self.env = self.env.unwrapped

        scan_fov = float(self.get_parameter('scan_fov').value)
        scan_beams = int(self.get_parameter('scan_beams').value)
        self.angle_min = -scan_fov / 2.0
        self.angle_max = scan_fov / 2.0
        self.angle_inc = scan_fov / scan_beams
        self.scan_distance_to_base_link = float(self.get_parameter('scan_distance_to_base_link').value)

        # Collect per-robot namespace, topics, and initial pose for all active agents
        all_specs = [
            (
                self.get_parameter('ego_namespace').value,
                self.get_parameter('ego_scan_topic').value,
                self.get_parameter('ego_odom_topic').value,
                self.get_parameter('ego_drive_topic').value,
                [self.get_parameter('sx').value, self.get_parameter('sy').value, self.get_parameter('stheta').value],
            ),
            (
                self.get_parameter('opp_namespace').value,
                self.get_parameter('opp_scan_topic').value,
                self.get_parameter('opp_odom_topic').value,
                self.get_parameter('opp_drive_topic').value,
                [self.get_parameter('sx1').value, self.get_parameter('sy1').value, self.get_parameter('stheta1').value],
            ),
            (
                self.get_parameter('opp2_namespace').value,
                self.get_parameter('opp2_scan_topic').value,
                self.get_parameter('opp2_odom_topic').value,
                self.get_parameter('opp2_drive_topic').value,
                [self.get_parameter('sx2').value, self.get_parameter('sy2').value, self.get_parameter('stheta2').value],
            ),
            (
                self.get_parameter('opp3_namespace').value,
                self.get_parameter('opp3_scan_topic').value,
                self.get_parameter('opp3_odom_topic').value,
                self.get_parameter('opp3_drive_topic').value,
                [self.get_parameter('sx3').value, self.get_parameter('sy3').value, self.get_parameter('stheta3').value],
            ),
        ]

        self.namespaces, self.poses, self.speeds = [], [], []
        self.req_speeds, self.steers, self.drive_published = [], [], []
        self.scan_pubs, self.odom_pubs, self.drive_subs = [], [], []

        init_poses = []
        for idx in range(self.num_agents):
            ns, scan_t, odom_t, drive_t, pose = all_specs[idx]
            self.namespaces.append(ns)
            self.poses.append(list(pose))
            self.speeds.append([0.0, 0.0, 0.0])
            self.req_speeds.append(0.0)
            self.steers.append(0.0)
            self.drive_published.append(False)
            init_poses.append(pose)

            self.scan_pubs.append(self.create_publisher(LaserScan, scan_t, 10))
            self.odom_pubs.append(self.create_publisher(Odometry, f'{ns}/{odom_t}', 10))
            self.drive_subs.append(
                self.create_subscription(
                    AckermannDriveStamped,
                    drive_t,
                    lambda msg, i=idx: self._drive_cb(i, msg),
                    10,
                )
            )

        # Spawn all active vehicles onto their configured starting positions
        self.obs, _, self.done, _ = self.env.reset(np.array(init_poses, dtype=np.float64))
        self.scans = [list(self.obs['scans'][i]) for i in range(self.num_agents)]

        # Publish backward-compatible opp_odom topics when >= 2 vehicles are active
        self.has_opp = self.num_agents >= 2
        if self.has_opp:
            ego_opp_t = self.namespaces[0] + '/' + self.get_parameter('ego_opp_odom_topic').value
            opp_ego_t = self.namespaces[1] + '/' + self.get_parameter('opp_ego_odom_topic').value
            self.ego_opp_odom_pub = self.create_publisher(Odometry, ego_opp_t, 10)
            self.opp_ego_odom_pub = self.create_publisher(Odometry, opp_ego_t, 10)

        # Interactive RViz2 (ROS Visualization 2) pose-reset subscribers
        self.ego_reset_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/initialpose', self.ego_reset_callback, 10
        )
        if self.has_opp:
            self.opp_reset_sub = self.create_subscription(
                PoseStamped, '/goal_pose', self.opp_reset_callback, 10
            )
        if self.get_parameter('kb_teleop').value:
            self.teleop_sub = self.create_subscription(Twist, '/cmd_vel', self.teleop_callback, 10)

        # TF (Transform Frame) broadcaster & fixed-rate ROS 2 timers
        self.br = TransformBroadcaster(self)
        self.drive_timer = self.create_timer(0.01, self.drive_timer_callback)  # 100 Hz physics step
        self.timer = self.create_timer(0.004, self.timer_callback)             # 250 Hz sensor/TF broadcast

        self.get_logger().info(
            f'GymBridge initialized with {self.num_agents} agent(s): {self.namespaces}'
        )

    def _drive_cb(self, idx: int, drive_msg: AckermannDriveStamped):
        """Store incoming Ackermann steering & speed commands for agent `idx`."""
        self.req_speeds[idx] = float(drive_msg.drive.speed)
        self.steers[idx] = float(drive_msg.drive.steering_angle)
        self.drive_published[idx] = True

    def ego_reset_callback(self, pose_msg: PoseWithCovarianceStamped):
        """Reposition Ego (Main Vehicle) when the user clicks '2D Pose Estimate' in RViz2."""
        rx = pose_msg.pose.pose.position.x
        ry = pose_msg.pose.pose.position.y
        q = pose_msg.pose.pose.orientation
        _, _, rtheta = euler.quat2euler([q.w, q.x, q.y, q.z], axes='sxyz')
        cur_poses = [[rx, ry, rtheta]] + [
            [self.obs['poses_x'][i], self.obs['poses_y'][i], self.obs['poses_theta'][i]]
            for i in range(1, self.num_agents)
        ]
        self.obs, _, self.done, _ = self.env.reset(np.array(cur_poses, dtype=np.float64))

    def opp_reset_callback(self, pose_msg: PoseStamped):
        """Reposition Opponent 1 when the user clicks '2D Goal Pose' in RViz2."""
        if not self.has_opp:
            return
        rx = pose_msg.pose.position.x
        ry = pose_msg.pose.position.y
        q = pose_msg.pose.orientation
        _, _, rtheta = euler.quat2euler([q.w, q.x, q.y, q.z], axes='sxyz')
        cur_poses = [list(self.poses[0]), [rx, ry, rtheta]] + [
            list(self.poses[i]) for i in range(2, self.num_agents)
        ]
        self.obs, _, self.done, _ = self.env.reset(np.array(cur_poses, dtype=np.float64))

    def teleop_callback(self, twist_msg: Twist):
        """Convert manual `/cmd_vel` Twist keyboard messages into Ego drive commands."""
        self.drive_published[0] = True
        self.req_speeds[0] = twist_msg.linear.x
        self.steers[0] = 0.3 if twist_msg.angular.z > 0.0 else (-0.3 if twist_msg.angular.z < 0.0 else 0.0)

    def drive_timer_callback(self):
        """Advance the physics simulator by 0.01 s once every active agent has published a drive command."""
        if all(self.drive_published):
            actions = np.array(
                [[self.steers[i], self.req_speeds[i]] for i in range(self.num_agents)],
                dtype=np.float64,
            )
            self.obs, _, self.done, _ = self.env.step(actions)
        self._update_sim_state()

    def _update_sim_state(self):
        """Copy latest LiDAR scans, poses (x, y, theta), and velocities out of `f110_gym` observations."""
        for i in range(self.num_agents):
            self.scans[i] = list(self.obs['scans'][i])
            self.poses[i][0] = float(self.obs['poses_x'][i])
            self.poses[i][1] = float(self.obs['poses_y'][i])
            self.poses[i][2] = float(self.obs['poses_theta'][i])
            self.speeds[i][0] = float(self.obs['linear_vels_x'][i])
            self.speeds[i][1] = float(self.obs['linear_vels_y'][i])
            self.speeds[i][2] = float(self.obs['ang_vels_z'][i])

    def timer_callback(self):
        """Broadcast LaserScan, Odometry, and TF (Transform Frame) messages for all active cars."""
        ts = self.get_clock().now().to_msg()
        for i in range(self.num_agents):
            scan = LaserScan()
            scan.header.stamp = ts
            scan.header.frame_id = self.namespaces[i] + '/laser'
            scan.angle_min = self.angle_min
            scan.angle_max = self.angle_max
            scan.angle_increment = self.angle_inc
            scan.range_min = 0.0
            scan.range_max = 30.0
            scan.ranges = self.scans[i]
            self.scan_pubs[i].publish(scan)

        self._publish_odom(ts)
        self._publish_transforms(ts)
        self._publish_laser_transforms(ts)
        self._publish_wheel_transforms(ts)

    def _make_odom(self, i: int, ts):
        """Construct a ROS 2 `nav_msgs/Odometry` message for vehicle `i`."""
        odom = Odometry()
        odom.header.stamp = ts
        odom.header.frame_id = 'map'
        odom.child_frame_id = self.namespaces[i] + '/base_link'
        odom.pose.pose.position.x = self.poses[i][0]
        odom.pose.pose.position.y = self.poses[i][1]
        quat = euler.euler2quat(0.0, 0.0, self.poses[i][2], axes='sxyz')
        odom.pose.pose.orientation.x = quat[1]
        odom.pose.pose.orientation.y = quat[2]
        odom.pose.pose.orientation.z = quat[3]
        odom.pose.pose.orientation.w = quat[0]
        odom.twist.twist.linear.x = self.speeds[i][0]
        odom.twist.twist.linear.y = self.speeds[i][1]
        odom.twist.twist.angular.z = self.speeds[i][2]
        return odom

    def _publish_odom(self, ts):
        """Publish Odometry messages for all active vehicles."""
        odoms = [self._make_odom(i, ts) for i in range(self.num_agents)]
        for i in range(self.num_agents):
            self.odom_pubs[i].publish(odoms[i])
        if self.has_opp:
            self.opp_ego_odom_pub.publish(odoms[0])
            self.ego_opp_odom_pub.publish(odoms[1])

    def _publish_transforms(self, ts):
        """Publish `map -> <namespace>/base_link` TF (Transform Frame) for every active robot."""
        for i in range(self.num_agents):
            t = Transform()
            t.translation.x = self.poses[i][0]
            t.translation.y = self.poses[i][1]
            t.translation.z = 0.0
            quat = euler.euler2quat(0.0, 0.0, self.poses[i][2], axes='sxyz')
            t.rotation.x = quat[1]
            t.rotation.y = quat[2]
            t.rotation.z = quat[3]
            t.rotation.w = quat[0]

            tf_msg = TransformStamped()
            tf_msg.transform = t
            tf_msg.header.stamp = ts
            tf_msg.header.frame_id = 'map'
            tf_msg.child_frame_id = self.namespaces[i] + '/base_link'
            self.br.sendTransform(tf_msg)

    def _publish_wheel_transforms(self, ts):
        """Animate front left/right steering wheels in RViz2 according to each robot's steering angle."""
        for i in range(self.num_agents):
            w_ts = TransformStamped()
            w_quat = euler.euler2quat(0.0, 0.0, self.steers[i], axes='sxyz')
            w_ts.transform.rotation.x = w_quat[1]
            w_ts.transform.rotation.y = w_quat[2]
            w_ts.transform.rotation.z = w_quat[3]
            w_ts.transform.rotation.w = w_quat[0]
            w_ts.header.stamp = ts
            w_ts.header.frame_id = self.namespaces[i] + '/front_left_hinge'
            w_ts.child_frame_id = self.namespaces[i] + '/front_left_wheel'
            self.br.sendTransform(w_ts)
            w_ts.header.frame_id = self.namespaces[i] + '/front_right_hinge'
            w_ts.child_frame_id = self.namespaces[i] + '/front_right_wheel'
            self.br.sendTransform(w_ts)

    def _publish_laser_transforms(self, ts):
        """Publish `<namespace>/base_link -> <namespace>/laser` TF (Transform Frame) for LiDAR alignment."""
        for i in range(self.num_agents):
            s_ts = TransformStamped()
            s_ts.transform.translation.x = self.scan_distance_to_base_link
            s_ts.transform.rotation.w = 1.0
            s_ts.header.stamp = ts
            s_ts.header.frame_id = self.namespaces[i] + '/base_link'
            s_ts.child_frame_id = self.namespaces[i] + '/laser'
            self.br.sendTransform(s_ts)


def main(args=None):
    """Entry point for `ros2 run f1tenth_gym_ros gym_bridge`."""
    rclpy.init(args=args)
    gym_bridge = GymBridge()
    rclpy.spin(gym_bridge)


if __name__ == '__main__':
    main()
