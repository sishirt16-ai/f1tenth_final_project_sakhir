#!/usr/bin/env python3
"""
FILE: launch/challenge2_dynamic.launch.py
PURPOSE:
    ROS 2 (Robot Operating System 2) launch file for Challenge 2 (Dynamic Obstacle Challenge —
    4-Robot Overtaking with 5.0 m spacing and Ego starting at the rear).
    Starts the entire 4-car simulation + multi-agent reactive controller stack with one command:
        ros2 launch f1tenth_final_project_sakhir challenge2_dynamic.launch.py

NODES LAUNCHED BY THIS FILE:
    1. gym_bridge (node name: bridge)        : Physics simulator running 4 simultaneous F1Tenth cars
    2. map_server + lifecycle_manager        : Serves the official Sakhir_map occupancy grid
    3. 4x robot_state_publisher              : Color-coded 3D car models (Blue Ego, Orange/Yellow/Magenta Opps)
    4. multi_agent_ftg_node                  : Controls all 4 cars (Ego: FTG [Follow-the-Gap], Opps: PID Wall-Follower)
    5. rviz2 (ROS Visualization 2)           : Displays all 4 live robots, HUD, and Ego trajectory

Author: Sishir Tamang (Group 2 - Sakhir)
"""

import os
import yaml  # yaml (YAML Ain't Markup Language configuration parser)
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch.substitutions import Command
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    """
    Build and return the ROS 2 (Robot Operating System 2) LaunchDescription
    for Challenge 2 (4 robots in 5.0 m formation on Sakhir).
    """
    pkg_dir = get_package_share_directory('f1tenth_final_project_sakhir')
    gym_dir = get_package_share_directory('f1tenth_gym_ros')

    # Read 4-car formation simulator configuration YAML (YAML Ain't Markup Language)
    sim_config = os.path.join(pkg_dir, 'config', 'sim_challenge2_dynamic_4cars.yaml')
    with open(sim_config, 'r') as f:
        cfg_dict = yaml.safe_load(f)
    map_yaml = cfg_dict['bridge']['ros__parameters']['map_path'] + '.yaml'

    actions = [
        # 1. Extended 4-agent gym_bridge physics & LiDAR (Light Detection and Ranging) simulator
        Node(
            package='f1tenth_gym_ros',
            executable='gym_bridge',
            name='bridge',
            output='screen',
            parameters=[sim_config],
        ),
        # 2. Nav2 (Navigation 2) Map Server serving clean Sakhir_map.yaml
        Node(
            package='nav2_map_server',
            executable='map_server',
            parameters=[
                {'yaml_filename': map_yaml},
                {'topic': 'map'},
                {'frame_id': 'map'},
                {'use_sim_time': True},
            ],
        ),
        # 3. Lifecycle Manager to automatically start map_server
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_localization',
            output='screen',
            parameters=[
                {'use_sim_time': True},
                {'autostart': True},
                {'node_names': ['map_server']},
            ],
        ),
        # 4. Ego (Main Controlled Vehicle) 3D URDF (Unified Robot Description Format) publisher
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='ego_robot_state_publisher',
            parameters=[{
                'robot_description': Command([
                    'xacro ',
                    os.path.join(gym_dir, 'launch', 'ego_racecar.xacro'),
                ])
            }],
            remappings=[('/robot_description', 'ego_robot_description')],
        ),
    ]

    # 5. Three color-coded opponent robot state publishers (Opp1=Orange, Opp2=Yellow, Opp3=Magenta)
    for idx, xacro_name in [(1, 'opp1_racecar.xacro'), (2, 'opp2_racecar.xacro'), (3, 'opp3_racecar.xacro')]:
        actions.append(
            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                name=f'opp{idx}_robot_state_publisher',
                parameters=[{
                    'robot_description': Command([
                        'xacro ',
                        os.path.join(gym_dir, 'launch', xacro_name),
                    ])
                }],
                remappings=[('/robot_description', f'opp{idx}_robot_description')],
            )
        )

    # 6. Multi-Agent Reactive Controller Node + RViz2 (ROS Visualization 2)
    actions.extend([
        Node(
            package='f1tenth_final_project_sakhir',
            executable='multi_agent_ftg_node',
            name='multi_agent_ftg_node',
            output='screen',
            parameters=[{'target_laps': 10}],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz',
            arguments=['-d', '/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir/config/sakhir_final.rviz'],
        ),
        ExecuteProcess(
            cmd=[
                'python3',
                '/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir/f1tenth_final_project_sakhir/rviz_telemetry_hud.py',
                '--mode', 'challenge2',
            ],
            output='screen',
        ),
    ])

    return LaunchDescription(actions)
