#!/usr/bin/env python3
"""
FILE: launch/challenge1_static.launch.py
PURPOSE:
    ROS 2 (Robot Operating System 2) launch file for Challenge 1 (Static Obstacle Challenge).
    Starts the entire simulation + reactive controller stack with a single command:
        ros2 launch f1tenth_final_project_sakhir challenge1_static.launch.py

NODES LAUNCHED BY THIS FILE:
    1. gym_bridge (node name: bridge)        : Physics simulator loading Sakhir_obs_map (5 static obstacles)
    2. map_server (nav2_map_server)          : Publishes the 2D (Two-Dimensional) occupancy grid map to /map
    3. lifecycle_manager_localization        : Automatically activates map_server on startup
    4. ego_robot_state_publisher             : Broadcasts Ego (Main Vehicle) 3D URDF (Unified Robot Description Format)
    5. static_ftg_node                       : Runs our reactive FTG (Follow-the-Gap) controller + Lap Counter & Timer
    6. rviz2 (ROS Visualization 2)           : Opens the 3D live visual interface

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
    for Challenge 1 (1 Ego vehicle avoiding 5 static obstacles on Sakhir).
    """
    pkg_dir = get_package_share_directory('f1tenth_final_project_sakhir')  # pkg_dir (Package Share Directory)
    gym_dir = get_package_share_directory('f1tenth_gym_ros')                 # gym_dir (Simulator Bridge Directory)

    # Load simulator config YAML (YAML Ain't Markup Language) to extract the map_path
    sim_config = os.path.join(pkg_dir, 'config', 'sim_challenge1_static.yaml')
    with open(sim_config, 'r') as f:
        cfg_dict = yaml.safe_load(f)
    map_yaml = cfg_dict['bridge']['ros__parameters']['map_path'] + '.yaml'

    return LaunchDescription([
        # 1. F1Tenth Gym ROS Bridge (runs RK4 [Runge-Kutta 4th Order] physics + 2D LiDAR raycasting)
        Node(
            package='f1tenth_gym_ros',
            executable='gym_bridge',
            name='bridge',
            output='screen',
            parameters=[sim_config],
        ),
        # 2. Nav2 (Navigation 2) Map Server serving Sakhir_obs_map.yaml (with 5 static obstacles)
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
        # 3. Lifecycle Manager to transition map_server automatically into ACTIVE state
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
        # 4. Robot State Publisher converting ego_racecar.xacro (XML Macros) into a 3D RViz2 car model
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
        # 5. Reactive FTG (Follow-the-Gap) + Disparity Extender Controller + Lap Counter & Timer
        Node(
            package='f1tenth_final_project_sakhir',
            executable='static_ftg_node',
            name='static_ftg_node',
            output='screen',
            parameters=[{
                'max_speed': 9.5,
                'min_speed': 2.65,
                'target_laps': 10,
            }],
        ),
        # 6. RViz2 (ROS Visualization 2) displaying map, LiDAR beams, car model, HUD, and trajectory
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
                '--mode', 'challenge1',
            ],
            output='screen',
        ),
    ])
