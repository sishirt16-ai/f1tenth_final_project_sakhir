#!/usr/bin/env bash
# ==============================================================================
# FILE: scripts/record_rosbag.sh
# PURPOSE:
#   Records ALL active ROS 2 (Robot Operating System 2) topics (LiDAR [Light
#   Detection and Ranging], odom [Odometry], /drive commands, TF [Transform
#   Frames], and RViz2 [ROS Visualization 2] markers) into a rosbag folder.
#
# USAGE:
#   ./scripts/record_rosbag.sh f1tenth_run_01
#   (Press Ctrl+C when finished to cleanly save the SQLite3 .db3 bag file.)
# ==============================================================================
set -e

RUN_NAME="${1:-f1tenth_run_01}"
BAG_DIR="$(cd "$(dirname "$0")/.." && pwd)/rosbags"
mkdir -p "$BAG_DIR"

# Source ROS 2 (Robot Operating System 2) Humble and our local F1Tenth workspace
source /opt/ros/humble/setup.bash
if [ -f "$HOME/F1Tenth-Repository/install/setup.bash" ]; then
  source "$HOME/F1Tenth-Repository/install/setup.bash"
fi
export PYTHONPATH="$HOME/F1Tenth-Repository/f1tenth_gym/gym:${PYTHONPATH}"

cd "$BAG_DIR"
rm -rf "$RUN_NAME"
echo "================================================================="
echo "Recording ALL ROS 2 topics (-a) to output folder (-o): $BAG_DIR/$RUN_NAME"
echo "Press Ctrl+C to stop recording and finalize metadata.yaml + .db3."
echo "================================================================="
# -a = record all available topics, -o = output folder name
ros2 bag record -a -o "$RUN_NAME"
