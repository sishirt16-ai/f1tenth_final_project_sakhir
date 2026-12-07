#!/usr/bin/env bash
# ==============================================================================
# FILE: scripts/replay_rosbag.sh
# PURPOSE:
#   Inspects a recorded ROS 2 (Robot Operating System 2) bag with `ros2 bag info`
#   (duration, message count, topics, storage format) and replays it with
#   `ros2 bag play` at normal speed (1.0) or slow motion (e.g., 0.5).
#
# USAGE:
#   ./scripts/replay_rosbag.sh f1tenth_run_01 1.0
#   ./scripts/replay_rosbag.sh f1tenth_run_02 0.5
# ==============================================================================
set -e

RUN_NAME="${1:-f1tenth_run_01}"
RATE="${2:-1.0}"
BAG_DIR="$(cd "$(dirname "$0")/.." && pwd)/rosbags"

# Source ROS 2 (Robot Operating System 2) Humble and local workspace message types
source /opt/ros/humble/setup.bash
if [ -f "$HOME/F1Tenth-Repository/install/setup.bash" ]; then
  source "$HOME/F1Tenth-Repository/install/setup.bash"
fi

cd "$BAG_DIR"
echo "=== ROS 2 BAG INFO ($RUN_NAME) ==="
ros2 bag info "$RUN_NAME"
echo ""
echo "=== REPLAYING $RUN_NAME AT RATE ${RATE}x ==="
ros2 bag play "$RUN_NAME" --rate "$RATE"
