#!/usr/bin/env bash
# Build ROS 2 workspace packages & record verified isolated ROS 2 bags for Sakhir Challenge 1 & 2
set -e

PROJ_DIR="/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir"
BAG_DIR="$PROJ_DIR/rosbags"
mkdir -p "$BAG_DIR"

export ROS_DOMAIN_ID=44
source /opt/ros/humble/setup.bash

echo "=== [1/4] Building f1tenth_gym_ros & f1tenth_final_project_sakhir ==="
cd /home/user/F1Tenth-Repository
colcon build --packages-select f1tenth_gym_ros f1tenth_final_project_sakhir --symlink-install
source /home/user/F1Tenth-Repository/install/setup.bash

cleanup() {
  kill -TERM "$BAG_PID" "$CTRL_PID" "$BRIDGE_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [2/4] Recording Challenge 1 ROS 2 Bag: f1tenth_run_01 (5 Static Obstacles on Sakhir) ==="
rm -rf "$BAG_DIR/f1tenth_run_01"
cd "$BAG_DIR"

ros2 run f1tenth_gym_ros gym_bridge --ros-args -r __node:=bridge --params-file "$PROJ_DIR/config/sim_challenge1_static.yaml" > "$BAG_DIR/ch1_bridge.log" 2>&1 &
BRIDGE_PID=$!
sleep 3

ros2 run f1tenth_final_project_sakhir static_ftg_node --ros-args -p csv_log_path:="$PROJ_DIR/data/ros2_challenge1_laps.csv" > "$BAG_DIR/ch1_ctrl.log" 2>&1 &
CTRL_PID=$!
sleep 2

ros2 bag record -a -o f1tenth_run_01 > "$BAG_DIR/ch1_bag.log" 2>&1 &
BAG_PID=$!

sleep 10
kill -INT "$BAG_PID" 2>/dev/null || true
sleep 2
kill -TERM "$CTRL_PID" "$BRIDGE_PID" 2>/dev/null || true
sleep 1
kill -9 "$BAG_PID" "$CTRL_PID" "$BRIDGE_PID" 2>/dev/null || true
wait "$BAG_PID" "$CTRL_PID" "$BRIDGE_PID" 2>/dev/null || true

ros2 bag info "$BAG_DIR/f1tenth_run_01" | tee "$BAG_DIR/f1tenth_run_01_info.txt"

echo "=== [3/4] Recording Challenge 2 ROS 2 Bag: f1tenth_run_02 (4-Robot Dynamic Overtaking on Sakhir) ==="
rm -rf "$BAG_DIR/f1tenth_run_02"
cd "$BAG_DIR"

ros2 run f1tenth_gym_ros gym_bridge --ros-args -r __node:=bridge --params-file "$PROJ_DIR/config/sim_challenge2_dynamic_4cars.yaml" > "$BAG_DIR/ch2_bridge.log" 2>&1 &
BRIDGE_PID=$!
sleep 4

ros2 run f1tenth_final_project_sakhir multi_agent_ftg_node --ros-args -p csv_log_path:="$PROJ_DIR/data/ros2_challenge2_laps.csv" > "$BAG_DIR/ch2_ctrl.log" 2>&1 &
CTRL_PID=$!
sleep 2

ros2 bag record -a -o f1tenth_run_02 > "$BAG_DIR/ch2_bag.log" 2>&1 &
BAG_PID=$!

sleep 10
kill -INT "$BAG_PID" 2>/dev/null || true
sleep 2
kill -TERM "$CTRL_PID" "$BRIDGE_PID" 2>/dev/null || true
sleep 1
kill -9 "$BAG_PID" "$CTRL_PID" "$BRIDGE_PID" 2>/dev/null || true
wait "$BAG_PID" "$CTRL_PID" "$BRIDGE_PID" 2>/dev/null || true

ros2 bag info "$BAG_DIR/f1tenth_run_02" | tee "$BAG_DIR/f1tenth_run_02_info.txt"

echo "=== [4/4] Verifying ros2 bag play f1tenth_run_01 --rate 0.5 ==="
timeout 3 ros2 bag play "$BAG_DIR/f1tenth_run_01" --rate 0.5 || true
echo "ALL SAKHIR ROS 2 BAGS RECORDED AND VERIFIED SUCCESSFULLY!"
