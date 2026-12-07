#!/usr/bin/env bash
# Record LIVE RViz2 Video directly to crisp H.264 MP4 (Challenge 1 or Challenge 2)
# Usage:
#   ./scripts/record_rviz_video.sh challenge1 [duration_sec]
#   ./scripts/record_rviz_video.sh challenge2 [duration_sec]
# Example (record 60 seconds of RViz2):
#   ./scripts/record_rviz_video.sh challenge1 60
#   ./scripts/record_rviz_video.sh challenge2 90
# Leave duration_sec blank to record until you press Ctrl+C!

set -e

MODE="${1:-challenge1}"
DURATION="${2:-}"
PROJ_DIR="/home/user/.gemini/antigravity/scratch/f1tenth_final_project_sakhir"
OUT_DIR="/home/user/F1Tenth-Repository/videos"
mkdir -p "$OUT_DIR" "$PROJ_DIR/media"

if [ "$MODE" = "challenge1" ]; then
  LAUNCH_FILE="challenge1_static.launch.py"
  OUT_NAME="RViz2_Challenge1_Static_Obstacles_Sakhir.mp4"
elif [ "$MODE" = "challenge2" ]; then
  LAUNCH_FILE="challenge2_dynamic.launch.py"
  OUT_NAME="RViz2_Challenge2_Dynamic_4Robots_Sakhir.mp4"
else
  echo "Usage: $0 [challenge1|challenge2] [optional_duration_seconds]"
  exit 1
fi

OUT_FILE="$OUT_DIR/$OUT_NAME"
export DISPLAY="${DISPLAY:-:0}"

# Clean previous instances
pkill -f rviz2 2>/dev/null || true
pkill -f rviz_telemetry_hud 2>/dev/null || true
pkill -f gym_bridge 2>/dev/null || true
pkill -f static_ftg_node 2>/dev/null || true
pkill -f multi_agent_ftg_node 2>/dev/null || true
sleep 1

source /opt/ros/humble/setup.bash
source ~/F1Tenth-Repository/install/setup.bash

echo "================================================================="
echo "Launching RViz2 Simulation: $LAUNCH_FILE"
echo "Output Video: $OUT_FILE"
echo "================================================================="

ros2 launch f1tenth_final_project_sakhir "$LAUNCH_FILE" &
LAUNCH_PID=$!

cleanup() {
  echo ""
  echo "Stopping RViz2 & finalizing video..."
  kill -INT "$FFMPEG_PID" 2>/dev/null || true
  wait "$FFMPEG_PID" 2>/dev/null || true
  kill -INT "$LAUNCH_PID" 2>/dev/null || true
  sleep 1
  pkill -f rviz2 2>/dev/null || true
  pkill -f rviz_telemetry_hud 2>/dev/null || true
  pkill -f gym_bridge 2>/dev/null || true
  pkill -f static_ftg_node 2>/dev/null || true
  pkill -f multi_agent_ftg_node 2>/dev/null || true
  if [ -f "$OUT_FILE" ]; then
    cp "$OUT_FILE" "$PROJ_DIR/media/$OUT_NAME"
    echo "Saved RViz2 video to:"
    echo "  $OUT_FILE"
    echo "  $PROJ_DIR/media/$OUT_NAME"
    ls -lh "$OUT_FILE"
  fi
}
trap cleanup EXIT

echo "Waiting 6 seconds for RViz2 window and map to load..."
sleep 6

# Detect screen resolution via xdpyinfo (fallback 1920x1080)
SCREEN_RES=$(xdpyinfo 2>/dev/null | awk '/dimensions:/ {print $2}' | head -n 1)
SCREEN_RES="${SCREEN_RES:-1920x1080}"
GRAB_X=0
GRAB_Y=0

# Try to lock specifically onto the RViz2 window if visible
RVIZ_WIN_ID=$(xwininfo -root -tree 2>/dev/null | grep -i "rviz" | head -n 1 | awk '{print $1}')
if [ -n "$RVIZ_WIN_ID" ]; then
  W_X=$(xwininfo -id "$RVIZ_WIN_ID" 2>/dev/null | awk '/Absolute upper-left X:/ {print $4}')
  W_Y=$(xwininfo -id "$RVIZ_WIN_ID" 2>/dev/null | awk '/Absolute upper-left Y:/ {print $4}')
  W_W=$(xwininfo -id "$RVIZ_WIN_ID" 2>/dev/null | awk '/Width:/ {print $2}')
  W_H=$(xwininfo -id "$RVIZ_WIN_ID" 2>/dev/null | awk '/Height:/ {print $2}')
  if [ -n "$W_W" ] && [ -n "$W_H" ] && [ "$W_W" -gt 400 ] && [ "$W_H" -gt 300 ]; then
    # libx264 requires even width/height
    W_W=$(( (W_W / 2) * 2 ))
    W_H=$(( (W_H / 2) * 2 ))
    SCREEN_RES="${W_W}x${W_H}"
    GRAB_X="$W_X"
    GRAB_Y="$W_Y"
    echo "Locked onto RViz2 window: ${SCREEN_RES} at +${GRAB_X},${GRAB_Y}"
  fi
fi

FF_DUR_ARGS=()
if [ -n "$DURATION" ]; then
  FF_DUR_ARGS=(-t "$DURATION")
  echo "Recording RViz2 for ${DURATION}s... (or press Ctrl+C early to stop)"
else
  echo "Recording RViz2 continuously... Press Ctrl+C when you want to stop and save!"
fi

ffmpeg -y -f x11grab -framerate 30 -video_size "$SCREEN_RES" -i "${DISPLAY}+${GRAB_X},${GRAB_Y}" \
  "${FF_DUR_ARGS[@]}" \
  -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart \
  "$OUT_FILE" &
FFMPEG_PID=$!

wait "$FFMPEG_PID"
