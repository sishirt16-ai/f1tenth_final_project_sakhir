#!/usr/bin/env python3
"""
Always-On-Top Live ROS 2 Telemetry HUD Overlay for RViz2 Videos
Track: Sakhir (Group 2) | Author: Sishir Tamang

Displays large, high-contrast live telemetry pinned cleanly over RViz2:
  - Lap Counter (Ego + Opp1/2/3 in Challenge 2)
  - Live Lap Timer (0.01s resolution) & Best Lap Time
  - Live Speed in m/s and km/h (with visual speed bar)
  - Overtake Counter (Challenge 2)
  - Live Lap-by-Lap Time Record Table (Laps 1..10)
"""

import argparse
import os
import sys
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

# Allow running directly via `python3 .../rviz_telemetry_hud.py` or as a ROS 2 entry point
PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from f1tenth_final_project_sakhir.lap_tracker import LapTracker, OvertakeTracker


class TelemetrySubscriberNode(Node):
    def __init__(self, mode: str, target_laps: int = 10):
        super().__init__('rviz_telemetry_hud')
        self.mode = mode
        self.target_laps = target_laps
        self.lock = threading.Lock()

        self.speed_mps = 0.0
        self.cmd_speed_mps = 0.0
        self.steer_deg = 0.0
        self.now_s = 0.0
        self.peak_speed_mps = 0.0

        num_cars = 4 if mode == 'challenge2' else 1
        namespaces = ['ego_racecar', 'opp1_racecar', 'opp2_racecar', 'opp3_racecar'][:num_cars]
        self.trackers = [
            LapTracker(
                robot_name=ns,
                target_laps=target_laps,
                arm_distance_m=15.0,
                gate_radius_m=2.5,
                min_lap_time_s=15.0,
            )
            for ns in namespaces
        ]
        self.latest_poses = [None] * num_cars

        cl_csv = os.path.join(PKG_ROOT, 'maps', 'Sakhir_centerline.csv')
        self.ov_tracker = (
            OvertakeTracker(cl_csv, num_opponents=3)
            if (mode == 'challenge2' and os.path.exists(cl_csv))
            else None
        )

        self.create_subscription(AckermannDriveStamped, '/drive', self._drive_cb, 10)
        for idx, ns in enumerate(namespaces):
            self.create_subscription(
                Odometry,
                f'/{ns}/odom',
                lambda msg, i=idx: self._odom_cb(i, msg),
                10,
            )

    def _drive_cb(self, msg: AckermannDriveStamped):
        with self.lock:
            self.cmd_speed_mps = float(msg.drive.speed)
            self.steer_deg = float(np.degrees(msg.drive.steering_angle))

    def _odom_cb(self, idx: int, msg: Odometry):
        now_s = self.get_clock().now().nanoseconds / 1e9
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)
        spd = float(np.hypot(vx, vy))

        with self.lock:
            self.now_s = now_s
            self.latest_poses[idx] = (x, y)
            if idx == 0:
                self.speed_mps = spd if spd > 0.01 else abs(self.cmd_speed_mps)
                self.peak_speed_mps = max(self.peak_speed_mps, self.speed_mps)
            self.trackers[idx].update(x, y, now_s)
            if idx == 0 and self.ov_tracker is not None and all(p is not None for p in self.latest_poses):
                self.ov_tracker.update(self.latest_poses, now_s, self.trackers[0].lap_count)

    def snapshot(self):
        with self.lock:
            ego = self.trackers[0]
            return {
                'ego_laps': ego.lap_count,
                'opp_laps': [t.lap_count for t in self.trackers[1:]],
                'lap_times': list(ego.lap_times),
                'best_lap': ego.best_lap_time,
                'cur_lap_time': ego.current_lap_elapsed(self.now_s),
                'lap_dist': ego.current_lap_distance,
                'speed_mps': self.speed_mps,
                'peak_speed_mps': self.peak_speed_mps,
                'steer_deg': self.steer_deg,
                'overtakes': len(self.ov_tracker.overtake_events) if self.ov_tracker else 0,
                'overtakes_per_opp': list(self.ov_tracker.overtakes_per_opp) if self.ov_tracker else [],
            }


class TelemetryOverlayWindow(QWidget):
    def __init__(self, ros_node: TelemetrySubscriberNode, mode: str, x_pos: int, y_pos: int):
        super().__init__()
        self.ros_node = ros_node
        self.mode = mode

        self.setWindowTitle('Sakhir Live Telemetry HUD')
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setStyleSheet("""
            QWidget {
                background-color: #12161f;
                color: #eaf0f8;
                font-family: 'DejaVu Sans', Arial, sans-serif;
            }
            QFrame#card {
                background-color: #1b2230;
                border: 1px solid #355078;
                border-radius: 6px;
            }
            QProgressBar {
                border: 1px solid #355078;
                border-radius: 4px;
                background-color: #0e121a;
                text-align: center;
                height: 16px;
            }
            QProgressBar::chunk {
                background-color: #00e5a0;
                border-radius: 3px;
            }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header
        title = QLabel(
            'SAKHIR (GROUP 2) — CHALLENGE 1'
            if mode == 'challenge1'
            else 'SAKHIR (GROUP 2) — CHALLENGE 2'
        )
        title.setFont(QFont('DejaVu Sans', 11, QFont.Bold))
        title.setStyleSheet('color: #ffffff;')
        subtitle = QLabel(
            '5 Static Obstacles | Follow-the-Gap + Disparity Extender'
            if mode == 'challenge1'
            else '4 Robots (5.0 m Grid, Ego Rear) | Dynamic Overtaking'
        )
        subtitle.setFont(QFont('DejaVu Sans', 8))
        subtitle.setStyleSheet('color: #93b4e0;')
        root.addWidget(title)
        root.addWidget(subtitle)

        # Top KPI row: LAP + TIMER
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)

        lap_card = QFrame()
        lap_card.setObjectName('card')
        lap_lay = QVBoxLayout(lap_card)
        lap_lay.setContentsMargins(10, 6, 10, 6)
        lbl_l = QLabel('LAP COUNTER')
        lbl_l.setFont(QFont('DejaVu Sans', 8, QFont.Bold))
        lbl_l.setStyleSheet('color: #8ab4f8; background: transparent;')
        self.lap_val = QLabel('0 / 10')
        self.lap_val.setFont(QFont('DejaVu Sans', 20, QFont.Bold))
        self.lap_val.setStyleSheet('color: #00e5ff; background: transparent;')
        lap_lay.addWidget(lbl_l)
        lap_lay.addWidget(self.lap_val)
        kpi_row.addWidget(lap_card)

        time_card = QFrame()
        time_card.setObjectName('card')
        time_lay = QVBoxLayout(time_card)
        time_lay.setContentsMargins(10, 6, 10, 6)
        lbl_t = QLabel('LIVE LAP TIMER')
        lbl_t.setFont(QFont('DejaVu Sans', 8, QFont.Bold))
        lbl_t.setStyleSheet('color: #8ab4f8; background: transparent;')
        self.timer_val = QLabel('0.00 s')
        self.timer_val.setFont(QFont('DejaVu Sans', 20, QFont.Bold))
        self.timer_val.setStyleSheet('color: #ffffff; background: transparent;')
        time_lay.addWidget(lbl_t)
        time_lay.addWidget(self.timer_val)
        kpi_row.addWidget(time_card)
        root.addLayout(kpi_row)

        # Speed card (m/s + km/h + live bar)
        spd_card = QFrame()
        spd_card.setObjectName('card')
        spd_lay = QVBoxLayout(spd_card)
        spd_lay.setContentsMargins(10, 6, 10, 8)
        spd_top = QHBoxLayout()
        lbl_s = QLabel('LIVE SPEED')
        lbl_s.setFont(QFont('DejaVu Sans', 8, QFont.Bold))
        lbl_s.setStyleSheet('color: #ffd166; background: transparent;')
        self.best_val = QLabel('BEST LAP: --.--- s')
        self.best_val.setFont(QFont('DejaVu Sans', 9, QFont.Bold))
        self.best_val.setStyleSheet('color: #50ff99; background: transparent;')
        spd_top.addWidget(lbl_s)
        spd_top.addStretch()
        spd_top.addWidget(self.best_val)

        self.speed_val = QLabel('0.00 m/s  (0.0 km/h)')
        self.speed_val.setFont(QFont('DejaVu Sans', 16, QFont.Bold))
        self.speed_val.setStyleSheet('color: #ffd166; background: transparent;')

        self.speed_bar = QProgressBar()
        self.speed_bar.setRange(0, 100)
        self.speed_bar.setValue(0)
        self.speed_bar.setTextVisible(False)

        spd_lay.addLayout(spd_top)
        spd_lay.addWidget(self.speed_val)
        spd_lay.addWidget(self.speed_bar)
        root.addWidget(spd_card)

        # Challenge 2 extra row: All 4 Robot Laps + Overtakes
        self.ch2_label = None
        if mode == 'challenge2':
            ch2_card = QFrame()
            ch2_card.setObjectName('card')
            ch2_lay = QVBoxLayout(ch2_card)
            ch2_lay.setContentsMargins(10, 6, 10, 6)
            self.ch2_label = QLabel('OVERTAKES: 0  |  OPP LAPS: 0 / 0 / 0')
            self.ch2_label.setFont(QFont('DejaVu Sans', 10, QFont.Bold))
            self.ch2_label.setStyleSheet('color: #ffb84d; background: transparent;')
            ch2_lay.addWidget(self.ch2_label)
            root.addWidget(ch2_card)

        # Lap-by-Lap Table (2 cols x 5 rows = 10 laps)
        tbl_card = QFrame()
        tbl_card.setObjectName('card')
        tbl_outer = QVBoxLayout(tbl_card)
        tbl_outer.setContentsMargins(10, 6, 10, 8)
        tbl_hdr = QLabel('LAP-BY-LAP TIME RECORDS (10 LAPS)')
        tbl_hdr.setFont(QFont('DejaVu Sans', 8, QFont.Bold))
        tbl_hdr.setStyleSheet('color: #8ab4f8; background: transparent;')
        tbl_outer.addWidget(tbl_hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(3)
        self.lap_labels = []
        for i in range(10):
            lbl = QLabel(f'Lap {i+1:2d}:  --.--- s')
            lbl.setFont(QFont('DejaVu Sans Mono', 9))
            lbl.setStyleSheet('color: #7c899e; background: transparent;')
            grid.addWidget(lbl, i % 5, 0 if i < 5 else 1)
            self.lap_labels.append(lbl)
        tbl_outer.addLayout(grid)
        root.addWidget(tbl_card)

        self.setFixedWidth(395)
        self.adjustSize()
        self.move(x_pos, y_pos)

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._refresh)
        self.ui_timer.start(50)  # 20 Hz UI refresh

    def _refresh(self):
        s = self.ros_node.snapshot()
        self.lap_val.setText(f"{s['ego_laps']} / 10")
        self.timer_val.setText(f"{s['cur_lap_time']:.2f} s")

        spd = s['speed_mps']
        self.speed_val.setText(f"{spd:4.2f} m/s  ({spd * 3.6:4.1f} km/h)")
        self.speed_bar.setValue(int(min(100, (spd / 10.0) * 100)))

        if s['best_lap'] is not None:
            self.best_val.setText(f"BEST LAP: {s['best_lap']:.3f} s")

        if self.ch2_label is not None:
            ol = s['opp_laps']
            self.ch2_label.setText(
                f"OVERTAKES: {s['overtakes']}  |  OPP LAPS: {ol[0]}/10  {ol[1]}/10  {ol[2]}/10"
            )

        best_t = s['best_lap']
        times = s['lap_times']
        for i in range(10):
            if i < len(times):
                lt = times[i]
                is_best = best_t is not None and abs(lt - best_t) < 1e-6
                self.lap_labels[i].setText(f"Lap {i+1:2d}: {lt:6.3f} s" + (' *' if is_best else ''))
                self.lap_labels[i].setStyleSheet(
                    'color: #50ff99; font-weight: bold; background: transparent;'
                    if is_best
                    else 'color: #eaf0f8; background: transparent;'
                )
            elif i == len(times):
                self.lap_labels[i].setText(f"Lap {i+1:2d}: {s['cur_lap_time']:6.2f} s...")
                self.lap_labels[i].setStyleSheet('color: #00e5ff; background: transparent;')
            else:
                self.lap_labels[i].setText(f'Lap {i+1:2d}:  --.--- s')
                self.lap_labels[i].setStyleSheet('color: #6b7688; background: transparent;')


def main():
    parser = argparse.ArgumentParser(description='Live RViz2 Telemetry HUD Overlay')
    parser.add_argument('--mode', choices=['challenge1', 'challenge2'], default='challenge1')
    parser.add_argument('--x', type=int, default=1480)
    parser.add_argument('--y', type=int, default=75)
    args, unknown = parser.parse_known_args()

    rclpy.init(args=unknown)
    node = TelemetrySubscriberNode(mode=args.mode, target_laps=10)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    app = QApplication(sys.argv)
    # Clamp overlay to right side of actual screen if screen is narrower than 1920
    screen = app.primaryScreen().availableGeometry()
    x_pos = min(args.x, max(20, screen.width() - 420))
    y_pos = min(args.y, max(40, screen.height() - 480))
    win = TelemetryOverlayWindow(node, args.mode, x_pos, y_pos)
    win.show()

    try:
        app.exec_()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
