#!/usr/bin/env python3
"""手动测量 B 臂 Franka Hand 总开度，单位为米。"""

import argparse
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from statistics import median
import tempfile
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


TOPIC = "/franka_gripper/joint_states"
FINGERS = ("fr3_finger_joint1", "fr3_finger_joint2")


def total_width(names, positions):
    """按关节名合计实测位移（米）。

    >>> total_width(["fr3_finger_joint2", "fr3_finger_joint1"], [0.025, 0.025])
    0.05
    """
    if len(names) != len(positions) or set(names) != set(FINGERS) or len(names) != 2:
        raise ValueError(f"期望两指位置，实际为 {names}, {positions}")
    width = sum(positions)
    if not isfinite(width):
        raise ValueError("夹爪反馈有非有限值")
    return width


def sample_endpoint(node, label):
    input(f"请现场确认 B 臂夹爪空载、已{label}并保持静止，再按 Enter 采样两秒。")
    widths = []

    def receive(msg):
        widths.append(total_width(msg.name, msg.position))

    sub = node.create_subscription(JointState, TOPIC, receive, qos_profile_sensor_data)
    try:
        started_at = datetime.now(timezone.utc).isoformat()
        end = time.monotonic() + 2
        while (remaining := end - time.monotonic()) > 0:
            rclpy.spin_once(node, timeout_sec=remaining)
        ended_at = datetime.now(timezone.utc).isoformat()
    finally:
        node.destroy_subscription(sub)
    if len(widths) < 2:
        raise ValueError(f"{label}期间只收到 {len(widths)} 条反馈，请检查 {TOPIC}")
    result = median(widths)
    print(f"{label}：{len(widths)} 条反馈，中位数 {result:.7f} m，"
          f"范围 {min(widths):.7f}–{max(widths):.7f} m")
    return result, {"count": len(widths), "started_at": started_at, "ended_at": ended_at}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="输出标定 JSON 路径")
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node("calibrate_b_gripper")
    try:
        opened, open_samples = sample_endpoint(node, "全开")
        closed, closed_samples = sample_endpoint(node, "全闭")
        if opened <= closed:
            raise ValueError(f"全开值 {opened} 必须大于全闭值 {closed}")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    calibration = {"arm": "B", "open_m": opened, "closed_m": closed,
                   "samples": {"open": open_samples, "closed": closed_samples},
                   "measured_at": datetime.now(timezone.utc).isoformat(), "topic": TOPIC}
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as f:
        json.dump(calibration, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)
    print(f"已写入 {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, EOFError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
