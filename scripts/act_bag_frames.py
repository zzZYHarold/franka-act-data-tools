"""Read one SQLite3 rosbag episode on a 30 Hz D455-anchored timeline."""

import sqlite3
from contextlib import ExitStack, closing
from io import BytesIO
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Float32


FPS = 30
NS = 1_000_000_000
TASK = "Pick up and place the object."
TOPICS = {
    "d455": ("/camera_abc/D455/color/image_raw/compressed", CompressedImage),
    "d435": ("/camera_abc/D435/color/image_raw/compressed", CompressedImage),
    "arm": ("/franka_robot_state_broadcaster/measured_joint_states", JointState),
    "hand": ("/franka_gripper/joint_states", JointState),
    "gello": ("/gello/joint_states", JointState),
    "trigger": ("/gripper/gripper_client/target_gripper_width_percent", Float32),
}
ARM_NAMES = tuple(f"fr3_joint{i}" for i in range(1, 8))
HAND_NAMES = ("fr3_finger_joint1", "fr3_finger_joint2")


def _nearest(times, targets):
    """Return closest indices, preferring the earlier sample on a tie."""
    right = np.minimum(np.searchsorted(times, targets), len(times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(targets - times[left]) <= abs(times[right] - targets), left, right)


def _open_db(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _joint_positions(msg, names):
    if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
        raise ValueError(f"Invalid JointState names/positions: {list(msg.name)}")
    positions = dict(zip(msg.name, msg.position))
    values = np.array([positions[name] for name in names], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite joint position in {names}")
    return values


def _rgb(msg):
    with Image.open(BytesIO(bytes(msg.data))) as image:
        if image.size != (640, 480):
            raise ValueError(f"Expected 640x480 RGB camera, found {image.size}")
        return np.array(image.convert("RGB"), dtype=np.uint8)


def load_bag_index(path, *, check_metadata=True):
    """Read sorted (receive time ns, file number, message id) per source, without payloads."""
    path = Path(path)
    with (path / "metadata.yaml").open() as f:
        metadata = yaml.safe_load(f)["rosbag2_bagfile_information"]
    if metadata["storage_identifier"] != "sqlite3":
        raise ValueError(f"{path}: expected sqlite3")
    files = [path / name for name in metadata["relative_file_paths"]]
    index = {key: [] for key in TOPICS}
    issues = []
    expected = {name: (key, f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}")
                for key, (name, cls) in TOPICS.items()}
    seen_topics = set()
    total_count = 0
    for db_number, file in enumerate(files):
        try:
            with closing(_open_db(file)) as db:
                streams = {}
                for tid, name, typ, fmt in db.execute("SELECT id, name, type, serialization_format FROM topics"):
                    if name in expected:
                        key, expected_type = expected[name]
                        seen_topics.add(key)
                        streams[tid] = index[key]
                        if (typ, fmt) != (expected_type, "cdr"):
                            issues.append(f"{file.name} 中 {name} 类型或序列化不符：{typ}, {fmt}")
                # The Humble SQLite bags have a timestamp index but no topic_id index.
                for tid, stamp, rowid in db.execute("SELECT topic_id, timestamp, id FROM messages"):
                    total_count += 1
                    if tid in streams:
                        streams[tid].append((stamp, db_number, rowid))
        except sqlite3.Error as error:
            raise ValueError(f"{file}: {error}") from error
    tables = {key: np.asarray(sorted(rows), dtype=np.int64).reshape(-1, 3)
              for key, rows in index.items()}
    if check_metadata:
        declared = {entry["topic_metadata"]["name"]: entry
                    for entry in metadata.get("topics_with_message_count", [])}
        for name, (key, expected_type) in expected.items():
            if key not in seen_topics:
                issues.append(f"SQLite 缺少话题 {name}")
            elif not len(tables[key]):
                issues.append(f"SQLite 话题 {name} 消息数为零")
            if name not in declared:
                issues.append(f"metadata 缺少话题 {name}")
                continue
            entry = declared[name]
            spec = entry["topic_metadata"]
            if spec.get("type") != expected_type or spec.get("serialization_format") != "cdr":
                issues.append(f"metadata 中 {name} 类型或序列化不符："
                              f"{spec.get('type')}, {spec.get('serialization_format')}")
            if entry.get("message_count") != len(tables[key]):
                issues.append(f"{name} 消息数不符：metadata={entry.get('message_count')}, "
                              f"SQLite={len(tables[key])}")
        if metadata.get("message_count") != total_count:
            issues.append(f"总消息数不符：metadata={metadata.get('message_count')}, "
                          f"SQLite={total_count}")
    return metadata, files, tables, issues


def alignment(tables, start, end):
    """Trim 1 s per bag edge; return trimmed tables and nearest indices into them."""
    trimmed = {}
    for key, table in tables.items():
        t = table[:, 0]
        first = np.searchsorted(t, start + NS)
        stop = np.searchsorted(t, end - NS, side="right")
        trimmed[key] = table[first:stop]
        if not len(trimmed[key]):
            raise ValueError(f"{TOPICS[key][0]} has no samples after trimming")
    tables = trimmed
    times = {key: table[:, 0] for key, table in tables.items()}
    lo = max(t[0] for t in times.values())
    hi = min(t[-1] for t in times.values())
    first = np.searchsorted(times["d455"], lo)
    stop = np.searchsorted(times["d455"], hi, side="right")
    available = times["d455"][first:stop]
    if not available.size:
        raise ValueError("no D455 frame in the shared interval")
    ticks = available[0] + np.arange((hi - available[0]) * FPS // NS + 1) * NS // FPS
    anchors = first + _nearest(available, ticks)
    stamps = times["d455"][anchors]
    selected = {key: _nearest(t, stamps) for key, t in times.items() if key != "hand"}
    selected["d455"] = anchors
    return tables, int(lo), int(hi), ticks, selected


def read_episode(path, closed_m, open_m):
    """Return a frame iterator and JSON-compatible summary for a finished bag."""
    if not np.isfinite([closed_m, open_m]).all() or open_m <= closed_m:
        raise ValueError("Gripper calibration requires finite closed_m < open_m")
    path = Path(path)
    metadata, files, tables, issues = load_bag_index(path, check_metadata=False)
    if issues:
        raise ValueError(f"{path}: {'; '.join(issues)}")
    start = metadata["starting_time"]["nanoseconds_since_epoch"]
    end = start + metadata["duration"]["nanoseconds"]
    tables, lo, hi, ticks, selected = alignment(tables, start, end)
    times = {key: table[:, 0] for key, table in tables.items()}
    anchors = selected["d455"]
    stamps = times["d455"][anchors]
    hand_times = times["hand"]
    right = np.searchsorted(hand_times, stamps)
    interpolate_at = right[hand_times[right] != stamps]
    bracket_ns = hand_times[interpolate_at] - hand_times[interpolate_at - 1]
    summary = {
        "source_bag": path.name,
        "frames": len(stamps),
        "raw_duration_s": (end - start) / NS,
        "trimmed_duration_s": (end - start - 2 * NS) / NS,
        "common_duration_s": (int(hi) - int(lo)) / NS,
        "first_d455_ns": int(stamps[0]),
        "last_d455_ns": int(stamps[-1]),
        "repeated_d455_frames": int(np.count_nonzero(np.diff(anchors) == 0)),
        "repeated_d435_frames": int(np.count_nonzero(np.diff(selected["d435"]) == 0)),
        "max_d455_grid_error_ms": float(np.max(abs(stamps - ticks)) / 1e6),
        "max_hand_interpolation_span_ms": float(bracket_ns.max(initial=0) / 1e6),
        "max_alignment_error_ms": {
            key: float(np.max(abs(times[key][indices] - stamps)) / 1e6)
            for key, indices in selected.items() if key != "d455"
        },
    }

    def frames():
        with ExitStack() as stack:
            dbs = [stack.enter_context(closing(_open_db(file))) for file in files]

            def message(key, i):
                _, db_number, rowid = tables[key][i]
                data, = dbs[db_number].execute(
                    "SELECT data FROM messages WHERE id = ?", (int(rowid),)
                ).fetchone()
                return deserialize_message(data, TOPICS[key][1])

            widths = [_joint_positions(message("hand", i), HAND_NAMES).sum()
                      for i in range(len(times["hand"]))]
            # Subtract the origin in integer ns before np.interp converts to float.
            interpolated = np.interp(stamps - lo, times["hand"] - lo, widths)
            openness = np.clip((interpolated - closed_m) / (open_m - closed_m), 0, 1)
            for i in range(len(stamps)):
                arm = _joint_positions(message("arm", selected["arm"][i]), ARM_NAMES)
                gello = _joint_positions(message("gello", selected["gello"][i]), ARM_NAMES)
                trigger = message("trigger", selected["trigger"][i]).data
                if not 0 <= trigger <= 1:
                    raise ValueError(f"{path}: trigger out of range at frame {i}: {trigger}")
                frame = {
                    "observation.state": np.append(arm, openness[i]).astype(np.float32),
                    "action": np.append(gello, trigger).astype(np.float32),
                    "task": TASK,
                }
                for key in ("d455", "d435"):
                    frame[f"observation.images.{key}"] = _rgb(message(key, selected[key][i]))
                yield frame

    return frames(), summary
