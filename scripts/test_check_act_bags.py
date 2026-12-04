"""Offline QC regression tests for Humble SQLite bags."""

import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from rclpy.serialization import serialize_message
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32

from act_bag_frames import ARM_NAMES, HAND_NAMES, NS, TOPICS, alignment, load_bag_index
from act_bag_qc_events import collect_events
from check_act_bags import region


def write_bag(path, *, missing=None, holes=None):
    """Three seconds at 60 Hz for RGB, 15 Hz for Hand and 30 Hz otherwise."""
    path.mkdir()
    metadata = {
        "storage_identifier": "sqlite3", "relative_file_paths": ["test.db3"],
        "starting_time": {"nanoseconds_since_epoch": 0}, "duration": {"nanoseconds": 3 * NS},
        "message_count": 0, "topics_with_message_count": [],
    }
    with closing(sqlite3.connect(path / "test.db3")) as db:
        db.execute("CREATE TABLE topics(id, name, type, serialization_format)")
        db.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id, timestamp, data)")
        for topic_id, (key, (name, cls)) in enumerate(TOPICS.items()):
            if key == missing:
                continue
            typ = f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"
            db.execute("INSERT INTO topics VALUES(?, ?, ?, 'cdr')", (topic_id, name, typ))
            if cls == JointState:
                names = HAND_NAMES if key == "hand" else ARM_NAMES
                message = JointState(name=list(names), position=[0.01] * len(names))
            elif cls == Float32:
                message = Float32(data=1.0)
            else:
                message = cls()
            data = serialize_message(message)
            stride = {"d435": 1, "d455": 1, "hand": 4}.get(key, 2)
            skipped = (holes or {}).get(key, ())
            rows = [(topic_id, n * NS // 60, data) for n in range(0, 181, stride) if n not in skipped]
            db.executemany("INSERT INTO messages(topic_id, timestamp, data) VALUES(?, ?, ?)", rows)
            metadata["topics_with_message_count"].append({
                "topic_metadata": {"name": name, "type": typ, "serialization_format": "cdr"},
                "message_count": len(rows),
            })
            metadata["message_count"] += len(rows)
        db.commit()
    (path / "metadata.yaml").write_text(yaml.safe_dump({"rosbag2_bagfile_information": metadata}))


def inspect_events(path):
    _, files, tables, issues = load_bag_index(path)
    assert not issues, issues
    trimmed, lo, hi, ticks, selected = alignment(tables, 0, 3 * NS)
    events = collect_events(tables, files, (lo, hi), trimmed, ticks, selected)
    return events, (lo, hi)


class CheckBagsTest(unittest.TestCase):
    def test_missing_topic_keeps_next_bag_in_report(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_bag(root / "raw_001", missing="hand")
            write_bag(root / "raw_002")
            command = [sys.executable, str(Path(__file__).with_name("check_act_bags.py")),
                       "--range", "1", "2", "--raw-root", str(root), "--report-root", str(root)]
            result = subprocess.run(command, capture_output=True, text=True)
            report = root / "raw_001-raw_002.md"
            self.assertTrue(report.is_file(), result.stderr)
            text = report.read_text()
            self.assertIn("SQLite 缺少话题 " + TOPICS["hand"][0], text)
            self.assertRegex(text, r"(?m)^\|[^\n]*raw_002[^\n]*\b31\b")

    def test_overlapping_gaps_cross_retained_boundary(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "raw_001"
            # D435 pauses across the one-second crop and overlaps an FR3 pause.
            write_bag(path, holes={"d435": range(55, 66), "arm": range(63, 78)})
            events, retained = inspect_events(path)
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual({entry[0] for entry in event["gaps"]}, {"d435", "arm"})
            self.assertEqual((event["start_ns"], event["end_ns"]), (900_000_000, 1_300_000_000))
            self.assertEqual(retained[0], 1_100_000_000)
            self.assertEqual(region(event["start_ns"], event["end_ns"], retained), "跨保留边界")

    def test_hand_gap_below_three_typical_periods(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "raw_001"
            # One missing 15 Hz hand message spans 133 ms and stays below its 200 ms threshold.
            write_bag(path, holes={"hand": (80,)})
            events, _ = inspect_events(path)
            self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
