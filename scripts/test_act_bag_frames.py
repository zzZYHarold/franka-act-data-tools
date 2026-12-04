"""Offline regression test. Run with Humble sourced: python3 -m unittest discover -s scripts."""

import sqlite3
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from PIL import Image
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Float32

from act_bag_frames import ARM_NAMES, HAND_NAMES, NS, TASK, TOPICS, _nearest, load_bag_index, read_episode


class BagFramesTest(unittest.TestCase):
    def test_tie_and_recording_edges(self):
        indices = _nearest(np.array([10, 20]), np.array([9, 15, 16, 25]))
        self.assertEqual(list(indices), [0, 0, 1, 1])

    def test_cut_alignment_interpolation_and_rgb(self):
        def tick(n):
            return (n * NS) // 60

        with TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = {
                "storage_identifier": "sqlite3", "relative_file_paths": ["test.db3"],
                "starting_time": {"nanoseconds_since_epoch": 0},
                "duration": {"nanoseconds": 3 * NS},
            }
            (path / "metadata.yaml").write_text(yaml.safe_dump({"rosbag2_bagfile_information": metadata}))
            db = sqlite3.connect(path / "test.db3")
            db.execute("create table topics(id, name, type, serialization_format)")
            db.execute("create table messages(id integer primary key, topic_id, timestamp, data)")
            for topic_id, (key, (name, cls)) in enumerate(TOPICS.items()):
                typ = f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"
                db.execute("insert into topics values(?,?,?,?)", (topic_id, name, typ, "cdr"))
                ticks = range(0, 181, {"d455": 1, "hand": 4}.get(key, 2))
                for n in ticks:
                    if cls == CompressedImage:
                        stream = BytesIO()
                        Image.new("RGB", (640, 480), (n, 10, 20)).save(stream, "PNG")
                        msg = cls(format="png", data=stream.getvalue())
                    elif cls == JointState:
                        names = HAND_NAMES if key == "hand" else ARM_NAMES
                        values = [0.04 * (n - 60) / 60] * 2 if key == "hand" else list(range(7))
                        msg = cls(name=list(reversed(names)), position=[float(x) for x in reversed(values)])
                    else:
                        msg = Float32(data=0.75)
                    db.execute("insert into messages(topic_id,timestamp,data) values(?,?,?)",
                               (topic_id, tick(n), serialize_message(msg)))
            db.commit()
            db.close()

            frames, summary = read_episode(path, 0, 0.08)
            self.assertEqual(summary["frames"], 31)
            self.assertEqual(summary["raw_duration_s"], 3)
            self.assertEqual(summary["trimmed_duration_s"], 1)
            self.assertEqual(summary["repeated_d435_frames"], 0)
            self.assertEqual(summary["repeated_d455_frames"], 0)
            self.assertEqual(summary["max_d455_grid_error_ms"], 0)
            self.assertAlmostEqual(summary["max_hand_interpolation_span_ms"], 1000 / 15, places=5)
            self.assertEqual(summary["first_d455_ns"], NS)
            self.assertEqual(summary["last_d455_ns"], 2 * NS)
            for i, frame in enumerate(frames):
                np.testing.assert_allclose(frame["observation.state"], [*range(7), i / 30], atol=1e-6)
                np.testing.assert_allclose(frame["action"], [*range(7), 0.75])
                for cam in ("d435", "d455"):
                    np.testing.assert_equal(frame[f"observation.images.{cam}"][0, 0], [60 + i*2, 10, 20])
                self.assertEqual(frame["task"], TASK)
            db = sqlite3.connect(path / "test.db3")
            db.execute("delete from messages where topic_id=(select id from topics where name=?) "
                       "and timestamp between ? and ?", (TOPICS["d455"][0], tick(71), tick(77)))
            db.commit()
            frames, summary = read_episode(path, 0, 0.08)
            # Grid ticks 72 and 74 reuse frame 70; tick 76 selects frame 78.
            indices = [int(frame["observation.images.d455"][0, 0, 0]) for frame in frames]
            self.assertEqual(len(indices), 31)
            self.assertEqual(summary["frames"], len(indices))
            self.assertEqual(indices[5:10], [70, 70, 70, 78, 78])
            self.assertEqual(summary["repeated_d455_frames"], 3)
            db.execute("delete from messages where topic_id=(select id from topics where name=?)",
                       (TOPICS["hand"][0],))
            db.execute("update topics set type='wrong' where name=?", (TOPICS["trigger"][0],))
            db.commit()
            _, _, tables, issues = load_bag_index(path)
            self.assertEqual(tables["hand"].shape, (0, 3))
            self.assertTrue(any("消息数为零" in issue for issue in issues))
            self.assertTrue(any("类型或序列化不符" in issue for issue in issues))
            self.assertTrue(any("总消息数不符" in issue for issue in issues))
            self.assertTrue(any("metadata 缺少话题" in issue for issue in issues))
            db.execute("update topics set type='std_msgs/msg/Float32' where name=?", (TOPICS["trigger"][0],))
            db.commit()
            db.close()
            with self.assertRaisesRegex(ValueError, "no samples"):
                read_episode(path, 0, 0.08)


if __name__ == "__main__":
    unittest.main()
