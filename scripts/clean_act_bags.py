"""Convert selected B-arm ROS 2 SQLite bags to a local LeRobot v3 dataset."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


DATA = Path(__file__).resolve().parents[1] / "data"
JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
CAMERAS = ("observation.images.d455", "observation.images.d435")
FPS = 30


def select_inputs(raw_root, bag, bounds, *, require_metadata=True):
    if bag is not None:
        if not bag or Path(bag).name != bag or bag in (".", ".."):
            raise ValueError("--bag must be a directory name under data/act_raw")
        names = [bag]
        batch = bag
    else:
        first, last = bounds
        if not 1 <= first <= last:
            raise ValueError("--range requires 1 <= FIRST <= LAST")
        names = [f"raw_{i:03d}" for i in range(first, last + 1)]
        batch = f"{names[0]}-{names[-1]}"
    paths = [raw_root / name for name in names]
    if require_metadata:
        missing = [p.name for p in paths if not (p / "metadata.yaml").is_file()]
        if missing:
            raise ValueError("Missing bag or metadata.yaml: " + ", ".join(missing))
    return batch, paths


def load_calibration(path):
    with path.open() as stream:
        calibration = json.load(stream)
    if not isinstance(calibration, dict):
        raise ValueError("Expected a JSON object containing closed_m and open_m")
    for key in ("closed_m", "open_m"):
        value = calibration.get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Calibration needs a finite {key} (metres)")
    if calibration["closed_m"] >= calibration["open_m"]:
        raise ValueError("Calibration requires open_m > closed_m")
    return calibration


def verify_dataset(repo_id, root, summaries):
    import av
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    reader = LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav")
    total = sum(ep["frames"] for ep in summaries)
    if (reader.num_episodes, len(reader), reader.fps) != (len(summaries), total, FPS):
        raise ValueError("Reloaded episode/frame count or FPS differs from converted data")

    start = 0
    for index, ep in enumerate(summaries):
        count = ep["frames"]
        for offset in {0, count // 2, count - 1}:
            row = reader[start + offset]
            if (row["frame_index"].item() != offset or row["episode_index"].item() != index
                    or abs(row["timestamp"].item() - offset / FPS) > 1e-4
                    or row["task"] != "Pick up and place the object."):
                raise ValueError(f"Invalid row index, timestamp or task in episode {index}")
            if any(tuple(row[key].shape) != (8,) for key in ("observation.state", "action")):
                raise ValueError(f"Invalid state/action in episode {index}")
            if any(tuple(row[key].shape) != (3, 480, 640) for key in CAMERAS):
                raise ValueError(f"Invalid camera sample in episode {index}")
        start += count

    for key in CAMERAS:
        decoded = 0
        for video in sorted((root / "videos" / key).rglob("*.mp4")):
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                if stream.codec_context.name != "h264" or stream.average_rate != FPS:
                    raise ValueError(f"Unexpected codec or FPS in {video.name}")
                decoded += sum(1 for _ in container.decode(stream))
        if decoded != total:
            raise ValueError(f"{key}: decoded {decoded} frames, expected {total}")


def convert(batch, bags, calibration, output_parent):
    from act_bag_frames import read_episode
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        key: {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
        for key in CAMERAS
    }
    features["observation.state"] = {
        "dtype": "float32", "shape": (8,), "names": JOINTS + ["gripper_open_fraction"],
    }
    features["action"] = {
        "dtype": "float32", "shape": (8,), "names": JOINTS + ["trigger_open_fraction"],
    }
    target = output_parent / batch
    if target.exists():
        raise FileExistsError(f"Output exists: {target}")
    output_parent.mkdir(parents=True, exist_ok=True)
    # Publish only after the parquet writers close and both video streams pass readback.
    with TemporaryDirectory(dir=output_parent, prefix=".clean-") as temporary:
        root = Path(temporary) / batch
        repo_id = f"local/{batch}"
        writer = LeRobotDataset.create(
            repo_id=repo_id, root=root, robot_type="franka_fr3", features=features,
            fps=FPS, use_videos=True, vcodec="h264", video_backend="pyav",
        )
        summaries = []
        for bag in bags:
            frames, summary = read_episode(bag, calibration["closed_m"], calibration["open_m"])
            for frame in frames:
                writer.add_frame(frame)
            writer.save_episode(parallel_encoding=False)
            summaries.append(summary)
            print(json.dumps(summaries[-1], ensure_ascii=False), flush=True)
        writer.finalize()
        verify_dataset(repo_id, root, summaries)
        report = {"calibration": calibration, "episodes": summaries}
        (root / "meta" / "cleaning_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        if target.exists():
            raise FileExistsError(f"Output exists: {target}")
        root.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bag", help="one bag directory name under data/act_raw")
    group.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"), dest="bounds")
    parser.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    try:
        batch, bags = select_inputs(DATA / "act_raw", args.bag, args.bounds)
        calibration = load_calibration(args.calibration)
        print(convert(batch, bags, calibration, DATA / "clean_demo"))
    except (ValueError, OSError) as error:
        parser.exit(1, f"clean_act_bags: {error}\n")


if __name__ == "__main__":
    main()
