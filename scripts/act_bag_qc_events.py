"""Locate raw receive gaps and annotate their overlap with 30 Hz camera reuse."""

from contextlib import ExitStack, closing

import numpy as np
from rclpy.serialization import deserialize_message

from act_bag_frames import ARM_NAMES, HAND_NAMES, TOPICS, _joint_positions, _open_db


def timing_threshold(timestamps):
    """Return the positive median period and gap threshold, both in ns."""
    periods = np.diff(timestamps)
    positive = periods[periods > 0]
    if not len(positive):
        return None, None
    median = float(np.median(positive))
    return median, max(100_000_000, 3 * median)


def collect_events(tables, files, retained, trimmed, ticks, selected, *, context_enabled=True):
    """Combine overlapping raw gaps and repeated output ticks, all in integer bag time."""
    marks = []
    for key, table in tables.items():
        times = table[:, 0]
        _, threshold = timing_threshold(times)
        if threshold is not None:
            for i in np.flatnonzero(np.diff(times) >= threshold):
                start, end = int(times[i]), int(times[i + 1])
                marks.append((start, end, "gaps", (key, start, end)))

    if retained is not None:
        anchors = trimmed["d455"][selected["d455"], 0]
        for key in ("d455", "d435"):
            for i in np.flatnonzero(np.diff(selected[key]) == 0) + 1:
                tick = int(ticks[i])
                marks.append((tick, tick, "repeats", (key, tick, int(anchors[i]))))

    events = []
    for start, end, field, item in sorted(marks):
        if not events or events[-1]["end_ns"] < start:
            events.append({"start_ns": start, "end_ns": end, "gaps": [], "repeats": []})
        event = events[-1]
        event["end_ns"] = max(event["end_ns"], end)
        event[field].append(item)

    if events and context_enabled:
        _annotate_context(events, tables, files)
    elif events:
        for event in events:
            event["context"] = "阶段待回放确认（消息类型或序列化异常）"
    return events


def _annotate_context(events, tables, files):
    times = {key: tables[key][:, 0] for key in ("trigger", "hand", "arm")}
    with ExitStack() as stack:
        dbs = [stack.enter_context(closing(_open_db(path))) for path in files]

        def sample(key, index):
            if not 0 <= index < len(times[key]):
                return None
            _, db_number, rowid = tables[key][index]
            data, = dbs[db_number].execute(
                "SELECT data FROM messages WHERE id = ?", (int(rowid),)
            ).fetchone()
            try:
                msg = deserialize_message(data, TOPICS[key][1])
                if key == "trigger":
                    return msg.data if 0 <= msg.data <= 1 else None
                if key == "hand":
                    return _joint_positions(msg, HAND_NAMES).sum() * 1000
                return _joint_positions(msg, ARM_NAMES)
            except (RuntimeError, ValueError, KeyError, TypeError):
                return None

        # Thresholds mirror the B-arm client's binary mode on the Float32 wire.
        unknown = "阶段待回放确认"
        phase = unknown
        saw_close = False
        values, phases = [], []
        stop = np.searchsorted(times["trigger"], events[-1]["end_ns"]) + 1
        for i in range(min(stop, len(times["trigger"]))):
            value = sample("trigger", i)
            if value is None:
                phase = unknown
            elif value <= float(np.float32(0.10)):
                phase = "闭合指令后"
                saw_close = True
            elif value >= float(np.float32(0.95)):
                phase = "释放指令后" if saw_close else "闭爪前"
            values.append(value)
            phases.append(phase)

        for event in events:
            bounds = {key: (np.searchsorted(t, event["start_ns"], side="right") - 1,
                            np.searchsorted(t, event["end_ns"])) for key, t in times.items()}
            left, right = bounds["trigger"]
            if 0 <= left <= right < len(phases):
                history = phases[left:right + 1]
                stage = " → ".join(p for i, p in enumerate(history) if not i or p != history[i - 1])
            else:
                stage = unknown
            trigger = [values[i] if 0 <= i < len(values) else None for i in (left, right)]
            hand = [sample("hand", i) for i in bounds["hand"]]
            arm_before, arm_after = (sample("arm", i) for i in bounds["arm"])
            delta_text = "FR3 关节变化未知"
            if arm_before is not None and arm_after is not None:
                delta = np.degrees(arm_after - arm_before)
                joint = int(np.argmax(abs(delta)))
                delta_text = f"FR3 最大关节变化 J{joint + 1} {delta[joint]:+.2f}°"
            cmd = " → ".join("未知" if v is None else f"{v:.3f}" for v in trigger)
            width = " → ".join("未知" if v is None else f"{v:.2f}" for v in hand)
            event["context"] = f"{stage}，扳机 {cmd}，两指总开度 {width} mm，{delta_text}"
