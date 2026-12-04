"""清洗前按 SQLite 接收时间复核 ACT 原包，生成 Markdown 批次报告。"""
import argparse
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from act_bag_frames import NS, TOPICS, alignment, load_bag_index
from act_bag_qc_events import collect_events, timing_threshold
from clean_act_bags import DATA, select_inputs


LABELS = {"d455": "D455", "d435": "D435", "arm": "FR3", "hand": "Hand",
          "gello": "GELLO", "trigger": "扳机"}


def region(start, end, retained):
    if retained is None:
        return "无有效保留区间"
    lo, hi = retained
    if lo <= start and end <= hi:
        return "保留区间内"
    # A gap ending at the first retained sample has no missing time inside.
    if end <= lo or start >= hi:
        return "保留区间外"
    return "跨保留边界"


@dataclass
class BagCheck:
    name: str
    origin: int = 0
    common: tuple | None = None
    retained: tuple | None = None
    frames: int | None = None
    repeats: dict = field(default_factory=dict)
    details: list = field(default_factory=list)
    events: list = field(default_factory=list)
    issues: list = field(default_factory=list)

    def seconds(self, stamp):
        return f"{(int(stamp) - self.origin) / NS:.3f}"

    def interval(self, bounds):
        if bounds is None:
            return "—"
        return "–".join(self.seconds(t) for t in bounds)

    @property
    def verdict(self):
        if self.issues:
            return "完整性或覆盖异常"
        if any(e["repeats"] or region(e["start_ns"], e["end_ns"], self.retained) != "保留区间外"
               for e in self.events):
            return "保留区间需复核"
        return "仅区间外空档" if self.events else "通过"


def inspect_bag(path):
    bag = BagCheck(path.name)
    if not path.is_dir():
        bag.issues.append("缺包目录")
        return bag
    if not (path / "metadata.yaml").is_file():
        bag.issues.append("缺少 metadata.yaml")
        return bag
    try:
        metadata, files, tables, bag.issues = load_bag_index(path)
        bag.origin = metadata["starting_time"]["nanoseconds_since_epoch"]
        end = bag.origin + metadata["duration"]["nanoseconds"]
        declared = {e["topic_metadata"]["name"]: e.get("message_count")
                    for e in metadata.get("topics_with_message_count", [])}
        for key, rows in tables.items():
            times = rows[:, 0]
            span = int(times[-1] - times[0]) if len(times) else 0
            mean_hz = f"{(len(times) - 1) * NS / span:.2f}" if span else "—"
            period, threshold = timing_threshold(times)
            bounds = (times[0], times[-1]) if len(times) else None
            bag.details.append((
                LABELS[key], declared.get(TOPICS[key][0], "—"), len(times),
                bag.interval(bounds), mean_hz,
                f"{period / 1e6:.2f}" if period is not None else "—",
                f"{threshold / 1e6:.2f}" if threshold is not None else "—",
                f"{np.diff(times).max() / 1e6:.2f}" if len(times) > 1 else "—",
            ))
        if all(len(rows) for rows in tables.values()):
            first = max(rows[0, 0] for rows in tables.values())
            last = min(rows[-1, 0] for rows in tables.values())
            if first <= last:
                bag.common = first, last
        trimmed = ticks = selected = None
        try:
            trimmed, lo, hi, ticks, selected = alignment(tables, bag.origin, end)
            bag.retained = lo, hi
            bag.frames = len(ticks)
            bag.repeats = {key: int(np.count_nonzero(np.diff(selected[key]) == 0))
                           for key in ("d455", "d435")}
        except ValueError as error:
            bag.issues.append(f"无法生成 30 Hz 行：{error}")
        context_enabled = not any("类型或序列化" in issue for issue in bag.issues)
        bag.events = collect_events(tables, files, bag.retained, trimmed, ticks, selected,
                                    context_enabled=context_enabled)
    except (OSError, sqlite3.Error, yaml.YAMLError, KeyError, TypeError, ValueError) as error:
        bag.issues.append(f"读取失败（{type(error).__name__}）：{error}")
    return bag


def table_row(cells):
    return "| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") for c in cells) + " |"


def report_lines(batch, bags):
    lines = [f"# {batch} 原包质检", "", "## 复核清单", ""]
    for category in ("完整性或覆盖异常", "保留区间需复核", "仅区间外空档"):
        names = "、".join(b.name for b in bags if b.verdict == category)
        lines.append(f"- **{category}**　{names or '无'}")
    lines += ["", "下表时间均从各自原包起点计秒。复用时刻取 30 Hz 输出格点。同一相机连续选择同一条原消息，每多用一次计一帧。",
              "保留区间取首尾各剪 1 秒后六路的共同覆盖范围。", ""]
    for bag in bags:
        if not bag.issues and not bag.events:
            continue
        lines += [f"### {bag.name}", ""]
        for issue in bag.issues:
            lines.append(f"- {issue}")
        for e in bag.events:
            a, z = e["start_ns"], e["end_ns"]
            where = region(a, z, bag.retained)
            bounds = bag.interval((a, z)) if a != z else bag.seconds(a)
            lines.append(f"- **{bounds} s · {where}**　{e['context']}")
            for key, start, stop in e["gaps"]:
                location = region(start, stop, bag.retained)
                lines.append(f"  - {LABELS[key]} 空档 {bag.interval((start, stop))} s"
                             f"（{(stop - start) / 1e6:.1f} ms，{location}）")
            for key in ("d455", "d435"):
                times = [bag.seconds(t) for camera, t, _ in e["repeats"] if camera == key]
                if times:
                    lines.append(f"  - {LABELS[key]} 复用 {len(times)} 帧，输出格点 "
                                 + "、".join(times) + " s")
        lines.append("")
    lines += ["## 逐包汇总", "",
              "| 原包 | 判定 | 原始六路共同区间 (s) | 清洗保留区间 (s) | 预测行数 | D455 复用 | D435 复用 |",
              "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for b in bags:
        lines.append(table_row([b.name, b.verdict, b.interval(b.common), b.interval(b.retained),
                                b.frames if b.frames is not None else "—",
                                b.repeats.get("d455", "—"), b.repeats.get("d435", "—")]))
    lines += ["", "## 六路明细", "",
              "平均接收率为（消息数 − 1）除以首末接收时间差。典型周期取正间隔中位数。"
              "相邻接收间隔达到 max(100 ms, 3 × 典型周期) 即列入复核，相互重叠的空档合并展示。"
              "仅凭接收空档无法确定硬件丢帧。", "",
              "动作阶段按 B 臂扳机记录推断（≤ 0.10 请求闭合，≥ 0.95 请求全开）。"
              "抓放结果以现场或人工回放为准。", "",
              "| 通道 | SQLite 与 metadata 核对的话题 | 预期消息类型（CDR） |",
              "| --- | --- | --- |"]
    for key, (name, cls) in TOPICS.items():
        typ = f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"
        lines.append(table_row([LABELS[key], f"`{name}`", f"`{typ}`"]))
    lines += ["", "| 原包 | 通道 | metadata 条数 | SQLite 条数 | 首末 (s) | 平均 Hz | 典型周期 ms | 复核阈值 ms | 最大间隔 ms |",
              "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for b in bags:
        for row in b.details:
            lines.append(table_row([b.name, *row]))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bag", help="单个原包目录名，例如 raw_052")
    group.add_argument("--range", dest="bounds", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--raw-root", type=Path, default=DATA / "act_raw")
    parser.add_argument("--report-root", type=Path, default=DATA / "qc")
    args = parser.parse_args()
    try:
        batch, paths = select_inputs(args.raw_root, args.bag, args.bounds, require_metadata=False)
    except ValueError as error:
        parser.error(str(error))
    bags = [inspect_bag(path) for path in paths]
    report = args.report_root / f"{batch}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(report_lines(batch, bags)) + "\n", encoding="utf-8")
    focus = [b.name for b in bags if b.issues or b.verdict == "保留区间需复核"]
    outside = [b.name for b in bags if b.verdict == "仅区间外空档"]
    print(f"共 {len(bags)} 包。重点复核：{'、'.join(focus) or '无'}")
    print(f"仅保留区间外有空档：{'、'.join(outside) or '无'}")
    print(f"报告：{report.resolve()}")


if __name__ == "__main__":
    main()
