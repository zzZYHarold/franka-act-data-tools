# Franka ACT 数据工具

使用 ROS 2 Humble 录制六路话题，以 D455 真实帧为锚点生成 30 Hz LeRobot v3 抓放示范。下列命令在克隆出的仓库根目录执行。

## 准备环境

在安装 ROS 2 Humble 的 Ubuntu 22.04 主机上，用 Python 3.10 创建清洗环境。可复用已有环境，将下文的 `.venv-clean/bin/python` 换成对应解释器。

```bash
git clone https://github.com/zzZYHarold/franka-act-data-tools.git
cd franka-act-data-tools
/usr/bin/python3 -m venv .venv-clean
.venv-clean/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1' 'torchvision==0.22.1'
.venv-clean/bin/python -m pip install 'lerobot==0.4.3' 'av==15.1.0' PyYAML
source /opt/ros/humble/setup.bash
```

## 录制和质检

将已有原包目录放在 `data/act_raw/` 下，各包保留 metadata.yaml 和 SQLite 分片。采集新示范时，先在现场启动双相机和遥操节点，再运行 `bash scripts/record_act_bag.sh`。每次运行录一包，从 raw_051 起按已有最大编号递增，Ctrl+C 结束。

```bash
.venv-clean/bin/python scripts/check_act_bags.py --range 51 100
less data/qc/raw_051-raw_100.md
```

单包质检可用 `--bag raw_052`。报告给出训练保留区间、接收空档、双相机复用次数和对应时刻。需要查看图像时，安装 Humble 的 rqt_bag 和 rqt_bag_plugins 后执行 `bash scripts/view_act_bag.sh data/act_raw/raw_052`。

## 清洗

随仓库提供的标定适用于这批 B 臂示范。需要实测其他夹爪时，启动对应的手指反馈，运行 `/usr/bin/python3 scripts/calibrate_b_gripper.py --output data/new_gripper_calibration.json`，按提示采集空载全开和全闭状态，再将新文件传给清洗脚本。

```bash
.venv-clean/bin/python scripts/clean_act_bags.py --range 51 100 --calibration data/b_gripper_calibration.json
```

编号范围包含两端，范围内每包生成一个 episode。脚本按接收时间裁去首尾各 1 秒，在六路共同区间按 D455 对齐，线性插值两指总开度后归一化。数据集位于 `data/clean_demo/raw_051-raw_100/`，包含两路 H.264 MP4、Parquet 和 `meta/cleaning_report.json`。

## 离线测试

```bash
source /opt/ros/humble/setup.bash
.venv-clean/bin/python -m unittest discover -s scripts
```
