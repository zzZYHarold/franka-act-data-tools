#!/usr/bin/env bash
source /opt/ros/humble/setup.bash || exit 1

exec /usr/bin/python3 -B - "$@" <<'PY'
from io import BytesIO
import runpy

from rqt_bag_plugins import image_helper

# Humble 的 rqt_bag 图像插件用文本流读取 JPEG，压缩消息需要字节流。
image_helper.StringIO = lambda data: BytesIO(bytes(data))
runpy.run_path("/opt/ros/humble/lib/rqt_bag/rqt_bag", run_name="__main__")
PY
