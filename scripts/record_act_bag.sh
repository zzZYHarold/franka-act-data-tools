#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
capture_root="$(dirname "$(dirname "$(realpath "$0")")")/data/act_raw"
mkdir -p "$capture_root"
topics=(
  /camera_abc/D435/color/image_raw/compressed
  /camera_abc/D455/color/image_raw/compressed
  /franka_robot_state_broadcaster/measured_joint_states
  /franka_gripper/joint_states
  /gello/joint_states
  /gripper/gripper_client/target_gripper_width_percent
)
last=50
for path in "$capture_root"/raw_*; do
  number=${path##*/raw_}
  if [[ $number =~ ^[0-9]+$ ]] && (( 10#$number > last )); then
    last=$((10#$number))
  fi
done
printf -v bag '%s/raw_%03d' "$capture_root" "$((last + 1))"
echo "本次录包：$bag"
exec ros2 bag record -s sqlite3 -o "$bag" "${topics[@]}"
