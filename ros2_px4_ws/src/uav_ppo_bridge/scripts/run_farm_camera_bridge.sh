#!/usr/bin/env bash
set -euo pipefail

ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/${ROS_DISTRO}/setup.bash}"
ROS_WS="${ROS_WS:-$HOME/ros2_px4_ws}"

if [[ ! -f "$ROS_SETUP" ]]; then
    echo "Error: ROS setup not found: $ROS_SETUP" >&2
    exit 1
fi

source "$ROS_SETUP"

if [[ -f "$ROS_WS/install/setup.bash" ]]; then
    source "$ROS_WS/install/setup.bash"
fi

UAV_CAM="/world/farm/model/x500_mono_cam_0/link/camera_link/sensor/camera/image"
OVERVIEW_CAM="/world/farm/overview_camera/image"

echo "Bridging Gazebo farm cameras to ROS 2"
echo "UAV camera: $UAV_CAM"
echo "Overview camera: $OVERVIEW_CAM"

exec ros2 run ros_gz_image image_bridge "$UAV_CAM" "$OVERVIEW_CAM"
