#!/usr/bin/env bash
set -euo pipefail

ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/${ROS_DISTRO}/setup.bash}"
ROS_WS="${ROS_WS:-$HOME/ros2_px4_ws}"
XRCE_PORT="${XRCE_PORT:-8888}"

if [[ ! -f "$ROS_SETUP" ]]; then
    echo "Error: ROS setup not found: $ROS_SETUP" >&2
    exit 1
fi

source "$ROS_SETUP"

if [[ -f "$ROS_WS/install/setup.bash" ]]; then
    source "$ROS_WS/install/setup.bash"
fi

echo "Starting Micro-XRCE-DDS-Agent on UDP port $XRCE_PORT"
exec MicroXRCEAgent udp4 -p "$XRCE_PORT"
