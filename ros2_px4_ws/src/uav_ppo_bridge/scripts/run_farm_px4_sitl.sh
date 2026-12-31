#!/usr/bin/env bash
set -euo pipefail

ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/${ROS_DISTRO}/setup.bash}"
ROS_WS="${ROS_WS:-$HOME/ros2_px4_ws}"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
PPO_VENV_BIN="${PPO_VENV_BIN:-}"

if [[ ! -f "$ROS_SETUP" ]]; then
    echo "Error: ROS setup not found: $ROS_SETUP" >&2
    exit 1
fi

if [[ ! -d "$PX4_DIR" ]]; then
    echo "Error: PX4 directory not found: $PX4_DIR" >&2
    echo "Set PX4_DIR to your PX4-Autopilot directory." >&2
    exit 1
fi

# Keep the environment predictable without hardcoding a username.
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH LIBRARY_PATH PKG_CONFIG_PATH

if [[ -n "$PPO_VENV_BIN" && -d "$PPO_VENV_BIN" ]]; then
    export PATH="$PPO_VENV_BIN:$PATH"
fi

source "$ROS_SETUP"

if [[ -f "$ROS_WS/install/setup.bash" ]]; then
    source "$ROS_WS/install/setup.bash"
fi

export PX4_GZ_WORLD="${PX4_GZ_WORLD:-farm}"
export PX4_GZ_MODEL_POSE="${PX4_GZ_MODEL_POSE:--20,-20,0.2,0,0,1.5707963}"

echo "Starting PX4 SITL in Gazebo farm world"
echo "PX4 directory: $PX4_DIR"
echo "World: $PX4_GZ_WORLD"
echo "Model pose: $PX4_GZ_MODEL_POSE"

cd "$PX4_DIR"
exec make px4_sitl gz_x500_mono_cam
