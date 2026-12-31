# UAV Vision PPO 🚁

**Vision-Based Autonomous UAV Navigation and Agricultural Field Coverage using Proximal Policy Optimization (PPO)**

An experimental UAV navigation and agricultural field coverage project combining computer vision, reinforcement learning, ROS 2, PX4, and Gazebo simulation.

The project explores autonomous navigation through agricultural environments, crop-row traversal, obstacle-aware route planning, and multi-row field coverage.

## Project Overview

The objective is to develop a vision-based UAV navigation system capable of understanding a simulated agricultural environment and navigating through crop rows while considering obstacles and coverage requirements.

The project includes:

- Vision-based UAV navigation environments.
- PPO-based reinforcement learning experiments.
- Agricultural farm simulation environments.
- Crop-row and waypoint planning.
- ROS 2 and PX4 integration.
- Gazebo Harmonic simulation.
- Evaluation, visualization, and coverage analysis.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Reinforcement Learning | PPO, Stable-Baselines3 |
| Environment | Gymnasium |
| Computer Vision | OpenCV |
| Numerical Computing | NumPy |
| Visualization | Matplotlib |
| Robotics Middleware | ROS 2 |
| Flight Control | PX4 |
| Simulation | Gazebo Harmonic |

## Project Structure

```text
UAV-Vision-PPO/
│
├── configs/             # Training and simulation configurations
├── docs/                # Architecture and implementation documentation
├── env/                 # UAV navigation and farm environments
├── evaluation/          # Evaluation and analysis scripts
├── models/              # Model-related documentation
├── results/
│   ├── plots/
│   └── live_farm/       # Farm simulation output images
│
├── ros2_px4_ws/
│   └── src/
│       └── uav_ppo_bridge/
│
├── tests/               # Environment and pipeline tests
├── training/            # PPO training scripts
├── visualization/       # Trajectory visualization utilities
│
├── requirements.txt
└── README.md
```

## Experimental Results

The following results were obtained during different simulation experiments:

| Experiment | Observed Result |
|---|---|
| Hybrid multi-row simulation | 11/11 waypoints reached, with 144 supervisory assists |
| Six-row simulation demonstration | 99/99 waypoints reached using deterministic PX4 position-setpoint tracking |
| Field coverage | 83.75% (402/480 cells) |
| FarmPPO6 training | 149,504 of 3,000,000 planned steps completed before interruption |

**Important:** The six-row demonstration used deterministic tracking, not learned PPO control. The results from the different experiments should not be interpreted as one fully PPO-controlled flight demonstration.

## Visual Results

The following images show the simulated agricultural environment, crop-row layouts, route planning, obstacle analysis, and coverage progress.

### 1. Farm Environment and Overview

![Farm overview](results/live_farm/farm_overview_aerial.png)

![Detected environment map](results/live_farm/detected_environment_map.png)

### 2. Crop-Row Detection and Alignment

![Six crop rows](results/live_farm/farm_six_rows_annotated_environment.png)

![Crop row alignment](results/live_farm/farm_crop_row_alignment_overlay.png)

![Six crop rows route plot](results/live_farm/6_crop_rows_route_plot.png)

### 3. Route Planning and Obstacle Analysis

![Farm route closeup](results/live_farm/farm_c8_route_closeup.png)

![Inflated keepout regions](results/live_farm/farm_c8_full_inflated_keepout.png)

![Obstacle annotation](results/live_farm/farm_obstacle_annotation_overlay.png)

![Effective obstacle radius](results/live_farm/farm_obstacle_effective_radius_overlay.png)

![Manual obstacle candidates](results/live_farm/farm_manual_obstacle_candidates.png)

![Contour numbered audit](results/live_farm/farm_contour_numbered_audit.png)

![Farm SDF validation](results/live_farm/farm_sdf_validation_overlay.png)

### 4. Coverage Progress

![Farm coverage progress](results/live_farm/UAV%20Farm%20Coverage%20Progress%20Infographic.png)

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/code-with-bharat/UAV-Vision-PPO.git
cd UAV-Vision-PPO
```

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

Linux:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

**Note:** ROS 2, PX4, and Gazebo require separate installation and configuration. Refer to the documentation in the `docs/` directory before running the integrated simulation.

## Documentation

Additional technical documentation is available in the `docs/` directory:

- `ALGORITHM_ARCHITECTURE.md` – Algorithm and system architecture.
- `ALGORITHM_USAGE.md` – Usage notes.
- `IMPLEMENTATION_STATUS.md` – Implementation status.
- `FarmPPO_Evidence_Reconciliation.md` – Experimental evidence and result reconciliation.

## Current Limitations

- FarmPPO6 training was interrupted before reaching its planned training steps.
- The six-row demonstration used deterministic position-setpoint tracking rather than learned PPO control.
- Physical UAV flight testing has not been demonstrated.
- Model checkpoints and large training outputs are not included in this repository.
- This is an experimental research project, not a production-ready or certified flight-control system.

## Author

**Bharat Kumar Choudhary**

GitHub: [@code-with-bharat](https://github.com/code-with-bharat)

---

*Developed as an experimental project exploring reinforcement learning, computer vision, and autonomous UAV navigation for agricultural applications.*
