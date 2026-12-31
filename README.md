# UAV Vision PPO 🚁

**Vision-Based Autonomous UAV Navigation and Agricultural Field Coverage using Proximal Policy Optimization (PPO)**

An experimental research project focused on autonomous UAV navigation in agricultural environments using computer vision, reinforcement learning, and simulation-based testing.

The project integrates **Python, PyTorch, PPO, ROS 2, PX4, and Gazebo Harmonic** to explore vision-based navigation and autonomous field coverage.

## Project Overview

The objective is to develop a vision-based UAV navigation system capable of navigating agricultural environments, following coverage routes, and interacting with a simulated PX4 flight-control stack.

Key areas of development:

- Vision-based UAV environment and observation processing.
- Reinforcement learning using Proximal Policy Optimization.
- Multi-row agricultural field coverage.
- Waypoint navigation and trajectory evaluation.
- ROS 2 and PX4 integration.
- Simulation and safety-oriented testing.

## System Architecture

The project is organized into the following modules:

| Directory | Description |
|---|---|
| `configs/` | Training and simulation configurations |
| `env/` | UAV navigation and simulation environments |
| `training/` | PPO training implementations |
| `evaluation/` | Model evaluation and trajectory analysis |
| `visualization/` | Trajectory and result visualization |
| `models/` | Model-related documentation |
| `ros2_px4_ws/` | ROS 2 and PX4 integration |
| `tests/` | Environment, coverage and pipeline tests |
| `results/` | Experimental plots and screenshots |
| `docs/` | Technical documentation |

## Technologies Used

- Python
- PyTorch
- Stable-Baselines3
- Gymnasium
- OpenCV
- NumPy
- Matplotlib
- ROS 2
- PX4 Autopilot
- Gazebo Harmonic

## Experimental Results

Selected experimental observations:

| Experiment | Result |
|---|---|
| Hybrid multi-row simulation | 11/11 waypoints |
| Supervisory assists in hybrid simulation | 144 |
| Six-row simulation demonstration | 99/99 waypoints |
| Field coverage | 83.75% (402/480 cells) |
| FarmPPO6 training progress | 149,504 / 3,000,000 steps |

**Important experimental distinctions:**

- The six-row demonstration used deterministic PX4 position-setpoint tracking, not learned PPO control.
- The FarmPPO6 training run was interrupted and did not complete its planned 3 million steps.
- Physical UAV flight has not been demonstrated.

## Visual Results

### UAV Visualization

![UAV Visualization](results/plots/UAV.png)

### Simulation Screenshot

![Simulation Screenshot](results/screenshots/Screenshot%202026-08-26%20230042.png)

Additional experimental results and implementation details are available in the `results/` and `docs/` directories.

## Installation

Clone the repository:

```bash
git clone https://github.com/code-with-bharat/UAV-Vision-PPO.git
cd UAV-Vision-PPO
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Linux:**
```bash
source .venv/bin/activate
```

**Windows:**
```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Testing

Run the available Python tests:

```bash
python -m pytest tests/
```

Additional ROS 2 and PX4 integration requirements may apply to simulation-specific components.

## Documentation

Technical documentation is available in the `docs/` directory:

- Algorithm architecture
- Algorithm usage notes
- Implementation status
- Experimental evidence reconciliation

## Project Status

This is an experimental research and development project. Some components are implemented and tested in simulation, while further reinforcement-learning development, integration, and validation remain ongoing.

**This project is not a production-ready or certified UAV flight-control system.**

---

**Author:** Bharat Kumar Choudhary

**GitHub:** [code-with-bharat](https://github.com/code-with-bharat)
