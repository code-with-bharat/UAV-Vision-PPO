# Vision-Based Autonomous UAV Coverage Planning & PPO: Usage Guide & CLI Reference

**Project:** Vision-Based Autonomous UAV Navigation and Agricultural Field Coverage Using PPO  
**Capstone Deadline:** October 3, 2026  
**Workspace:** `<ROS2_WORKSPACE>/`  
**Dedicated Python Virtual Environment:** `<PYTHON_VENV>/bin/python3`  

---

## 1. Quick Start Execution

All modules are designed to run completely offline without Gazebo or PX4 simulator dependencies. Always execute commands using the project virtual environment `<PYTHON_VENV>/bin/python3` to avoid host `numpy` C-extension conflicts with OpenCV.

### 1.1 Run Full End-to-End Regression Test Suite
Executes all 11 unit and integration tests across perception, mode selection, path planning, obstacle avoidance, schema validation, and PPO closed-loop tracking:
```bash
<PYTHON_VENV>/bin/python3 <ROS2_WORKSPACE>/test_autonomous_coverage_pipeline.py
```
*Expected Output:* `Ran 11 tests in 2.3s ... OK`

### 1.2 Run Autonomous Mode Selector
Analyzes an overhead camera image and automatically selects Mode A (`auto_pattern`), Mode B (`automatic_zigzag`), or Case C (`uncertain`):
```bash
# Structured agricultural field -> Mode A (auto_pattern)
<PYTHON_VENV>/bin/python3 <ROS2_WORKSPACE>/automatic_mode_selector.py <ROS2_WORKSPACE>/farm_aerial.png
```

### 1.3 Run Autonomous Coverage Path Planner
Performs automatic environment analysis, generates obstacle-avoiding coverage waypoints, validates geofences, and exports standardized JSON routes and visualization plots:
```bash
<PYTHON_VENV>/bin/python3 <ROS2_WORKSPACE>/autonomous_coverage_planner.py <ROS2_WORKSPACE>/farm_aerial.png
```
*Generated Artifacts:*
* Route JSON: `<ROS2_WORKSPACE>/autonomous_coverage_route.json`
* Trajectory Diagram: `<ROS2_WORKSPACE>/autonomous_coverage_plot.png`

### 1.4 Run FarmPPO5 Vision-Based Navigation Benchmark
Evaluates the trained `FarmPPO5` model on canonical directions, closed-loop waypoint tracking, cross-texture invariance, and supervisory deadband assistance:
```bash
<PYTHON_VENV>/bin/python3 <ROS2_WORKSPACE>/evaluate_ppo_coverage.py
```
*Generated Artifacts:*
* Benchmark Report: `<ROS2_WORKSPACE>/ppo_coverage_evaluation_report.json`
* Comparative Plot: `<ROS2_WORKSPACE>/ppo_coverage_evaluation_plot.png`

---

## 2. Python API Reference

### 2.1 Autonomous Mode Selector API (`automatic_mode_selector.py`)

```python
from automatic_mode_selector import AutonomousModeSelector

# Initialize selector with optical camera parameters
selector = AutonomousModeSelector(
    altitude_m=50.0,
    fov_rad=1.050,
    confidence_threshold_mode_a=0.65,
    confidence_threshold_mode_b_max=0.40
)

# Evaluate from file path or in-memory numpy array
decision = selector.evaluate("<ROS2_WORKSPACE>/farm_aerial.png")

if decision["status"] == "SUCCESS":
    print(f"Selected Mode: {decision['selected_mode']}")
    print(f"Confidence: {decision['confidence']:.2f}")
    print(f"Reason: {decision['reason']}")
    if decision["selected_mode"] == "auto_pattern":
        pattern = decision["pattern_analysis"]
        print(f"Dominant Angle: {pattern['dominant_angle_deg']}°")
        print(f"Row Spacing: {pattern['spacing_m']} m")
else:
    print(f"Mode Selection Rejected: {decision['reason']}")
    print(f"Recommended Action: {decision['recommended_action']}")
```

### 2.2 Autonomous Coverage Planner API (`autonomous_coverage_planner.py`)

```python
from autonomous_coverage_planner import AutonomousCoveragePlanner

planner = AutonomousCoveragePlanner(
    altitude_m=50.0,
    fov_rad=1.050,
    default_flight_altitude_m=2.50,
    default_swath_width_m=4.0,
    default_overlap_pct=0.10,
    boundary_buffer_m=1.50,
    obstacle_safety_margin_m=0.80
)

# Plan coverage with optional custom boundary vertices
custom_polygon = [(-20.0, -15.0), (20.0, -15.0), (15.0, 15.0), (-18.0, 18.0)]

result = planner.plan_coverage(
    image_source="<ROS2_WORKSPACE>/farm_aerial.png",
    field_boundary=custom_polygon,
    output_json_path="<ROS2_WORKSPACE>/my_coverage_route.json",
    output_plot_path="<ROS2_WORKSPACE>/my_coverage_plot.png"
)

print(f"Planning Status: {result['status']}")
print(f"Generated {result['waypoints_count']} waypoints, Total length: {result['total_path_length_m']} m")
```

### 2.3 Generalized Route Adapter API (`generalized_route_adapter.py`)

```python
from generalized_route_adapter import GeneralizedRouteAdapter

adapter = GeneralizedRouteAdapter()

# Load and validate coverage route JSON
info = adapter.load_from_json("<ROS2_WORKSPACE>/my_coverage_route.json")
print(f"Route ID: {info['route_id']} | Valid: {info['status']}")

# Extract Farm ENU waypoints [X_east, Y_north, Z_up]
enu_wps = adapter.get_farm_waypoints()

# Transform to PX4 Local NED waypoints relative to drone spawn [-20.0, -20.0, 0.0]
ned_wps = adapter.get_px4_ned_waypoints(spawn_x_farm=-20.0, spawn_y_farm=-20.0)
print(f"PX4 Local NED WP 1: North={ned_wps[0, 0]}m, East={ned_wps[0, 1]}m, Down={ned_wps[0, 2]}m")
```

### 2.4 FarmPPO5 Policy Inference & Evaluation API (`evaluate_ppo_coverage.py`)

```python
import numpy as np
from evaluate_ppo_coverage import FarmPPOCoverageEvaluator

evaluator = FarmPPOCoverageEvaluator(
    model_path="<PROJECT_ROOT>/models/FarmPPO5/farm_ppo_final.zip"
)

# Query single step policy inference
# Input image: (128, 128, 3) uint8 RGB
# Relative goal: [dx, dy, dz] in meters
rel_goal = np.array([0.0, 5.0, 0.0], dtype=np.float32)
norm_goal = np.clip(rel_goal / 40.0, -1.0, 1.0)
obs = {
    "image": evaluator.visual_contexts["farm_camera"],
    "goal": norm_goal
}

action, _ = evaluator.model.predict(obs, deterministic=True)
action_idx = int(np.asarray(action).item())
print(f"Policy Action: {action_idx}")  # 2 corresponds to +Y North

# Simulate closed-loop row coverage
row_result = evaluator.simulate_northward_crop_row(visual_texture="farm_camera")
print(f"Row Coverage Completed: {row_result['completed']} in {row_result['total_steps']} steps")
```

---

## 3. Configuration & Parameter Reference

| Parameter | Default | Units | Description |
| :--- | :--- | :--- | :--- |
| `altitude_m` | `50.0` | meters | Altitude AGL of the overhead mapping camera. |
| `fov_rad` | `1.050` | radians | Horizontal field of view ($60.16^\circ$) of mapping sensor. |
| `flight_altitude_m` | `2.50` | meters | Cruise altitude of the coverage UAV during flight. |
| `swath_width_m` | `4.0` | meters | Effective ground swath width of the spraying/sensor payload. |
| `overlap_pct` | `0.10` | ratio $[0, 0.5]$ | Overlap fraction between consecutive coverage passes ($10\%$). |
| `boundary_buffer_m` | `1.50` | meters | Inward safety buffer from polygon boundaries to prevent overshoot. |
| `safety_margin_m` | `0.80` | meters | Minimum obstacle keepout inflation radius buffer. |
| `min_laplacian_var` | `20.0` | float | Minimum sharpness variance before triggering blur rejection. |
| `min_mean_intensity` | `20.0` | $[0, 255]$ | Minimum average brightness before triggering underexposure rejection. |
| `min_contrast_std` | `10.0` | float | Minimum intensity standard deviation before triggering contrast rejection. |
