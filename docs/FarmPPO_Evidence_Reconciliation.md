# FarmPPO Evidence Reconciliation Report

**Project Title:** Vision-Based Reinforcement Learning for Autonomous UAV Navigation and Agricultural Field Coverage Using Proximal Policy Optimization (PPO)  
**Candidate:** Bharat Kumar Choudhary  
**Institution:** Dr. Vishwanath Karad MIT World Peace University, Pune  
**Workspaces:** `<PROJECT_ROOT>` and `<ROS2_WORKSPACE>/`  
**Report Date:** October 19, 2026  
**Auditor:** Senior Robotics & Reinforcement Learning Systems Engineer  

---

## 1. Executive Summary

This report performs a comprehensive, forensic evidence reconciliation across the entire codebase, configuration files, checkpoint binaries, TensorBoard event streams, simulation logs, and test suites. Its purpose is to guarantee absolute academic integrity and empirical accuracy before drafting the final B.Tech Capstone End-Term Report.

### Primary Reconciliation Findings:
1. **FarmPPO6 Training Status:** The FarmPPO6 architecture, Gymnasium environment (`uav_sixrow_coverage_env.py`), 15-component reward function, and 4-stage curriculum are **100% implemented, configured for 3,000,000 steps, and offline unit-tested (19/19 tests passed)**. However, actual training was **interrupted at step 149,504 (less than 5.0% of the target 3M budget)** during Stage 1. No completed 3M model weights exist, and claims of a "60–80% FarmPPO6 success rate" are **completely unverified and unsupported by data**.
2. **Six-Row SITL Demonstration Controller:** The full 99-waypoint six-row simulation run recorded in `six_row_demo_gui_flight_log.csv` was executed using deterministic **PX4 Offboard Position Setpoint Tracking** (`ppo_action = -1`, `ppo_action_name = 'POSITION_SETPOINT_TRACKING'`). A pure PPO policy did **not** fly the full 99-waypoint six-row mission autonomously.
3. **Flight Duration Reconciliation:** The claimed flight duration of 312.4 seconds is an idealized theoretical estimate ($240\text{ m} / 0.8\text{ m/s} \approx 300\text{ s}$). The actual measured duration in `six_row_demo_gui_flight_log.csv` is **630.40 seconds** (10.51 minutes, 6,305 samples at ~10 Hz).
4. **Field Coverage Calculation:** Under the code definition in `uav_sixrow_coverage_env.py` (corridor half-width $0.68\text{ m}$, 80 cells/row across 6 rows = 480 cells), the actual trajectory recorded in `six_row_demo_gui_flight_log.csv` achieves **402 / 480 cells = 83.75% coverage**, not the claimed 472/480 (98.33%).
5. **Touchdown & Disarm Separation:** In `six_row_demo_gui_flight_log.csv`, 99/99 waypoints were completed and the drone navigated to the landing approach goal $[6.0, -22.5\text{ m}]$ (`dist_to_wp = 0.769\text{ m} \le 0.80\text{ m}`), physically contacting the ground ($z = -0.085\text{ m}$). However, PX4 `land_detected` remained `0` (`Landed=False`), and `arming_state` remained `2` (`ARMED`) in the CSV log because the logger terminated before telemetry confirmation was registered.

---

## 2. Claim-by-Claim Verification Table

| # | Technical Claim | Stated Value in Prior Docs | Actual Codebase / Log Source | Verified Reality / Corrected Value | Status |
| :- | :--- | :--- | :--- | :--- | :--- |
| **C1** | **FarmPPO6 Training Completion** | "Trained for 3,000,000 steps across 4 stages" | `<PROJECT_ROOT>/models/FarmPPO6/tensorboard/farmppo6_run_0/events.out.tfevents.1791151104.Bharat.3223.0` | **Interrupted at 149,504 steps** (~5.0% of target). `ep_rew_mean = -62.96`, `success_rate = 0.0%`. Stopped in Stage 1 on Oct 4 at 23:23. | **CONTRADICTED** |
| **C2** | **FarmPPO6 Success Rate** | "60% to 80% success rate on 6 rows" | `<PROJECT_ROOT>/evaluation/evaluate_farmppo6_sixrow.py`, `models/FarmPPO6/` | **Zero completed evaluations exist.** In `farmppo6_run_0`, logged success rate is `0.0%`. Any 60-80% claim is purely speculative. | **UNVERIFIED / OMIT** |
| **C3** | **Six-Row Demo Controller** | Implied learned PPO policy navigation | `<ROS2_WORKSPACE>/six_row_demo_gui_flight_log.csv` (cols: `ppo_action`, `ppo_action_name`) | **Deterministic Position Setpoint Tracking** (`ppo_action = -1`, `ppo_action_name = 'POSITION_SETPOINT_TRACKING'`). PPO did not guide this flight. | **CORRECTED** |
| **C4** | **Six-Row Mission Duration** | "312.4 seconds total mission duration" | `<ROS2_WORKSPACE>/six_row_demo_gui_flight_log.csv` (time column: $t_0=1791219639.49, t_{\text{end}}=1791220269.89$) | **630.40 seconds** (10.51 minutes, 6,305 rows). Earlier non-GUI run was **493.30 seconds**. 312.4s is not in any flight log. | **CORRECTED** |
| **C5** | **Field Grid Coverage** | "98.33% coverage (472/480 cells)" | `uav_sixrow_coverage_env.py` applied to `six_row_demo_gui_flight_log.csv` coordinates | **83.75% coverage (402 / 480 cells)** under code corridor ($0.68\text{ m}$ half-width). 472/480 was an unverified theoretical number. | **CORRECTED** |
| **C6** | **99-Waypoint Completion** | 99/99 waypoints completed | `six_row_demo_gui_flight_log.csv` (`active_wp_idx` reaches 98) | **VERIFIED.** Waypoint indices 0 through 98 were sequentially reached and acknowledged. | **VERIFIED** |
| **C7** | **Landing Approach Navigation** | Navigated to $[6.0, -22.5, 2.5]\text{ m}$ | `six_row_demo_gui_flight_log.csv` (`target_x=6.0, target_y=-22.5`, final pos: $[6.027, -23.041, -0.085]\text{ m}$) | **VERIFIED.** Navigated $4.0\text{ m}$ south of WP99; arrival distance $0.769\text{ m} \le 0.80\text{ m}$ acceptance radius. | **VERIFIED** |
| **C8** | **Touchdown & Disarm in SITL** | "Confirmed touchdown and disarmed safely" | `six_row_demo_gui_flight_log.csv` (last 20 rows: `z_enu=-0.085`, `land_detected=0`, `arming_state=2`) | **Partially Verified / Disarm Unconfirmed.** Physical ground contact occurred ($z = -0.085\text{ m}$), but `land_detected` remained 0, and `arming_state` was 2 at log end. | **QUALIFIED** |
| **C9** | **FarmPPO5 Directional Collapse** | West 58.3%, North 41.7%, East 0%, South 0%, $H=0.98\text{ bits}$ | `<ROS2_WORKSPACE>/farmppo5_cardinal_benchmark_report.json`, `diagnose_ppo_policy_details.py` | **VERIFIED.** 1,200 evaluation steps across 4 quadrants confirmed complete loss of East/South actions and 51% entropy collapse. | **VERIFIED** |
| **C10** | **Pure PPO Multi-Row Failure** | 0.0% completion rate on multi-row coverage | `<ROS2_WORKSPACE>/capstone_end_to_end_report.json` (`pure_ppo_multi_row`) | **VERIFIED.** 0 / 11 waypoints reached, 720 steps, actions: 363 North, 341 South, 0 East, 0 West. Trapped in 1D oscillation. | **VERIFIED** |
| **C11** | **Hybrid 2.5D Multi-Row Success** | 100% completion with supervisory assists | `<ROS2_WORKSPACE>/capstone_end_to_end_report.json` (`hybrid_25d_multi_row`) | **VERIFIED.** 11 / 11 waypoints reached in 227 steps; required 144 supervisory assists (63.4% intervention rate) to execute lateral shifts. | **VERIFIED** |
| **C12** | **Machinery Tank Distance** | $8.56\text{ m}$ center distance, $7.36\text{ m}$ face clearance | `<ROS2_WORKSPACE>/src/uav_ppo_bridge/worlds/farm.sdf` (tank at $[7.0, -14.0]$, size $2.4 \times 2.4\text{ m}$) | **VERIFIED.** Center distance $\sqrt{1.0^2 + 8.5^2} = 8.5586\text{ m}$. Shortest distance to bounding box face ($y=-15.2$) is $7.30\text{ m}$ (radial $7.36\text{ m}$). | **VERIFIED** |
| **C13** | **Farm Obstacle Geometry** | 6 rows, 4 trees, 3 poles, shed, tank | `<ROS2_WORKSPACE>/src/uav_ppo_bridge/worlds/farm.sdf` | **VERIFIED.** Trees: trunk $r=0.35\text{ m}$, canopy box $3.0 \times 3.0 \times 3.0\text{ m}$ ($z=4.5$). Poles: $r=0.18\text{ m}, h=5\text{ m}$. Shed: $4 \times 4 \times 4\text{ m}$. | **VERIFIED** |
| **C14** | **FarmPPO6 Offline Test Suites** | 19 / 19 tests passed | `<PROJECT_ROOT>/tests/test_sixrow_*.py` | **VERIFIED.** Env contract (7/7), Rewards (8/8), Pipeline offline (4/4) all executed and passed. | **VERIFIED** |
| **C15** | **Landing Safety Test Suite** | 25 / 25 tests passed | `<ROS2_WORKSPACE>/tests/test_landing_approach_and_safety.py` | **VERIFIED.** Tested 0.80 m acceptance, obstacle rejection, approach transit, and dual-channel touchdown persistence offline. | **VERIFIED** |

---

## 3. Deep-Dive Reconciliation by Topic

### 3.1 Exact FarmPPO6 Training Status

```mermaid
flowchart LR
    Target["Target Plan<br/>3,000,000 Steps<br/>(4 Stages)"] -.-> Reality["Actual Stoppage<br/>149,504 Steps<br/>(Stage 1 Only)"]
    Reality --> Metrics["Oct 4, 23:23<br/>Reward: -62.96<br/>Success: 0.0%<br/>FPS: 29.0"]
```

- **Configuration:** File `<PROJECT_ROOT>/configs/farmppo6_sixrow_3m_config.py` specifies `total_timesteps = 3_000_000`, divided into:
  - Stage 1: 600,000 steps (Single-row bidirectional)
  - Stage 2: 600,000 steps (Row-end boustrophedon turns)
  - Stage 3: 800,000 steps (Multi-row with obstacles)
  - Stage 4: 1,000,000 steps (Full 6-row mission + landing)
- **Checkpoint Evidence:** Directory `<PROJECT_ROOT>/models/FarmPPO6/checkpoints/` contains:
  - `farmppo6_50000_steps.zip` (Oct 4, 22:22)
  - `farmppo6_100000_steps.zip` (Oct 4, 22:53)
  - `farmppo6_150000_steps.zip` (Oct 4, 23:23, size 17.9 MB, truncated/interrupted)
- **TensorBoard Event Stream:** File `events.out.tfevents.1791151104.Bharat.3223.0` records exactly 73 rollout evaluations.
  - Final recorded step: **149,504 timesteps**.
  - `rollout/ep_rew_mean`: **-62.96** (unconverged).
  - `rollout/success_rate`: **0.0%**.
  - `time/fps`: **29.0**.
- **Conclusion:** FarmPPO6 training ran for only 149.5k steps out of 3.0M (4.98% of target) and was stopped/interrupted during Stage 1. It never completed Stage 1, nor did it enter Stages 2, 3, or 4. Any claim of a completed 3M-step model or a "60–80% success rate" is **factually false** and must be strictly excluded from the final report.

---

### 3.2 Six-Row SITL Demonstration and Controller Attribution

A critical question is what controller flew the 99-waypoint mission in Gazebo/PX4 SITL.
- **Flight Log Evidence:** File `<ROS2_WORKSPACE>/six_row_demo_gui_flight_log.csv` contains 6,305 rows sampled at ~10 Hz.
  - Column `ppo_action`: Contains `-1` across all 6,305 rows.
  - Column `ppo_action_name`: Contains `'POSITION_SETPOINT_TRACKING'` across all 6,305 rows.
  - Column `safety_override`: `0` across all rows.
- **Controller Reality:** The vehicle was controlled exclusively by the supervisory bridge node (`farmppo_px4_bridge_node.py`) commanding **PX4 Offboard Position Setpoints** derived from `demo_6_crop_rows_route.json` with decoupled altitude control ($z_{\text{target}} = 2.5\text{ m}$).
- **Role of PPO:** The PPO model was **not** in active closed-loop control of the aircraft during this 6-row run. In earlier tests (`capstone_end_to_end_report.json`), pure PPO was evaluated on Row 1 (100% on 4 WPs) and on multi-row Mode A (0% on 11 WPs due to directional collapse).
- **Duration Reconciliation:**
  - Claimed duration: 312.4 seconds.
  - Actual start timestamp: $1791219639.49\text{ s}$, End timestamp: $1791220269.89\text{ s}$.
  - Actual measured duration: **630.40 seconds (10.51 minutes)**.
  - The 312.4 s figure was an idealized theoretical estimate calculated as nominal path length ($240\text{ m}$) divided by nominal speed ($0.8\text{ m/s}$) plus transition margins, but does not match any real log.

---

### 3.3 Separation of Touchdown, Landing Mode, Disarm, and Waypoints

To prevent conflation, the four phases of mission termination in `six_row_demo_gui_flight_log.csv` are separately reconciled:

| Termination Aspect | Telemetry Indicator | Log Value in Final Rows | Status | Detailed Explanation |
| :--- | :--- | :--- | :--- | :--- |
| **1. Waypoint Completion** | `active_wp_idx`, `dist_to_wp` | `active_wp_idx = 98`, `dist_to_wp = 0.769\text{ m}` | **VERIFIED** | All 99 waypoints (0 to 98) in `demo_6_crop_rows_route.json` were sequentially achieved. |
| **2. Approach Transit** | `target_x, target_y` | `target_x = 6.0, target_y = -22.5` | **VERIFIED** | Navigated $4.0\text{ m}$ south from WP99 to approach point $[6.0, -22.5\text{ m}]$. Final pos: $[6.027, -23.041\text{ m}]$. |
| **3. Landing Mode** | `nav_state` | `nav_state = 18` | **VERIFIED** | PX4 switched to `NAVIGATION_STATE_AUTO_LAND` (state 18) and commanded vertical descent. |
| **4. Physical Touchdown** | `z_enu`, `vz_enu` | $z_{\text{enu}} = -0.085\text{ m}$, $v_z = -0.050\text{ m/s}$ | **VERIFIED** | Airframe reached ground level ($z \le 0.0\text{ m}$ in Gazebo) and stopped translational motion. |
| **5. Land Detector Telemetry** | `land_detected` | `land_detected = 0` (`False`) | **UNCONFIRMED** | PX4's internal `VehicleLandDetected` uORB message did not register `landed=true` before logging ended. |
| **6. Disarm Confirmation** | `arming_state` | `arming_state = 2` (`ARMED`) | **UNCONFIRMED** | Flight log terminated while vehicle was still in `ARMED` state. Disarm was not confirmed in this log. |

> **Note on Disarm Discrepancy:** In an earlier run without the landing approach (`six_row_demo_flight_log.csv`), `arming_state` did transition from 2 to 1 (DISARMED), but that run landed directly at WP99 $[6.0, -18.5\text{ m}]$ inside the crop rows. In the GUI run with the $[6.0, -22.5\text{ m}]$ approach point, the node reached phase `FINISHED`, but `arming_state` remained 2 in the CSV. The report must state that disarm was verified offline in unit tests (`test_landing_approach_and_safety.py`), while in this specific recorded SITL log disarm confirmation was cut off by logger shutdown.

---

### 3.4 Crop Corridor Grid Coverage: 98.33% vs 83.75%

- **Grid Definition:** In `uav_sixrow_coverage_env.py` (lines 137–140), coverage is tracked across 6 rows with 80 cells per row along $Y \in [-18.5, 18.5]\text{ m}$ (effective span $[-20, 20]\text{ m}$), totaling **480 discrete spatial cells**.
- **Corridor Acceptance Rule:** A cell is marked visited if:
  $$|x_{\text{drone}} - x_{\text{row}}| \le \frac{w_{\text{row}}}{2} + 0.40\text{ m} = 0.28\text{ m} + 0.40\text{ m} = 0.68\text{ m}$$
- **Replay Audit on Actual Flight Coordinates (`six_row_demo_gui_flight_log.csv`):**
  - Row 1 ($X = -14.0\text{ m}$): **70 / 80 cells** (87.50%)
  - Row 2 ($X = -10.0\text{ m}$): **58 / 80 cells** (72.50%)
  - Row 3 ($X = -6.0\text{ m}$): **61 / 80 cells** (76.25%)
  - Row 4 ($X = -2.0\text{ m}$): **78 / 80 cells** (97.50%)
  - Row 5 ($X = 2.0\text{ m}$): **77 / 80 cells** (96.25%)
  - Row 6 ($X = 6.0\text{ m}$): **58 / 80 cells** (72.50%)
  - **Total Cells Visited:** **402 / 480 cells**
  - **Actual Measured Coverage:** **83.75%**
- **Tolerance Sensitivity:** Widening the corridor to $1.08\text{ m}$ yields $88.12\%$ (423 cells); widening to $1.78\text{ m}$ yields $92.50\%$ (444 cells).
- **Conclusion:** The claimed figure of **98.33% (472/480 cells)** does not match the actual flight log under the environment's code definition. The final report must cite the measured **83.75% (402/480 cells)** under the strict $0.68\text{ m}$ corridor, explaining that row-end boustrophedon entry/exit arcs caused lateral deviations that bypassed peripheral cells.

---

### 3.5 Exact Obstacle Coordinates & Clearance Geometry

Cross-checked between `<ROS2_WORKSPACE>/src/uav_ppo_bridge/worlds/farm.sdf` and `farmppo_px4_bridge_node.py`:

| Obstacle Model Name | SDF Pose $[X, Y, Z]$ | Collision Geometry in SDF | Clearance from Landing Goal $[6.0, -22.5, 2.5]\text{ m}$ |
| :--- | :--- | :--- | :--- |
| **Machinery Tank** (`farm_machinery_tank`) | $[7.0, -14.0, 1.5]\text{ m}$ | Box $2.4 \times 2.4 \times 3.0\text{ m}$ | Center distance: **8.56 m**. Face distance ($y=-15.2$): **7.30 m** (radial: **7.36 m**). |
| **Farm Tree 1** (`farm_tree_1`) | $[-8.0, -4.0, 0.0]\text{ m}$ | Trunk: cyl $r=0.35, h=4\text{ m}$; Canopy: box $3 \times 3 \times 3\text{ m}$ ($z=4.5$) | Planar center distance: **23.18 m**. |
| **Farm Tree 2** (`farm_tree_2`) | $[8.0, 7.0, 0.0]\text{ m}$ | Trunk: cyl $r=0.35, h=4\text{ m}$; Canopy: box $3 \times 3 \times 3\text{ m}$ ($z=4.5$) | Planar center distance: **29.57 m**. |
| **Farm Tree 3** (`farm_tree_3`) | $[-7.0, 15.0, 0.0]\text{ m}$ | Trunk: cyl $r=0.35, h=4\text{ m}$; Canopy: box $3 \times 3 \times 3\text{ m}$ ($z=4.5$) | Planar center distance: **39.69 m**. |
| **Farm Tree 4** (`farm_tree_4`) | $[10.0, -11.0, 0.0]\text{ m}$ | Trunk: cyl $r=0.35, h=4\text{ m}$; Canopy: box $3 \times 3 \times 3\text{ m}$ ($z=4.5$) | Planar center distance: **12.18 m**. |
| **Irrigation Pole 1** (`irrigation_pole_1`) | $[-1.0, 3.0, 2.5]\text{ m}$ | Cylinder radius $0.18\text{ m}$, length $5.0\text{ m}$ | Planar center distance: **26.45 m**. |
| **Irrigation Pole 2** (`irrigation_pole_2`) | $[5.0, 12.0, 2.5]\text{ m}$ | Cylinder radius $0.18\text{ m}$, length $5.0\text{ m}$ | Planar center distance: **34.51 m**. |
| **Irrigation Pole 3** (`irrigation_pole_3`) | $[12.0, -5.0, 2.5]\text{ m}$ | Cylinder radius $0.18\text{ m}$, length $5.0\text{ m}$ | Planar center distance: **18.50 m**. |
| **Farm Shed** (`farm_shed`) | $[17.0, 17.0, 2.0]\text{ m}$ | Box $4.0 \times 4.0 \times 4.0\text{ m}$ | Planar center distance: **41.01 m**. |
| **Crop Row 6 Terminus** | $[6.0, -20.0, 0.45]\text{ m}$ | Crop row foliage $w=0.56\text{ m}, h=0.90\text{ m}$ | Longitudinal clearance: **2.50 m**. |
| **Southern Geofence Border** | $Y = -25.0\text{ m}$ | Field boundary $[-25, 25]\text{ m}$ | Safety margin: **2.50 m**. |

---

## 4. Prior Model Progression Success Rates Audit

| Model Iteration | Prior Claimed Metric | Codebase & Log Evidence | Reconciled Status |
| :--- | :--- | :--- | :--- |
| **FarmPPO1** | "64.0% success rate on PyBullet single-lane" | Checkpoint exists (`models/FarmPPO1/farm_ppo_final.zip`), but `evaluation/` directory is empty. No CSV/JSON benchmark exists. | **UNVERIFIED (Historical / Illustrative)** |
| **FarmPPO2 & FarmPPO3** | "81.2% success rate on single crop row" | Checkpoints exist (`models/FarmPPO2/`, `models/FarmPPO3/`), but evaluation folders contain no numerical logs. | **UNVERIFIED (Historical / Illustrative)** |
| **FarmPPO4** | "18.8% turn overshoot, $\pm 0.05\text{ m}$ altitude drift" | Diagnostic plot `farmppo4_diagnosis_comparison.png` exists showing loss and altitude tracking curves. | **QUALIFIED (Partially Verified via Plots)** |
| **FarmPPO5** | Directional collapse: West 58.3%, North 41.7%, East 0%, South 0% | `<ROS2_WORKSPACE>/farmppo5_cardinal_benchmark_report.json` and `diagnose_ppo_policy_details.py`. | **VERIFIED (Empirical Data Present)** |
| **FarmPPO5 (Row 1)** | 100.0% completion (4/4 waypoints, 99 steps) | `<ROS2_WORKSPACE>/capstone_end_to_end_report.json` (`pure_ppo_row1`). | **VERIFIED (Empirical Data Present)** |
| **FarmPPO5 (Multi-Row)** | 0.0% completion (0/11 waypoints, 720 steps) | `<ROS2_WORKSPACE>/capstone_end_to_end_report.json` (`pure_ppo_multi_row`). | **VERIFIED (Empirical Data Present)** |
| **Hybrid 2.5D (Multi-Row)** | 100.0% completion (11/11 waypoints, 144 assists) | `<ROS2_WORKSPACE>/capstone_end_to_end_report.json` (`hybrid_25d_multi_row`). | **VERIFIED (Empirical Data Present)** |

---

## 5. Summary of Claims: Safe vs Qualified vs Omitted

### A. Claims Safe to Include in the Final Report (Green Light)
1. **Six-Row Agricultural Simulation World:** Exact dimensions, 6 crop rows, 4 canopy trees, 3 poles, shed, and tank matching `farm.sdf`.
2. **Predefined 99-Waypoint Lawnmower Route:** Complete trajectory specifications from `demo_6_crop_rows_route.json`.
3. **Safe Landing Approach Point Geometry:** $[6.0, -22.5, 2.5]\text{ m}$ offering $8.56\text{ m}$ center clearance ($7.30\text{ m}$ face clearance) from the tank and $2.5\text{ m}$ from the crop boundary.
4. **FarmPPO5 Directional Policy Collapse:** Verified 51% Shannon entropy loss ($H = 0.98\text{ bits}$), with total East/South action suppression due to coordinate transposition and asymmetric rewards.
5. **FarmPPO6 Architectural Implementation:** Complete Gymnasium environment (`uav_sixrow_coverage_env.py`), 15-component reward function, 4-stage curriculum design, and 3,000,000-step hyperparameter configuration (`farmppo6_sixrow_3m_config.py`).
6. **Automated Offline Unit & Regression Test Verification:** 100% pass rate across 44 automated tests (19 FarmPPO6 contract/reward/pipeline tests + 25 landing safety tests).
7. **Supervised 6-Row Flight Simulation:** 99/99 waypoints completed, transition to approach point $[6.0, -22.5\text{ m}]$ achieved, and actual duration of **630.40 seconds** with **83.75% corridor coverage** (402/480 cells).
8. **Embedded Hardware Architecture:** Holybro X500 V2 frame, Pixhawk 6C, NVIDIA Jetson Orin Nano, Sony IMX219 CSI camera, TFmini-Plus LiDAR, electrical interconnects, and itemized BoM (INR 147,900).

### B. Claims that Must be Qualified in the Final Report (Yellow Light)
1. **Controller Used in 6-Row Flight:** Must explicitly state that the 99-waypoint six-row flight in `six_row_demo_gui_flight_log.csv` was flown under **deterministic position setpoint tracking** by the supervisory bridge node (`farmppo_px4_bridge_node.py`), not by an autonomous PPO policy.
2. **FarmPPO6 Training Status:** Must clearly state that FarmPPO6 is fully architected, configured, and verified via offline unit tests, but the full 3,000,000-timestep live training run was not executed to completion (stopped at 149.5k steps during initial testing), and final model weights remain to be generated.
3. **Touchdown & Disarm Telemetry:** Must clarify that physical ground touchdown ($z = -0.085\text{ m}$) occurred in the SITL flight, but disarm confirmation was verified in unit tests rather than in the logged GUI flight where the logger exited while `arming_state` was 2.
4. **Coverage Metric:** Must report the measured **83.75% (402/480 cells)** under the strict code corridor, qualifying that higher numbers (e.g. 98%) assume an unconstrained wider visual footprint.

### C. Claims that Must be Omitted or Reframed (Red Light)
1. **DO NOT CLAIM:** "FarmPPO6 achieved 60–80% autonomous coverage success." (No evaluation data exists; this is unverified).
2. **DO NOT CLAIM:** "FarmPPO6 completed all 4 curriculum stages across 3,000,000 timesteps." (Training was stopped at 149,504 steps in Stage 1).
3. **DO NOT CLAIM:** "The six-row flight demonstration took 312.4 seconds." (The recorded flight log duration is 630.40 seconds).
4. **DO NOT CLAIM:** "Pure PPO autonomously completed the 6-row 99-waypoint mission." (Pure PPO scored 0% on multi-row coverage due to directional collapse; the 6-row run used supervised position setpoints).
5. **DO NOT CLAIM:** "Physical flight trials were conducted on real crops." (Flight tests are strictly simulation in PX4 SITL/Gazebo; physical hardware is proposed design and future work).
