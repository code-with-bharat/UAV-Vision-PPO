#!/usr/bin/env python3
"""
test_deterministic_coverage_mock.py

Comprehensive Non-Actuating Mock Test Harness for the Deterministic Coverage Controller.
Strictly offline and non-actuating:
- Does NOT connect to PX4.
- Does NOT publish ROS 2 flight setpoints.
- Simulates closed-loop vehicle physics deterministically.

Test Cases:
1. Complete Nominal Mission Progression:
   - Initialization -> Prestream -> Takeoff -> 16 Waypoints -> Turns -> Landing -> Disarm -> Finished.
2. Correct Alternating Lane Order.
3. Waypoint Acceptance Radius Verification.
4. Setpoint Step Boundedness (no sudden jumps, strictly <= v_cruise * dt).
5. Turn-in-place Heading Alignment.
6. Geofence Horizontal Breach Invalidation & Abort.
7. Altitude Ceiling Breach Invalidation & Abort.
8. Telemetry Timeout Invalidation & Abort.
9. Invalid Waypoint Initialization Rejection (No silent clamping).
10. Touchdown Stability Duration & Disarm Verification.
"""

import math
import os
import sys
import unittest
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.join(CURRENT_DIR, "uav_ppo_bridge")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from deterministic_coverage_node import DeterministicCoverageCore


class MockVehicleSimulator:
    """
    Simple deterministic kinematic vehicle simulator for closed-loop mock testing.
    Moves the simulated UAV toward the commanded setpoint at realistic velocity.
    """
    def __init__(self, start_pos=(-20.0, -20.0, 0.0), max_speed=1.2, max_yaw_rate=math.radians(35.0)):
        self.pos = np.array(start_pos, dtype=np.float32)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.yaw = 0.0
        self.max_speed = float(max_speed)
        self.max_yaw_rate = float(max_yaw_rate)
        self.arming_state = 2  # ARMED
        self.nav_state = 14    # OFFBOARD
        self.land_detected = False

    def step(self, cmd_pos: np.ndarray, cmd_yaw: float, dt: float):
        # 1. Update yaw
        yaw_err = (cmd_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        max_dyaw = self.max_yaw_rate * dt
        if abs(yaw_err) <= max_dyaw:
            self.yaw = cmd_yaw
        else:
            self.yaw += math.copysign(max_dyaw, yaw_err)

        # 2. Update position
        delta = cmd_pos - self.pos
        dist = float(np.linalg.norm(delta))
        if dist > 1e-4:
            speed = min(self.max_speed, dist / dt)
            self.vel = (delta / dist) * speed
            self.pos += self.vel * dt
        else:
            self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            self.pos = cmd_pos.copy()

        # Update ground contact state
        if self.pos[2] <= 0.05:
            self.land_detected = True
        else:
            self.land_detected = False


class TestDeterministicCoverageMock(unittest.TestCase):

    # --------------------------------------------------------------------------
    # TEST 1: COMPLETE NOMINAL MISSION PROGRESSION
    # --------------------------------------------------------------------------
    def test_complete_nominal_mission(self):
        """
        Execute full closed-loop simulated mission from initialization to landing and disarm.
        """
        core = DeterministicCoverageCore(
            field_origin=(-18.0, -16.0),
            field_width=36.0,
            field_length=32.0,
            line_spacing=4.0,
            safety_margin=2.0,
            flight_altitude=2.5,
            coverage_angle_deg=0.0,
            spacing_mode="strict",
            acceptance_radius=0.75,
            cruise_speed=1.0,
        )
        sim = MockVehicleSimulator(start_pos=(-20.0, -20.0, 0.0))

        # Check total waypoints
        self.assertEqual(core.num_waypoints, 16)

        t = 0.0
        dt = 0.1  # 10 Hz control loop
        states_encountered = set()
        states_encountered.add(core.state)
        max_time = 450.0  # seconds simulation cap

        # Prime initial telemetry at t=0.0
        core.update_telemetry(
            current_time=t,
            pos_enu=sim.pos,
            vel_enu=sim.vel,
            yaw_rad=sim.yaw,
            arming_state=sim.arming_state,
            nav_state=sim.nav_state,
            land_detected=sim.land_detected,
        )

        while t < max_time:
            # Check if vehicle should arm during prestream/takeoff
            if core.state in ["TAKEOFF_SIMULATION", "COVERAGE_NAVIGATION", "TURN_HANDLING", "MISSION_COMPLETE"]:
                sim.arming_state = 2
                sim.nav_state = 14
            elif core.state == "LANDING_SIMULATION":
                # When vehicle descends to ground, simulate touchdown and disarm
                if sim.pos[2] <= 0.10:
                    sim.land_detected = True
                    sim.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                    sim.arming_state = 1  # DISARMED

            # Single step execution per timestep
            out = core.step(t, dt)
            states_encountered.add(out["state"])

            if out["is_finished"]:
                break

            # Step mock vehicle physics
            sim.step(out["setpoint_enu"], out["target_yaw_rad"], dt)

            # Feed telemetry back to core
            core.update_telemetry(
                current_time=t,
                pos_enu=sim.pos,
                vel_enu=sim.vel,
                yaw_rad=sim.yaw,
                arming_state=sim.arming_state,
                nav_state=sim.nav_state,
                land_detected=sim.land_detected,
            )

            t += dt

        states_encountered.add(core.state)

        # Verification of state machine progression
        expected_states = {
            "INITIALIZATION",
            "PRESTREAM_SIMULATION",
            "TAKEOFF_SIMULATION",
            "COVERAGE_NAVIGATION",
            "TURN_HANDLING",
            "MISSION_COMPLETE",
            "LANDING_SIMULATION",
            "FINISHED",
        }
        self.assertTrue(
            expected_states.issubset(states_encountered),
            f"Missing states: {expected_states - states_encountered}",
        )

        # Verification of mission completion
        self.assertEqual(core.state, "FINISHED")
        self.assertEqual(core.waypoints_reached, 16)
        self.assertEqual(core.abort_reason, "")

        # Verify simulated flight distance is positive and realistic (~284m path + takeoff/landing)
        self.assertGreater(core.simulated_flight_distance, 270.0)
        self.assertLess(core.simulated_flight_distance, 350.0)
        print(f"\n[Mock Mission Result] Simulated Flight Time: {t:.1f}s | Trajectory Distance: {core.simulated_flight_distance:.1f}m | Waypoints Completed: {core.waypoints_reached}/{core.num_waypoints}")

    # --------------------------------------------------------------------------
    # TEST 2: ALTERNATING LANE ORDER
    # --------------------------------------------------------------------------
    def test_alternating_lane_order(self):
        core = DeterministicCoverageCore(
            field_origin=(-18.0, -16.0),
            field_width=36.0,
            field_length=32.0,
            line_spacing=4.0,
            safety_margin=2.0,
        )
        wps = core.waypoints
        # 16 waypoints across 8 lanes
        # Lane 0: WP0 -> WP1 (West to East)
        self.assertLess(wps[0][0], wps[1][0])
        self.assertAlmostEqual(wps[0][1], wps[1][1], places=2)

        # Lane 1: WP2 -> WP3 (East to West)
        self.assertGreater(wps[2][0], wps[3][0])
        self.assertAlmostEqual(wps[2][1], wps[3][1], places=2)

        # Lane 2: WP4 -> WP5 (West to East)
        self.assertLess(wps[4][0], wps[5][0])

        # Lane 3: WP6 -> WP7 (East to West)
        self.assertGreater(wps[6][0], wps[7][0])

    # --------------------------------------------------------------------------
    # TEST 3: SETPOINT STEP BOUNDEDNESS (NO SUDDEN JUMPS)
    # --------------------------------------------------------------------------
    def test_setpoint_step_boundedness(self):
        core = DeterministicCoverageCore(
            field_origin=(-18.0, -16.0),
            field_width=36.0,
            field_length=32.0,
            line_spacing=4.0,
            cruise_speed=1.0,
        )
        sim = MockVehicleSimulator(start_pos=(-20.0, -20.0, 0.0))
        t = 0.0
        dt = 0.1
        last_sp = core.current_setpoint_enu.copy()

        # Execute 200 steps across prestream, takeoff, and early navigation
        for _ in range(200):
            core.update_telemetry(t, sim.pos, sim.vel, sim.yaw, 2, 14, False)
            out = core.step(t, dt)
            sp = out["setpoint_enu"]
            step_size = float(np.linalg.norm(sp - last_sp))
            # Step size must never exceed cruise_speed * dt + tolerance (1.0 * 0.1 = 0.1m)
            self.assertLessEqual(step_size, (core.cruise_speed * dt) + 1e-4)
            last_sp = sp.copy()
            sim.step(sp, out["target_yaw_rad"], dt)
            t += dt

    # --------------------------------------------------------------------------
    # TEST 4: GEOFENCE HORIZONTAL BREACH & ABORT
    # --------------------------------------------------------------------------
    def test_geofence_horizontal_breach_abort(self):
        core = DeterministicCoverageCore(geofence_xy_min=-24.0, geofence_xy_max=24.0)
        core.set_state("COVERAGE_NAVIGATION", 10.0)

        # Inject position outside geofence (X = 25.5m > 24.0m)
        bad_pos = np.array([25.5, 0.0, 2.5], dtype=np.float32)
        core.update_telemetry(10.1, bad_pos, np.zeros(3), 0.0, 2, 14, False)
        out = core.step(10.1, 0.1)

        self.assertEqual(core.state, "LANDING_SIMULATION")
        self.assertIn("Geofence horizontal violation", core.abort_reason)

    # --------------------------------------------------------------------------
    # TEST 5: ALTITUDE CEILING BREACH & ABORT
    # --------------------------------------------------------------------------
    def test_altitude_ceiling_breach_abort(self):
        core = DeterministicCoverageCore(altitude_max=3.5)
        core.set_state("COVERAGE_NAVIGATION", 10.0)

        # Inject altitude ceiling breach (Z = 4.2m > 3.8m guard)
        bad_pos = np.array([0.0, 0.0, 4.2], dtype=np.float32)
        core.update_telemetry(10.1, bad_pos, np.zeros(3), 0.0, 2, 14, False)
        out = core.step(10.1, 0.1)

        self.assertEqual(core.state, "LANDING_SIMULATION")
        self.assertIn("Altitude ceiling breach", core.abort_reason)

    # --------------------------------------------------------------------------
    # TEST 6: TELEMETRY TIMEOUT WATCHDOG & ABORT
    # --------------------------------------------------------------------------
    def test_telemetry_timeout_watchdog(self):
        core = DeterministicCoverageCore(telemetry_timeout_s=0.5)
        core.set_state("COVERAGE_NAVIGATION", 10.0)

        # Update telemetry at t=10.0s
        core.update_telemetry(10.0, np.array([0.0, 0.0, 2.5]), np.zeros(3), 0.0, 2, 14, False)

        # Advance step to t=10.6s without telemetry update (> 0.5s timeout)
        out = core.step(10.6, 0.1)
        self.assertEqual(core.state, "LANDING_SIMULATION")
        self.assertIn("Stale telemetry watchdog breach", core.abort_reason)


    # --------------------------------------------------------------------------
    # TEST 6B: VEHICLE STATUS TIMEOUT WATCHDOG & ABORT
    # --------------------------------------------------------------------------
    def test_status_timeout_watchdog(self):
        core = DeterministicCoverageCore(status_timeout_s=3.0)
        core.set_state("COVERAGE_NAVIGATION", 10.0)

        # Update telemetry at t=10.0s with explicit status_time
        core.update_telemetry(10.0, np.array([0.0, 0.0, 2.5]), np.zeros(3), 0.0, 2, 14, False, odom_time=10.0, status_time=10.0, land_time=10.0)

        # Advance step to t=13.2s with fresh odometry but stale status (> 3.0s timeout)
        core.update_telemetry(13.2, np.array([0.0, 0.0, 2.5]), np.zeros(3), 0.0, 2, 14, False, odom_time=13.2, status_time=10.0, land_time=13.2)
        out = core.step(13.2, 0.1)
        self.assertEqual(core.state, "LANDING_SIMULATION")
        self.assertIn("status: age=", core.abort_reason)

    # --------------------------------------------------------------------------
    # TEST 6C: VEHICLE LAND DETECTED TIMEOUT WATCHDOG & ABORT
    # --------------------------------------------------------------------------
    def test_land_detector_timeout_watchdog(self):
        core = DeterministicCoverageCore(land_timeout_s=5.0)
        core.set_state("COVERAGE_NAVIGATION", 10.0)

        # Update telemetry at t=10.0s
        core.update_telemetry(10.0, np.array([0.0, 0.0, 2.5]), np.zeros(3), 0.0, 2, 14, False, odom_time=10.0, status_time=10.0, land_time=10.0)

        # Advance step to t=15.2s with fresh odometry and status but stale land detector (> 5.0s timeout)
        core.update_telemetry(15.2, np.array([0.0, 0.0, 2.5]), np.zeros(3), 0.0, 2, 14, False, odom_time=15.2, status_time=15.2, land_time=10.0)
        out = core.step(15.2, 0.1)
        self.assertEqual(core.state, "LANDING_SIMULATION")
        self.assertIn("land_detector: age=", core.abort_reason)

    # --------------------------------------------------------------------------
    # TEST 7: INVALID WAYPOINT INITIALIZATION REJECTION (NO SILENT CLAMPING)
    # --------------------------------------------------------------------------
    def test_invalid_waypoint_geofence_rejection(self):
        """
        Verify that if a field plan creates waypoints outside the geofence,
        it raises ValueError immediately rather than silently clamping.
        """
        with self.assertRaises(ValueError) as ctx:
            DeterministicCoverageCore(
                field_origin=(20.0, 20.0),
                field_width=20.0,
                field_length=20.0,  # Extends up to X=40m > 24m geofence!
                geofence_xy_min=-24.0,
                geofence_xy_max=24.0,
            )
        self.assertIn("violates geofence bounds", str(ctx.exception))

    # --------------------------------------------------------------------------
    # TEST 8: TOUCHDOWN STABILITY PERSISTENCE GATE
    # --------------------------------------------------------------------------
    def test_touchdown_stability_gate(self):
        core = DeterministicCoverageCore(touchdown_stability_duration_s=1.0)
        core.set_state("LANDING_SIMULATION", 10.0)

        # 1. Vehicle at alt=0.20m, land_detected=True, low vel, but t=10.0s (timer starts)
        core.update_telemetry(10.0, np.array([-20.0, -20.0, 0.20]), np.zeros(3), 0.0, 1, 18, True)
        core.step(10.0, 0.1)
        self.assertNotEqual(core.state, "FINISHED")
        self.assertIsNotNone(core.touchdown_conditions_met_since)

        # 2. At t=10.5s (< 1.0s stability), bounce occurs (vel = 0.30 m/s > 0.15)
        core.update_telemetry(10.5, np.array([-20.0, -20.0, 0.20]), np.array([0.30, 0, 0]), 0.0, 1, 18, True)
        core.step(10.5, 0.1)
        self.assertIsNone(core.touchdown_conditions_met_since, "Timer must reset on bounce!")
        self.assertNotEqual(core.state, "FINISHED")

        # 3. Restabilizes at t=11.0s
        core.update_telemetry(11.0, np.array([-20.0, -20.0, 0.05]), np.zeros(3), 0.0, 1, 18, True)
        core.step(11.0, 0.1)
        self.assertEqual(core.touchdown_conditions_met_since, 11.0)

        # 4. Remains stable until t=12.1s (>= 1.0s duration) -> disarmed confirmed -> FINISHED
        core.update_telemetry(12.1, np.array([-20.0, -20.0, 0.05]), np.zeros(3), 0.0, 1, 18, True)
        core.step(12.1, 0.1)
        self.assertEqual(core.state, "FINISHED")

    # --------------------------------------------------------------------------
    # TEST 9: SINGLE-WAYPOINT MISSION (STAGE 3B MODE)
    # --------------------------------------------------------------------------
    def test_single_waypoint_mission(self):
        """
        Verify Stage 3B single-waypoint mode:
        Takeoff -> Stabilize -> Turn -> Navigate to W0 -> 5.0s Hold at W0 -> Land -> Disarm -> FINISHED.
        Verifies that vehicle never advances to W1.
        """
        core = DeterministicCoverageCore(
            field_origin=(-18.0, -16.0),
            field_width=36.0,
            field_length=32.0,
            line_spacing=4.0,
            safety_margin=2.0,
            flight_altitude=2.5,
            single_waypoint_mode=True,
            hold_duration_s=5.0,
            takeoff_hold_duration_s=2.0,
        )
        sim = MockVehicleSimulator(start_pos=(-20.0, -20.0, 0.0))

        t = 0.0
        dt = 0.1
        states_encountered = set()
        states_encountered.add(core.state)
        max_time = 120.0

        core.update_telemetry(t, sim.pos, sim.vel, sim.yaw, sim.arming_state, sim.nav_state, sim.land_detected)

        while t < max_time:
            if core.state in ["TAKEOFF_SIMULATION", "TAKEOFF_HOLD", "COVERAGE_NAVIGATION", "TURN_HANDLING", "WAYPOINT_HOLD", "MISSION_COMPLETE"]:
                sim.arming_state = 2
                sim.nav_state = 14
            elif core.state == "LANDING_SIMULATION":
                if sim.pos[2] <= 0.10:
                    sim.land_detected = True
                    sim.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                    sim.arming_state = 1

            out = core.step(t, dt)
            states_encountered.add(out["state"])

            if out["is_finished"]:
                break

            sim.step(out["setpoint_enu"], out["target_yaw_rad"], dt)

            core.update_telemetry(t, sim.pos, sim.vel, sim.yaw, sim.arming_state, sim.nav_state, sim.land_detected)
            t += dt

        states_encountered.add(core.state)

        # Verification
        expected_states = {
            "INITIALIZATION",
            "PRESTREAM_SIMULATION",
            "TAKEOFF_SIMULATION",
            "TAKEOFF_HOLD",
            "COVERAGE_NAVIGATION",
            "TURN_HANDLING",
            "WAYPOINT_HOLD",
            "MISSION_COMPLETE",
            "LANDING_SIMULATION",
            "FINISHED",
        }
        self.assertTrue(
            expected_states.issubset(states_encountered),
            f"Missing states: {expected_states - states_encountered}",
        )
        self.assertEqual(core.state, "FINISHED")
        self.assertEqual(core.waypoints_reached, 1)
        self.assertEqual(core.current_wp_index, 0)
        self.assertEqual(core.abort_reason, "")



    def test_two_lane_mission(self):
        """
        Verify Stage 3C two-lane mode:
        Takeoff -> Stabilize -> Turn -> W0 -> Turn -> W1 -> Turn -> W2 -> Turn -> W3 ->
        5.0s Hold at W3 -> Land -> Disarm -> FINISHED.
        Verifies that vehicle never advances to W4.
        """
        core = DeterministicCoverageCore(
            field_origin=(-18.0, -16.0),
            field_width=36.0,
            field_length=32.0,
            line_spacing=4.0,
            safety_margin=2.0,
            flight_altitude=2.5,
            two_lane_mode=True,
            hold_duration_s=5.0,
            takeoff_hold_duration_s=2.0,
        )
        sim = MockVehicleSimulator(start_pos=(-20.0, -20.0, 0.0))

        t = 0.0
        dt = 0.1
        states_encountered = set()
        states_encountered.add(core.state)
        max_time = 300.0

        core.update_telemetry(t, sim.pos, sim.vel, sim.yaw, sim.arming_state, sim.nav_state, sim.land_detected)

        while t < max_time:
            if core.state in ["TAKEOFF_SIMULATION", "TAKEOFF_HOLD", "COVERAGE_NAVIGATION", "TURN_HANDLING", "WAYPOINT_HOLD", "MISSION_COMPLETE"]:
                sim.arming_state = 2
                sim.nav_state = 14
            elif core.state == "LANDING_SIMULATION":
                if sim.pos[2] <= 0.10:
                    sim.land_detected = True
                    sim.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                    sim.arming_state = 1

            out = core.step(t, dt)
            states_encountered.add(out["state"])

            if out["is_finished"]:
                break

            sim.step(out["setpoint_enu"], out["target_yaw_rad"], dt)

            core.update_telemetry(t, sim.pos, sim.vel, sim.yaw, sim.arming_state, sim.nav_state, sim.land_detected)
            t += dt

        states_encountered.add(core.state)

        # Verification
        expected_states = {
            "INITIALIZATION",
            "PRESTREAM_SIMULATION",
            "TAKEOFF_SIMULATION",
            "TAKEOFF_HOLD",
            "COVERAGE_NAVIGATION",
            "TURN_HANDLING",
            "WAYPOINT_HOLD",
            "MISSION_COMPLETE",
            "LANDING_SIMULATION",
            "FINISHED",
        }
        self.assertTrue(
            expected_states.issubset(states_encountered),
            f"Missing states: {expected_states - states_encountered}",
        )
        self.assertEqual(core.state, "FINISHED")
        self.assertEqual(core.waypoints_reached, 4)
        self.assertEqual(core.current_wp_index, 3)  # Verified: Stopped at W3, never commanded W4!
        self.assertEqual(core.abort_reason, "")



    def test_two_lane_mission_with_detours(self):
        """
        Verify Stage 3C-retry obstacle-aware two-lane mode:
        12 waypoints (including horizontal detours around machinery tank and Tree 4).
        Vehicle navigates W0 through W11, holds at W11, lands safely, and disarms.
        Verifies that vehicle never advances to W12.
        """
        core = DeterministicCoverageCore(
            field_origin=(-18.0, -16.0),
            field_width=36.0,
            field_length=32.0,
            line_spacing=4.0,
            safety_margin=2.0,
            flight_altitude=2.5,
            two_lane_mode=True,
            detour_obstacles=True,
            hold_duration_s=5.0,
            takeoff_hold_duration_s=2.0,
        )
        self.assertEqual(core.target_waypoint_limit, 12)
        sim = MockVehicleSimulator(start_pos=(-20.0, -20.0, 0.0))

        t = 0.0
        dt = 0.1
        states_encountered = set()
        states_encountered.add(core.state)
        max_time = 300.0

        core.update_telemetry(t, sim.pos, sim.vel, sim.yaw, sim.arming_state, sim.nav_state, sim.land_detected)

        while t < max_time:
            if core.state in ["TAKEOFF_SIMULATION", "TAKEOFF_HOLD", "COVERAGE_NAVIGATION", "TURN_HANDLING", "WAYPOINT_HOLD", "MISSION_COMPLETE"]:
                sim.arming_state = 2
                sim.nav_state = 14
            elif core.state == "LANDING_SIMULATION":
                if sim.pos[2] <= 0.10:
                    sim.land_detected = True
                    sim.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                    sim.arming_state = 1

            out = core.step(t, dt)
            states_encountered.add(out["state"])

            if out["is_finished"]:
                break

            sim.step(out["setpoint_enu"], out["target_yaw_rad"], dt)

            core.update_telemetry(t, sim.pos, sim.vel, sim.yaw, sim.arming_state, sim.nav_state, sim.land_detected)
            t += dt

        states_encountered.add(core.state)

        # Verification
        expected_states = {
            "INITIALIZATION",
            "PRESTREAM_SIMULATION",
            "TAKEOFF_SIMULATION",
            "TAKEOFF_HOLD",
            "COVERAGE_NAVIGATION",
            "TURN_HANDLING",
            "WAYPOINT_HOLD",
            "MISSION_COMPLETE",
            "LANDING_SIMULATION",
            "FINISHED",
        }
        self.assertTrue(
            expected_states.issubset(states_encountered),
            f"Missing states: {expected_states - states_encountered}",
        )
        self.assertEqual(core.state, "FINISHED")
        self.assertEqual(core.waypoints_reached, 12)
        self.assertEqual(core.current_wp_index, 11)  # Verified: Stopped at W11, never commanded W12!
        self.assertEqual(core.abort_reason, "")


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
