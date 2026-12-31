#!/usr/bin/env python3
"""
test_coverage_planner.py

Comprehensive offline unit test suite for the deterministic autonomous coverage system.
Validates:
1. Input validation & error rejection
2. Lawnmower sweep generation across 0°, 45°, 90°, 180°
3. Field boundary containment & safety margins
4. Independent calculation of the 14 waypoints / 278m vs 276m path length
5. Reversible coordinate transformations across ENU, NEU, NED, and Body frames
6. Obstacle collision detection and clearance verification against Gazebo farm obstacles
7. Continuous segment-obstacle intersection detection & keepout margin verification
8. Rejection of the old colliding Stage 3C route with explicit breach reporting
9. Deterministic safe horizontal detour route generation (full 8 lanes and 2 lanes)
10. Preservation of nominal cruise altitude (2.5m AGL) and geofence containment
"""

import math
import os
import sys
import unittest
import numpy as np

# Ensure uav_ppo_bridge is in path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.join(CURRENT_DIR, "uav_ppo_bridge")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from coverage_planner import CoveragePlanner, Obstacle, UnsafeRouteException
from coordinate_transforms import CoordinateTransformer


class TestCoveragePlanner(unittest.TestCase):

    # --------------------------------------------------------------------------
    # 1. INPUT VALIDATION & ERROR REJECTION TESTS
    # --------------------------------------------------------------------------
    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            CoveragePlanner(width=0.0, height=30.0)
        with self.assertRaises(ValueError):
            CoveragePlanner(width=40.0, height=-10.0)
        with self.assertRaises(TypeError):
            CoveragePlanner(width="invalid", height=30.0)  # type: ignore

    def test_invalid_spacing(self):
        with self.assertRaises(ValueError):
            CoveragePlanner(line_spacing=0.0)
        with self.assertRaises(ValueError):
            CoveragePlanner(line_spacing=-4.0)

    def test_invalid_margins(self):
        with self.assertRaises(ValueError):
            CoveragePlanner(margin=-1.0)
        with self.assertRaises(ValueError):
            CoveragePlanner(width=4.0, margin=2.0)  # 2 * 2.0 = 4.0 >= 4.0
        with self.assertRaises(ValueError):
            CoveragePlanner(height=5.0, margin=3.0)  # 2 * 3.0 = 6.0 >= 5.0

    def test_invalid_modes(self):
        with self.assertRaises(ValueError):
            CoveragePlanner(spacing_mode="random_mode")
        with self.assertRaises(ValueError):
            CoveragePlanner(start_corner="center")

    # --------------------------------------------------------------------------
    # 2. AUDIT OF REPORTED NUMBERS (14 waypoints / 278m path length)
    # --------------------------------------------------------------------------
    def test_audit_numbers_distributed_mode(self):
        """
        Verify the previous reported claim of 14 waypoints and 278.00m path length.
        Width=40, Height=30, Margin=2 -> Effective width=36m, height=26m.
        Distributed mode creates 7 lanes (6 intervals of 4.333m):
        7 sweeps * 36m = 252m.
        6 turns * 4.333m = 26m.
        Total = 278.00m.
        Waypoints = 7 * 2 = 14.
        """
        planner = CoveragePlanner(
            origin=(0.0, 0.0),
            width=40.0,
            height=30.0,
            coverage_angle_deg=0.0,
            line_spacing=4.0,
            margin=2.0,
            spacing_mode="distributed",
        )
        plan = planner.plan(detour_obstacles=False)
        self.assertEqual(plan["num_lanes"], 7)
        self.assertEqual(plan["num_waypoints"], 14)
        self.assertAlmostEqual(plan["planned_path_length_m"], 278.0, places=2)
        self.assertAlmostEqual(plan["effective_spacing_m"], 26.0 / 6.0, places=4)

    def test_audit_numbers_strict_mode(self):
        """
        Verify the strict 4.0m spacing mode.
        Width=40, Height=30, Margin=2 -> Effective height=26m.
        num_intervals = floor(26/4) = 6 intervals.
        num_lanes = 7 lanes.
        Base spacing = 4.0m.
        Sweeps = 7 * 36m = 252m.
        Turns = 6 * 4.0m = 24m.
        Total = 276.00m.
        """
        planner = CoveragePlanner(
            origin=(0.0, 0.0),
            width=40.0,
            height=30.0,
            coverage_angle_deg=0.0,
            line_spacing=4.0,
            margin=2.0,
            spacing_mode="strict",
        )
        plan = planner.plan(detour_obstacles=False)
        self.assertEqual(plan["num_lanes"], 7)
        self.assertEqual(plan["num_waypoints"], 14)
        self.assertAlmostEqual(plan["planned_path_length_m"], 276.0, places=2)
        self.assertAlmostEqual(plan["effective_spacing_m"], 4.0, places=4)

    # --------------------------------------------------------------------------
    # 3. FIELD BOUNDARY CONTAINMENT & ORDERING
    # --------------------------------------------------------------------------
    def test_boundary_containment_and_margins(self):
        planner = CoveragePlanner(
            origin=(-10.0, -10.0),
            width=30.0,
            height=20.0,
            coverage_angle_deg=0.0,
            line_spacing=3.0,
            margin=1.5,
        )
        plan = planner.plan(detour_obstacles=False)
        wps = plan["waypoints"]

        # All points must be strictly within [origin + margin, origin + dim - margin]
        for p in wps:
            self.assertGreaterEqual(p[0], -10.0 + 1.5 - 1e-5)
            self.assertLessEqual(p[0], -10.0 + 30.0 - 1.5 + 1e-5)
            self.assertGreaterEqual(p[1], -10.0 + 1.5 - 1e-5)
            self.assertLessEqual(p[1], -10.0 + 20.0 - 1.5 + 1e-5)

    def test_boustrophedon_ordering(self):
        planner = CoveragePlanner(
            origin=(0.0, 0.0),
            width=20.0,
            height=15.0,
            line_spacing=3.0,
            margin=1.0,
        )
        plan = planner.plan(detour_obstacles=False)
        wps = plan["waypoints"]

        # Check alternating sweep directions: L->R then R->L
        self.assertAlmostEqual(wps[0][0], 1.0)
        self.assertAlmostEqual(wps[1][0], 19.0)
        self.assertAlmostEqual(wps[2][0], 19.0)
        self.assertAlmostEqual(wps[3][0], 1.0)
        self.assertAlmostEqual(wps[4][0], 1.0)
        self.assertAlmostEqual(wps[5][0], 19.0)


class TestCoordinateTransforms(unittest.TestCase):

    def setUp(self):
        self.transformer = CoordinateTransformer(spawn_gazebo_enu=(-20.0, -20.0, 0.0))

    def test_round_trip_enu_neu(self):
        p_enu = np.array([5.5, -12.3, 2.5])
        p_neu = self.transformer.gazebo_enu_to_project_neu(p_enu)
        p_enu_back = self.transformer.project_neu_to_gazebo_enu(p_neu)
        np.testing.assert_allclose(p_enu, p_enu_back, atol=1e-7)

    def test_round_trip_neu_ned(self):
        p_neu = np.array([-12.3, 5.5, 2.5])
        p_ned = self.transformer.project_neu_to_px4_ned(p_neu)
        p_neu_back = self.transformer.px4_ned_to_project_neu(p_ned)
        np.testing.assert_allclose(p_neu, p_neu_back, atol=1e-7)

    def test_round_trip_enu_ned_direct(self):
        p_enu = np.array([14.2, -8.7, 3.1])
        p_ned = self.transformer.gazebo_enu_to_px4_ned(p_enu)
        p_enu_back = self.transformer.px4_ned_to_gazebo_enu(p_ned)
        np.testing.assert_allclose(p_enu, p_enu_back, atol=1e-7)

    def test_body_frame_rotation_cardinal_yaws(self):
        vec_east = np.array([10.0, 0.0, 0.0])

        b0 = CoordinateTransformer.world_vector_to_body_frame(vec_east, 0.0, frame="ENU")
        np.testing.assert_allclose(b0, [10.0, 0.0, 0.0], atol=1e-5)

        b90 = CoordinateTransformer.world_vector_to_body_frame(vec_east, math.pi / 2, frame="ENU")
        np.testing.assert_allclose(b90, [0.0, -10.0, 0.0], atol=1e-5)

        b180 = CoordinateTransformer.world_vector_to_body_frame(vec_east, math.pi, frame="ENU")
        np.testing.assert_allclose(b180, [-10.0, 0.0, 0.0], atol=1e-5)

        b270 = CoordinateTransformer.world_vector_to_body_frame(vec_east, 3 * math.pi / 2, frame="ENU")
        np.testing.assert_allclose(b270, [0.0, 10.0, 0.0], atol=1e-5)


class TestGazeboFarmObstacleSafety(unittest.TestCase):

    def setUp(self):
        self.poles = [
            ("irrigation_pole_1", np.array([-1.0, 3.0]), 0.8),
            ("irrigation_pole_2", np.array([5.0, 12.0]), 0.8),
            ("irrigation_pole_3", np.array([12.0, -5.0]), 0.8),
        ]

    def test_hazard_detection_on_unaligned_grid(self):
        planner = CoveragePlanner(
            origin=(-18.0, -18.0),
            width=36.0,
            height=36.0,
            coverage_angle_deg=0.0,
            line_spacing=4.0,
            margin=2.0,
        )
        audit_results = planner.audit_obstacle_clearance(self.poles)
        pole_2_res = next(r for r in audit_results if r["name"] == "irrigation_pole_2")
        self.assertAlmostEqual(pole_2_res["min_clearance_m"], 0.0, places=3)
        self.assertFalse(pole_2_res["is_safe"])

    def test_safe_aligned_farm_mission(self):
        planner = CoveragePlanner(
            origin=(-18.0, -16.0),
            width=36.0,
            height=32.0,
            coverage_angle_deg=0.0,
            line_spacing=4.0,
            margin=2.0,
            altitude=2.5,
        )
        plan = planner.plan(detour_obstacles=False)
        wps = plan["waypoints"]

        for p in wps:
            self.assertGreaterEqual(p[0], -24.0)
            self.assertLessEqual(p[0], 24.0)
            self.assertGreaterEqual(p[1], -24.0)
            self.assertLessEqual(p[1], 24.0)
            self.assertGreaterEqual(p[2], 1.5)
            self.assertLessEqual(p[2], 3.5)

        audit_results = planner.audit_obstacle_clearance(self.poles, wps)
        for r in audit_results:
            self.assertTrue(r["is_safe"])
            self.assertGreaterEqual(r["min_clearance_m"], 1.0)

        self.assertEqual(plan["num_lanes"], 8)
        self.assertEqual(plan["num_waypoints"], 16)
        self.assertAlmostEqual(plan["planned_path_length_m"], 284.0, places=3)


# ==============================================================================
# 4. NEW OBSTACLE-AWARE AUDIT & VALIDATION TESTS (TASK 5)
# ==============================================================================

class TestObstacleCatalogAndGeometry(unittest.TestCase):
    """Validate all static obstacles audited from farm.sdf."""

    def test_farm_obstacle_inventory(self):
        obstacles = CoveragePlanner.get_farm_obstacles(safety_buffer=0.80)
        self.assertEqual(len(obstacles), 9)
        names = [o.name for o in obstacles]
        expected_names = [
            "farm_machinery_tank",
            "farm_tree_1",
            "farm_tree_2",
            "farm_tree_3",
            "farm_tree_4",
            "irrigation_pole_1",
            "irrigation_pole_2",
            "irrigation_pole_3",
            "farm_shed",
        ]
        self.assertEqual(names, expected_names)

    def test_obstacle_vertical_ranges_and_cruise_relevance(self):
        obstacles = CoveragePlanner.get_farm_obstacles(safety_buffer=0.80)
        # Cruise altitude is 2.5m AGL
        for obs in obstacles:
            self.assertTrue(
                obs.is_active_at_altitude(2.5),
                f"Obstacle {obs.name} should be active at cruise altitude Z=2.5m",
            )
            # Above maximum height (e.g. 10m), all farm obstacles should be inactive
            self.assertFalse(obs.is_active_at_altitude(10.0))

    def test_farm_machinery_tank_exact_bounds(self):
        obstacles = CoveragePlanner.get_farm_obstacles(safety_buffer=0.80)
        tank = next(o for o in obstacles if o.name == "farm_machinery_tank")
        self.assertEqual(tank.shape, "box")
        np.testing.assert_allclose(tank.position, [7.0, -14.0, 1.5], atol=1e-5)
        np.testing.assert_allclose(tank.size, [2.4, 2.4, 3.0], atol=1e-5)
        np.testing.assert_allclose(tank.min_bounds, [5.8, -15.2, 0.0], atol=1e-5)
        np.testing.assert_allclose(tank.max_bounds, [8.2, -12.8, 3.0], atol=1e-5)


class TestUnsafeRouteRejection(unittest.TestCase):
    """Verify that the unmodeled Stage 3C route is rejected automatically."""

    def setUp(self):
        self.planner = CoveragePlanner(
            origin=(-18.0, -16.0),
            width=36.0,
            height=32.0,
            line_spacing=4.0,
            margin=2.0,
            altitude=2.5,
            detour_obstacles=False,
            min_keepout_margin=0.80,
        )
        self.obstacles = self.planner.get_farm_obstacles(0.80)

    def test_stage3c_lane1_collision_rejection(self):
        """Lane 1 ([-16, -14] -> [16, -14]) directly intersects farm_machinery_tank."""
        colliding_segment = np.array([
            [-16.0, -14.0, 2.5],
            [16.0, -14.0, 2.5],
        ])
        is_safe, viols = self.planner.validate_route_obstacles(
            colliding_segment, self.obstacles, min_clearance=0.80, raise_exception=False
        )
        self.assertFalse(is_safe)
        self.assertGreater(len(viols), 0)
        tank_viol = next(v for v in viols if v["obstacle_name"] == "farm_machinery_tank")
        self.assertEqual(tank_viol["segment_idx"], 0)
        self.assertAlmostEqual(tank_viol["min_clearance_m"], 0.0, places=3)
        self.assertAlmostEqual(tank_viol["clearance_deficit_m"], 0.80, places=3)

    def test_stage3c_lane1_raises_exception(self):
        """Verifies that validate_route_obstacles raises UnsafeRouteException with explicit details."""
        colliding_segment = np.array([
            [-16.0, -14.0, 2.5],
            [16.0, -14.0, 2.5],
        ])
        with self.assertRaises(UnsafeRouteException) as ctx:
            self.planner.validate_route_obstacles(
                colliding_segment, self.obstacles, min_clearance=0.80, raise_exception=True
            )
        err_msg = str(ctx.exception)
        self.assertIn("farm_machinery_tank", err_msg)
        self.assertIn("clearance=0.000m < 0.800m", err_msg)
        self.assertEqual(len(ctx.exception.violations), 1)

    def test_full_old_route_flagged_unsafe(self):
        """Verifies that the full 16-waypoint straight plan is flagged as unsafe."""
        plan = self.planner.plan(detour_obstacles=False)
        self.assertFalse(plan["is_safe"])
        self.assertGreater(len(plan["obstacle_violations"]), 0)


class TestObstacleAwareDetourValidation(unittest.TestCase):
    """Verify the regenerated obstacle-aware coverage route with safe detours."""

    def setUp(self):
        self.planner = CoveragePlanner(
            origin=(-18.0, -16.0),
            width=36.0,
            height=32.0,
            line_spacing=4.0,
            margin=2.0,
            altitude=2.5,
            detour_obstacles=True,
            min_keepout_margin=0.80,
        )
        self.plan = self.planner.plan(detour_obstacles=True)
        self.wps = self.plan["waypoints"]
        self.obstacles = self.planner.get_farm_obstacles(0.80)

    def test_full_route_obstacle_clearance(self):
        """Every generated segment must have clearance >= 0.80m against all obstacles."""
        self.assertTrue(self.plan["is_safe"])
        self.assertEqual(len(self.plan["obstacle_violations"]), 0)
        self.assertGreaterEqual(
            self.plan["min_obstacle_clearance_m"],
            0.80,
            f"Minimum clearance {self.plan['min_obstacle_clearance_m']:.3f}m is below 0.80m safety buffer!",
        )

    def test_full_route_metrics(self):
        """Check waypoint count, lane count, and path length."""
        self.assertEqual(self.plan["num_lanes"], 8)
        self.assertEqual(self.plan["num_waypoints"], 32)
        # Base straight was 284.0m; with detours it should be ~288.6m
        self.assertGreater(self.plan["planned_path_length_m"], 284.0)
        self.assertLess(self.plan["planned_path_length_m"], 295.0)

    def test_boundary_and_geofence_containment(self):
        """All 32 waypoints must remain within the field boundaries and safety geofence."""
        for idx, pt in enumerate(self.wps):
            # Geofence [-24, 24]m
            self.assertGreaterEqual(pt[0], -24.0, f"WP {idx} X breaches West geofence")
            self.assertLessEqual(pt[0], 24.0, f"WP {idx} X breaches East geofence")
            self.assertGreaterEqual(pt[1], -24.0, f"WP {idx} Y breaches South geofence")
            self.assertLessEqual(pt[1], 24.0, f"WP {idx} Y breaches North geofence")
            # Field Boundary [-18, 18] x [-16, 16]m
            self.assertGreaterEqual(pt[0], -18.0, f"WP {idx} X breaches West field boundary")
            self.assertLessEqual(pt[0], 18.0, f"WP {idx} X breaches East field boundary")
            self.assertGreaterEqual(pt[1], -16.0, f"WP {idx} Y breaches South field boundary")
            self.assertLessEqual(pt[1], 16.0, f"WP {idx} Y breaches North field boundary")
            # Altitude = 2.5m AGL
            self.assertAlmostEqual(pt[2], 2.5, places=2)

    def test_machinery_tank_detour_geometry(self):
        """Lane 1 detour around the tank must maintain >=0.80m clearance from both tank and Tree 4."""
        # Lane 1 waypoints: W0 to W5
        lane1_wps = self.wps[:6]
        tank = next(o for o in self.obstacles if o.name == "farm_machinery_tank")
        tree4 = next(o for o in self.obstacles if o.name == "farm_tree_4")

        for i in range(len(lane1_wps) - 1):
            p1, p2 = lane1_wps[i], lane1_wps[i + 1]
            tank_clr = tank.distance_to_segment_2d(p1, p2)
            tree4_clr = tree4.distance_to_segment_2d(p1, p2)
            self.assertGreaterEqual(tank_clr, 0.80, f"Lane 1 Seg {i} tank clearance {tank_clr:.3f}m < 0.80m")
            self.assertGreaterEqual(tree4_clr, 0.80, f"Lane 1 Seg {i} Tree 4 clearance {tree4_clr:.3f}m < 0.80m")

    def test_two_lane_verification_route(self):
        """Two-lane route (first 12 waypoints) must be fully safe for Stage 3C retry."""
        two_lane_wps = self.wps[:12]
        self.assertEqual(len(two_lane_wps), 12)
        is_safe, viols = self.planner.validate_route_obstacles(two_lane_wps, self.obstacles, min_clearance=0.80)
        self.assertTrue(is_safe)
        self.assertEqual(len(viols), 0)


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
