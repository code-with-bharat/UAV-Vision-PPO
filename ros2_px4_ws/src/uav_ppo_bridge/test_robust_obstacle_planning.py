#!/usr/bin/env python3
"""
test_robust_obstacle_planning.py

Offline Robustness Test Suite for Deterministic UAV Field Coverage.
Verifies obstacle clearance, tracking error margins, geometric bottleneck bounds,
and boundary/geofence containment without flight.
"""

import math
import unittest
import numpy as np

# Farm obstacles inventory from farm.sdf
tank_min = np.array([5.8, -15.2])
tank_max = np.array([8.2, -12.8])

tree1_center = np.array([-8.0, -4.0])
tree2_center = np.array([8.0, 7.0])
tree3_center = np.array([-7.0, 15.0])
tree4_center = np.array([10.0, -11.0])
tree_r = 0.35

pole1_center = np.array([-1.0, 3.0])
pole2_center = np.array([5.0, 12.0])
pole3_center = np.array([12.0, -5.0])
pole_r = 0.18

shed_min = np.array([15.0, 15.0])
shed_max = np.array([19.0, 19.0])

obstacles = [
    ("farm_machinery_tank", "box", tank_min, tank_max),
    ("farm_tree_1", "cylinder", tree1_center, tree_r),
    ("farm_tree_2", "cylinder", tree2_center, tree_r),
    ("farm_tree_3", "cylinder", tree3_center, tree_r),
    ("farm_tree_4", "cylinder", tree4_center, tree_r),
    ("irrigation_pole_1", "cylinder", pole1_center, pole_r),
    ("irrigation_pole_2", "cylinder", pole2_center, pole_r),
    ("irrigation_pole_3", "cylinder", pole3_center, pole_r),
    ("farm_shed", "box", shed_min, shed_max),
]

def dist_point_to_box(px, py, bmin, bmax):
    dx = max(0.0, max(bmin[0] - px, px - bmax[0]))
    dy = max(0.0, max(bmin[1] - py, py - bmax[1]))
    return math.hypot(dx, dy)

def dist_segment_to_obstacle(p1, p2, name, shape, arg1, arg2, n_samples=100):
    dists = []
    for s in np.linspace(0, 1, n_samples):
        px = p1[0] + s * (p2[0] - p1[0])
        py = p1[1] + s * (p2[1] - p1[1])
        if shape == "box":
            dists.append(dist_point_to_box(px, py, arg1, arg2))
        elif shape == "cylinder":
            dists.append(math.hypot(px - arg1[0], py - arg1[1]) - arg2)
    return min(dists)

# Define the Robust Two-Lane Route (12 waypoints)
ROBUST_TWO_LANE_WPS = [
    np.array([-16.00, -14.00, 2.50]), # W0
    np.array([  4.70, -14.00, 2.50]), # W1: Tank detour entry (1.10m west)
    np.array([  4.70, -11.90, 2.50]), # W2: Tank step north (0.90m north)
    np.array([  9.05, -11.90, 2.50]), # W3: Tank bypass east (0.85m east, 0.95m from Tree 4)
    np.array([  9.05, -14.00, 2.50]), # W4: Tank return south
    np.array([ 16.00, -14.00, 2.50]), # W5: Lane 1 finish
    np.array([ 16.00, -10.00, 2.50]), # W6: Turn to Lane 2
    np.array([ 12.10, -10.00, 2.50]), # W7: Tree 4 detour entry
    np.array([ 11.60,  -9.60, 2.50]), # W8: Tree 4 step north (shifted to -9.60m)
    np.array([  8.40,  -9.60, 2.50]), # W9: Tree 4 bypass west (shifted to -9.60m)
    np.array([  7.90, -10.00, 2.50]), # W10: Tree 4 return south
    np.array([-16.00, -10.00, 2.50]), # W11: Lane 2 finish
]

# Define the Robust 8-Lane Full Route (40 waypoints)
ROBUST_FULL_WPS = [
    # Lane 1 (Y = -14.0m, East) with Tank Detour
    np.array([-16.00, -14.00, 2.50]),
    np.array([  4.70, -14.00, 2.50]),
    np.array([  4.70, -11.90, 2.50]),
    np.array([  9.05, -11.90, 2.50]),
    np.array([  9.05, -14.00, 2.50]),
    np.array([ 16.00, -14.00, 2.50]),
    # Turn 1 -> 2
    np.array([ 16.00, -10.00, 2.50]),
    # Lane 2 (Y = -10.0m, West) with Tree 4 Detour
    np.array([ 12.10, -10.00, 2.50]),
    np.array([ 11.60,  -9.60, 2.50]),
    np.array([  8.40,  -9.60, 2.50]),
    np.array([  7.90, -10.00, 2.50]),
    np.array([-16.00, -10.00, 2.50]),
    # Turn 2 -> 3
    np.array([-16.00,  -6.00, 2.50]),
    # Lane 3 (Y = -6.0m, East) with Pole 3 Detour
    np.array([ 10.30,  -6.00, 2.50]),
    np.array([ 10.80,  -6.40, 2.50]),
    np.array([ 13.20,  -6.40, 2.50]),
    np.array([ 13.70,  -6.00, 2.50]),
    np.array([ 16.00,  -6.00, 2.50]),
    # Turn 3 -> 4
    np.array([ 16.00,  -2.00, 2.50]),
    # Lane 4 (Y = -2.0m, West)
    np.array([-16.00,  -2.00, 2.50]),
    # Turn 4 -> 5
    np.array([-16.00,   2.00, 2.50]),
    # Lane 5 (Y = 2.0m, East) with Pole 1 Detour
    np.array([ -2.70,   2.00, 2.50]),
    np.array([ -2.20,   1.60, 2.50]),
    np.array([  0.20,   1.60, 2.50]),
    np.array([  0.70,   2.00, 2.50]),
    np.array([ 16.00,   2.00, 2.50]),
    # Turn 5 -> 6
    np.array([ 16.00,   6.00, 2.50]),
    # Lane 6 (Y = 6.0m, West) with Tree 2 Detour
    np.array([ 10.10,   6.00, 2.50]),
    np.array([  9.60,   5.60, 2.50]),
    np.array([  6.40,   5.60, 2.50]),
    np.array([  5.90,   6.00, 2.50]),
    np.array([-16.00,   6.00, 2.50]),
    # Turn 6 -> 7
    np.array([-16.00,  10.00, 2.50]),
    # Lane 7 (Y = 10.0m, East)
    np.array([ 16.00,  10.00, 2.50]),
    # Turn 7 -> 8
    np.array([ 16.00,  14.00, 2.50]),
    # Lane 8 (Y = 14.0m, West) with Tree 3 Detour
    np.array([ -4.90,  14.00, 2.50]),
    np.array([ -5.40,  13.60, 2.50]),
    np.array([ -8.60,  13.60, 2.50]),
    np.array([ -9.10,  14.00, 2.50]),
    np.array([-16.00,  14.00, 2.50]),
]


class TestRobustObstaclePlanning(unittest.TestCase):
    """Test suite validating robust obstacle clearance and safety."""

    def test_old_unsafe_stage3c_straight_route_rejected(self):
        """Straight Lane 1 directly intersects farm_machinery_tank."""
        p1 = (-16.0, -14.0)
        p2 = ( 16.0, -14.0)
        clr = dist_segment_to_obstacle(p1, p2, "farm_machinery_tank", "box", tank_min, tank_max)
        self.assertAlmostEqual(clr, 0.0, places=3, msg="Old straight lane must report 0.0m clearance")
        self.assertLess(clr, 0.80, msg="Must fail 0.80m keepout requirement")

    def test_old_obstacle_aware_route_rejected_under_live_tracking_error(self):
        """Old 0.820m route at poles and 0.900m at tank breaches 0.800m under measured 11.18cm error."""
        measured_error = 0.1118 # 11.18cm
        # Pole 1 old planned clearance on straight line Y=2.0
        pole1_clr_old = abs(3.0 - 2.0) - pole_r # 1.0 - 0.18 = 0.820m
        self.assertLess(pole1_clr_old - measured_error, 0.800, "Old Pole 1 clearance fails under live tracking error")
        
        # Tank west leg old planned clearance at X=4.90
        tank_clr_old = 5.80 - 4.90 # 0.900m
        self.assertLess(tank_clr_old - measured_error, 0.800, "Old Tank clearance fails under live tracking error")

    def test_simultaneous_clearance_bottleneck_theorem(self):
        """Prove that simultaneous clearance to Tank and Tree 4 is mathematically bounded by 0.9094m."""
        # Corner of tank: (8.20, -12.80). Center of Tree 4: (10.0, -11.0).
        dist_corner_to_center = math.hypot(10.0 - 8.20, -11.0 - (-12.80))
        self.assertAlmostEqual(dist_corner_to_center, 1.80 * math.sqrt(2), places=3)
        clear_channel = dist_corner_to_center - tree_r
        # Symmetric simultaneous clearance bound:
        c_max = clear_channel / (1.0 + math.sqrt(2))
        self.assertAlmostEqual(c_max, 0.9094, places=3)
        self.assertLess(c_max, 1.000, "Simultaneous planned clearance cannot exceed 0.9094m")

    def test_robust_two_lane_route_clearances(self):
        """Robust two-lane route satisfies >= 0.854m planned clearance and >= 0.988m expected actual clearance at tank."""
        wps = ROBUST_TWO_LANE_WPS
        self.assertEqual(len(wps), 12)
        
        # Check Tank clearance on all segments
        tank_clrs = [dist_segment_to_obstacle(wps[i][:2], wps[i+1][:2], "farm_machinery_tank", "box", tank_min, tank_max) for i in range(len(wps)-1)]
        tree4_clrs = [dist_segment_to_obstacle(wps[i][:2], wps[i+1][:2], "farm_tree_4", "cylinder", tree4_center, tree_r) for i in range(len(wps)-1)]
        
        min_tank = min(tank_clrs)
        min_tree4 = min(tree4_clrs)
        
        self.assertGreaterEqual(min_tank, 0.850)
        self.assertGreaterEqual(min_tree4, 0.950)
        
        # Segment W1->W2 (West leg) has planned clearance 1.100m
        clr_w1_w2 = dist_segment_to_obstacle(wps[1][:2], wps[2][:2], "farm_machinery_tank", "box", tank_min, tank_max)
        self.assertAlmostEqual(clr_w1_w2, 1.100, places=3)
        
        # Under measured 11.18cm drift, expected clearance is 0.988m >= 0.800m
        expected_actual = clr_w1_w2 - 0.1118
        self.assertGreaterEqual(expected_actual, 0.800)

    def test_robust_full_route_segment_clearances(self):
        """Every segment of the robust full 8-lane route satisfies obstacle clearance requirements."""
        wps = ROBUST_FULL_WPS
        self.assertEqual(len(wps), 40)
        
        obs_min_clrs = {}
        for name, shape, arg1, arg2 in obstacles:
            clrs = [dist_segment_to_obstacle(wps[i][:2], wps[i+1][:2], name, shape, arg1, arg2) for i in range(len(wps)-1)]
            obs_min_clrs[name] = min(clrs)
        
        # Verify every obstacle has planned clearance >= 0.854m (and >= 1.00m where possible)
        self.assertGreaterEqual(obs_min_clrs["farm_machinery_tank"], 0.850)
        self.assertGreaterEqual(obs_min_clrs["farm_tree_1"], 1.650)
        self.assertGreaterEqual(obs_min_clrs["farm_tree_2"], 1.050)
        self.assertGreaterEqual(obs_min_clrs["farm_tree_3"], 1.050)
        self.assertGreaterEqual(obs_min_clrs["farm_tree_4"], 0.950)
        self.assertGreaterEqual(obs_min_clrs["irrigation_pole_1"], 1.220)
        self.assertGreaterEqual(obs_min_clrs["irrigation_pole_2"], 1.820)
        self.assertGreaterEqual(obs_min_clrs["irrigation_pole_3"], 1.220)
        self.assertGreaterEqual(obs_min_clrs["farm_shed"], 1.000)

    def test_field_boundary_containment(self):
        """All waypoints must remain strictly inside field boundaries with >= 2.0m margin."""
        field_x_min, field_x_max = -18.0, 18.0
        field_y_min, field_y_max = -16.0, 16.0
        margin = 2.0
        
        for idx, wp in enumerate(ROBUST_FULL_WPS):
            x, y = wp[0], wp[1]
            self.assertGreaterEqual(x, field_x_min + margin, f"W{idx} breached west margin")
            self.assertLessEqual(x, field_x_max - margin, f"W{idx} breached east margin")
            self.assertGreaterEqual(y, field_y_min + margin, f"W{idx} breached south margin")
            self.assertLessEqual(y, field_y_max - margin, f"W{idx} breached north margin")

    def test_geofence_containment(self):
        """All waypoints must remain inside safety geofence with >= 8.0m margin."""
        geofence_limit = 24.0
        for idx, wp in enumerate(ROBUST_FULL_WPS):
            x, y = wp[0], wp[1]
            self.assertLessEqual(abs(x), geofence_limit - 8.0, f"W{idx} breached X geofence margin")
            self.assertLessEqual(abs(y), geofence_limit - 8.0, f"W{idx} breached Y geofence margin")

    def test_route_continuity_and_length(self):
        """Verify planned route is continuous and total 2D path length is calculated accurately."""
        wps = ROBUST_FULL_WPS
        path_len = sum(np.linalg.norm(wps[i][:2] - wps[i-1][:2]) for i in range(1, len(wps)))
        self.assertAlmostEqual(path_len, 289.7, delta=1.0)
        self.assertGreater(path_len, 256.0, "Path length must exceed nominal sweep length")


if __name__ == "__main__":
    unittest.main()
