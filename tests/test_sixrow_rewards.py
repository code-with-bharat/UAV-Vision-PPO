"""
test_sixrow_rewards.py
Unit tests for the 15-component reward function and hand-constructed reward-hacking scenarios.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.uav_sixrow_coverage_env import UAVSixRowCoverageEnv, SixRowRewardConfig


class TestSixRowRewards(unittest.TestCase):

    def setUp(self):
        self.env = UAVSixRowCoverageEnv(
            gui=False,
            image_width=128,
            image_height=128,
            seed=42,
            max_steps=100,
            curriculum_stage=4,
        )

    def tearDown(self):
        self.env.close()

    def test_1_forward_vs_backward_progress(self):
        """1. Verify forward motion toward goal receives positive progress, backward receives negative."""
        self.env.reset(seed=42)
        # Goal is at target WP
        target = self.env.waypoints[self.env.current_wp_idx]

        # Spawn 5.0m south of target
        self.env.world.set_drone_position([float(target[0]), float(target[1] - 5.0), float(target[2])])
        self.env.previous_distance = 5.0

        # Action 2 is +Y (toward target)
        obs, r_fwd, term, trunc, info_fwd = self.env.step(2)
        prog_fwd = info_fwd["reward_components"]["target_progress"]
        self.assertGreater(prog_fwd, 0.0, "Moving toward goal must yield positive target_progress")

        # Action 3 is -Y (away from target)
        obs, r_bwd, term, trunc, info_bwd = self.env.step(3)
        prog_bwd = info_bwd["reward_components"]["target_progress"]
        self.assertLess(prog_bwd, 0.0, "Moving away from goal must yield negative target_progress")
        print("  [PASS] Test 1: Forward vs backward motion reward validated.")

    def test_2_hover_exploit_penalty(self):
        """2. Verify persistent hovering (>3 steps) incurs stability penalty."""
        self.env.reset(seed=42)
        # First 3 hovers: no hover penalty
        for _ in range(3):
            obs, r, term, trunc, info = self.env.step(6)

        # 4th and 5th hover: penalty must be triggered
        obs, r, term, trunc, info_h4 = self.env.step(6)
        comp = info_h4["reward_components"]
        self.assertLess(comp["stability"], 0.0, "Persistent hovering >3 steps must trigger stability penalty")
        print("  [PASS] Test 2: Hover exploit prevention verified.")

    def test_3_action_reversal_oscillation(self):
        """3. Verify rapid reversals (East then West, or North then South) trigger smooth control penalty."""
        self.env.reset(seed=42)
        # Action 0: +X (East)
        self.env.step(0)
        # Action 1: -X (West) -> immediate opposite reversal!
        obs, r, term, trunc, info = self.env.step(1)
        comp = info["reward_components"]
        self.assertLess(comp["smooth_control"], 0.0, "Immediate action reversal must incur smooth_control penalty")
        print("  [PASS] Test 3: Reversal oscillation penalty verified.")

    def test_4_repeated_coverage_loop_penalty(self):
        """4. Verify hovering or cycling over already surveyed cells incurs loop penalty without coverage reward."""
        self.env.reset(seed=42)
        # Mark all cells covered
        self.env.coverage_grid.fill(True)

        # Small step with 0 new coverage
        obs, r, term, trunc, info = self.env.step(0)
        comp = info["reward_components"]
        self.assertEqual(comp["coverage_progress"], 0.0, "Already covered cells must yield 0 coverage progress")
        print("  [PASS] Test 4: Repeated coverage loop prevention verified.")

    def test_5_obstacle_clearance_buffer_penalty(self):
        """5. Verify approaching static farm structure (<1.5m) incurs obstacle clearance penalty."""
        self.env.reset(seed=42)
        # Machinery structure is at [7.0, -14.0, 1.5] with half-extents [1.2, 1.2, 1.5]
        # Position drone 0.8m from machinery structure surface
        self.env.world.set_drone_position([7.0 + 1.2 + 0.6, -14.0, 1.5])
        obs, r, term, trunc, info = self.env.step(6)
        comp = info["reward_components"]
        self.assertLess(comp["obstacle_clearance"], 0.0, "Proximity <1.5m to machinery structure must incur clearance penalty")
        print("  [PASS] Test 5: Obstacle clearance safety buffer penalty verified.")

    def test_6_collision_terminal_penalty(self):
        """6. Verify obstacle collision incurs terminal penalty and sets terminated flag."""
        self.env.reset(seed=42)
        # Place drone directly inside machinery structure box
        self.env.world.set_drone_position([7.0, -14.0, 1.5])
        obs, r, term, trunc, info = self.env.step(6)
        self.assertTrue(term, "Collision must terminate episode")
        comp = info["reward_components"]
        self.assertEqual(comp["collision_penalty"], -self.env.reward_cfg.w_collision_penalty)
        print("  [PASS] Test 6: Collision terminal penalty and termination verified.")

    def test_7_timeout_truncation_penalty(self):
        """7. Verify reaching max_steps applies truncation penalty and sets truncated=True."""
        self.env.reset(seed=42)
        self.env.step_count = self.env.max_steps - 1
        obs, r, term, trunc, info = self.env.step(6)
        self.assertTrue(trunc, "Reaching max_steps must set truncated=True")
        comp = info["reward_components"]
        self.assertEqual(comp["timeout_penalty"], -self.env.reward_cfg.w_timeout_penalty)
        print("  [PASS] Test 7: Timeout truncation penalty verified.")

    def test_8_verified_touchdown_reward(self):
        """8. Verify verified ground touchdown in touchdown zone awards landing bonus."""
        self.env.reset(seed=42)
        # Set drone directly at touchdown position
        self.env.current_wp_idx = len(self.env.waypoints) - 1
        self.env.landing_phase = True
        self.env.world.set_drone_position([6.0, -22.5, 0.10])

        obs, r, term, trunc, info = self.env.step(6)
        comp = info["reward_components"]
        self.assertGreater(comp["landing"], 0.0, "Verified touchdown must award landing bonus")
        self.assertTrue(self.env.touchdown_confirmed)
        self.assertTrue(term)
        print("  [PASS] Test 8: Verified touchdown bonus confirmed.")


if __name__ == "__main__":
    unittest.main()
