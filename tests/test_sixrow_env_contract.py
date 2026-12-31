"""
test_sixrow_env_contract.py
Offline unit tests verifying the Gymnasium environment reset/step contract,
observation/action spaces, data types, deterministic seeding, and coverage tracking.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.uav_sixrow_coverage_env import UAVSixRowCoverageEnv, SixRowRewardConfig


class TestSixRowEnvContract(unittest.TestCase):

    def setUp(self):
        self.env = UAVSixRowCoverageEnv(
            gui=False,
            image_width=128,
            image_height=128,
            seed=42,
            max_steps=200,
            curriculum_stage=4,
        )

    def tearDown(self):
        self.env.close()

    def test_1_observation_and_action_spaces(self):
        """1. Verify observation and action spaces match expected schemas."""
        self.assertEqual(self.env.action_space.n, 7)
        obs_space = self.env.observation_space

        self.assertIn("image", obs_space.spaces)
        self.assertIn("goal", obs_space.spaces)

        self.assertEqual(obs_space["image"].shape, (128, 128, 3))
        self.assertEqual(obs_space["image"].dtype, np.uint8)

        self.assertEqual(obs_space["goal"].shape, (3,))
        self.assertEqual(obs_space["goal"].dtype, np.float32)
        print("  [PASS] Test 1: Observation and action spaces validated.")

    def test_2_reset_contract(self):
        """2. Verify reset outputs valid observations, types, and info dictionary."""
        obs, info = self.env.reset(seed=123)
        self.assertIsInstance(obs, dict)
        self.assertIn("image", obs)
        self.assertIn("goal", obs)

        self.assertEqual(obs["image"].shape, (128, 128, 3))
        self.assertEqual(obs["image"].dtype, np.uint8)
        self.assertTrue(np.all(np.isfinite(obs["image"])))

        self.assertEqual(obs["goal"].shape, (3,))
        self.assertEqual(obs["goal"].dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(obs["goal"])))
        self.assertTrue(np.all(obs["goal"] >= -1.0) and np.all(obs["goal"] <= 1.0))

        self.assertIsInstance(info, dict)
        self.assertIn("drone_position", info)
        self.assertIn("current_wp_index", info)
        self.assertEqual(self.env.step_count, 0)
        print("  [PASS] Test 2: Reset contract and data types validated.")

    def test_3_step_contract_and_finite_returns(self):
        """3. Verify step produces finite observation, reward, flags, and info."""
        self.env.reset(seed=42)
        for act in range(7):
            obs, reward, term, trunc, info = self.env.step(act)
            self.assertTrue(np.isfinite(reward), f"Reward not finite for action {act}")
            self.assertTrue(np.all(np.isfinite(obs["image"])))
            self.assertTrue(np.all(np.isfinite(obs["goal"])))
            self.assertIsInstance(term, bool)
            self.assertIsInstance(trunc, bool)
            self.assertIn("reward_components", info)
        print("  [PASS] Test 3: Step contract and finite outputs across all 7 actions validated.")

    def test_4_seed_determinism(self):
        """4. Verify identical seeds produce identical initial poses and goals."""
        obs1, info1 = self.env.reset(seed=777)
        obs2, info2 = self.env.reset(seed=777)

        np.testing.assert_array_equal(obs1["goal"], obs2["goal"])
        self.assertEqual(info1["drone_position"], info2["drone_position"])
        print("  [PASS] Test 4: Seed determinism confirmed.")

    def test_5_curriculum_stage_spawns(self):
        """5. Verify curriculum stages initialize valid spawn positions."""
        # Stage 1: Single row (should spawn on one of the 6 rows)
        obs, info = self.env.reset(options={"curriculum_stage": 1})
        pos = info["drone_position"]
        # Check closest row
        closest_rx = min(self.env.ROW_X_COORDINATES, key=lambda rx: abs(rx - pos[0]))
        self.assertLess(abs(pos[0] - closest_rx), 0.50)

        # Stage 4: Staging entry point
        obs, info = self.env.reset(options={"curriculum_stage": 4})
        pos = info["drone_position"]
        self.assertAlmostEqual(pos[0], -20.0, places=1)
        self.assertAlmostEqual(pos[1], -20.0, places=1)
        print("  [PASS] Test 5: Curriculum stage spawns validated.")

    def test_6_coverage_grid_accounting(self):
        """6. Verify grid-based coverage bookkeeping increments and avoids double-counting."""
        self.env.reset(seed=42)
        self.env.coverage_grid.fill(False)

        # Drone at start of row 1 (X = -14.0, Y = -18.0)
        pos = np.array([-14.0, -18.0, 2.5], dtype=np.float32)
        new_cells_first = self.env._update_coverage_grid(pos)
        self.assertGreater(new_cells_first, 0, "Initial visit to row cell must earn coverage")

        # Second visit to exact same position
        new_cells_second = self.env._update_coverage_grid(pos)
        self.assertEqual(new_cells_second, 0, "Revisiting identical cell must earn 0 new coverage")
        print("  [PASS] Test 6: Coverage grid accounting (no double-counting) verified.")

    def test_7_geofence_collision_detection(self):
        """7. Verify field geofence breach triggers collision flag."""
        self.env.reset(seed=42)
        # Move drone out of bounds (X = 30.0m > 25.0m field limit)
        self.env.world.set_drone_position([30.0, 0.0, 2.5])
        col = self.env.world.check_collision()
        self.assertTrue(col, "Breaching field boundary (X=30m) must be detected as collision")
        print("  [PASS] Test 7: Field boundary geofence detection verified.")


if __name__ == "__main__":
    unittest.main()
