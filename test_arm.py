"""Run from the repository root with python -m unittest -v."""

import os
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import dofbot_env  # noqa: F401
from dqn import Policy
from evaluate import episode
from greedy import AlignFirst, Greedy
from pairs import pairs
from recenter import recenter
from replay import Replay
from report import counts, read_data


class PandaTests(unittest.TestCase):
    def setUp(self):
        self.env = gym.make("PandaEnv-v1")
        self.addCleanup(self.env.close)

    def test_goal_only_shift(self):
        obs, _ = self.env.reset(seed=5035)
        moved, _ = self.env.reset(seed=5035, options={"target_jitter": 0.03})
        np.testing.assert_allclose(obs[:16], moved[:16], atol=1e-6)
        self.assertGreater(np.linalg.norm(obs[19:21] - moved[19:21]), 0.01)
        self.assertTrue(self.env.observation_space.contains(moved))
        np.testing.assert_allclose(moved[19:22] - moved[9:12], moved[16:19], atol=1e-7)

    def test_translation_preserves_relative_position(self):
        obs, _ = self.env.reset(seed=5047, options={"target_jitter": 0.06})
        original = obs.copy()
        changed = recenter(obs)
        np.testing.assert_array_equal(obs, original)
        np.testing.assert_allclose(changed[19:21], [0.615, 0.1], atol=1e-7)
        np.testing.assert_allclose(changed[19:22] - changed[9:12], obs[16:19], atol=1e-7)

    def test_action_ids(self):
        obs, _ = self.env.reset(seed=1000)
        obs[16:19] = [0.02, -0.03, -0.10]
        self.assertEqual(Greedy().act(obs), 4)
        self.assertEqual(AlignFirst().act(obs), 2)
        with self.assertRaises(ValueError):
            self.env.step(7)

    def test_five_mm_is_strict(self):
        arm = self.env.unwrapped
        _, _ = self.env.reset(seed=1001)
        from unittest.mock import patch

        for distance, expected in ((0.004999, True), (0.005, False)):
            fields = {
                "ee_to_object_pos": np.array([distance, 0.0, 0.0]),
                "object_pose": np.zeros(7),
            }
            with patch.object(arm, "_get_obs_dict", return_value=fields):
                self.assertEqual(arm._get_info()["success"], expected)

    def test_replay_of_demo(self):
        policy = Policy.load("policies/seed-11-train-0.npz")
        row = episode(self.env, policy, 5047, 60)
        self.assertTrue(row["success"])
        self.assertGreater(row["original_goal_mm"], 30)


class PolicyTests(unittest.TestCase):
    def test_arrays(self):
        for _, _, name in pairs():
            policy = Policy.load(Path("policies") / f"{name}.npz")
            values = policy(torch.zeros(1, 26))
            self.assertEqual(tuple(values.shape), (1, 7))
            self.assertTrue(torch.isfinite(values).all())

    def test_replay_wraparound(self):
        replay = Replay(capacity=2)
        for i in range(3):
            replay.add(np.full(26, i), 1, 2.0, np.full(26, i + 1), i == 2)
        self.assertEqual(replay.size, 2)
        np.testing.assert_array_equal(replay.done, [1, 0])
        np.testing.assert_array_equal(replay.next_obs[:, 0], [3, 2])

    def test_paired_scores(self):
        data = read_data(Path("data"))
        self.assertEqual(counts(data["fixed", 30]), (150, 84, 56, 53))
        self.assertEqual(counts(data["align", 30]), (50, 50, 49, 50))
        self.assertEqual(sum(len(v) for v in data.values()), 2400)

    @unittest.skipUnless(os.getenv("DOFBOT_URDF"), "requires Dofbot mesh assets")
    def test_dofbot(self):
        with gym.make("DofbotReachEnv-v1") as env:
            obs, _ = env.reset(seed=2000)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertLess(env.unwrapped.ik_validation["position_residual_m"], 0.001)
            with self.assertRaises(ValueError):
                env.step(np.ones(4))
            self.assertTrue(np.isfinite(env.step(np.zeros(5))[1]))
