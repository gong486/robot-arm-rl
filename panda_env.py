"""Panda reaching task. SI units, quaternions [x,y,z,w]."""

import time
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from gymnasium.envs.registration import register
from pybullet_utils.bullet_client import BulletClient

from arm import Panda

if "PandaEnv-v1" not in gym.registry:
    register(id="PandaEnv-v1", entry_point="panda_env:PandaEnv", max_episode_steps=300)


class PandaEnv(gym.Env):
    metadata: ClassVar[dict] = {
        "render_modes": ["human", "rgb_array", "human_image"],
        "render_fps": 30,
    }
    ACTIONS = np.array(
        [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1], [0, 0, 0]],
        dtype=np.float64,
    )

    def __init__(
        self,
        render_mode="rgb_array",
        reset_jitter=0.03,
        target_jitter=0.0,
        action_repeat=4,
        success_threshold=0.005,
    ):
        self.render_mode = render_mode
        self.reset_jitter = reset_jitter
        self.target_jitter = target_jitter
        self.action_repeat = action_repeat
        self.success_threshold = success_threshold
        self._timeStep = 1 / 120
        self.action_step = 0.01
        self._p = BulletClient(p.GUI if render_mode in ("human", "human_image") else p.DIRECT)
        self._p.setPhysicsEngineParameter(numSolverIterations=150, deterministicOverlappingPairs=1)
        self._p.setTimeStep(self._timeStep)
        self._p.setGravity(0, 0, -9.8)
        self._p.resetDebugVisualizerCamera(1.35, 50, -25, [0.4, 0.03, 0.25])
        # 9 joint positions + 7 TCP pose + 3 relative position + 7 object pose.
        low = np.array(
            [-4.0] * 7
            + [0.0, 0.0]
            + [-2.0] * 3
            + [-1.0] * 4
            + [-4.0] * 3
            + [-2.0] * 3
            + [-1.0] * 4,
            dtype=np.float32,
        )
        high = np.array(
            [4.0] * 7 + [0.05, 0.05] + [2.0] * 3 + [1.0] * 4 + [4.0] * 3 + [2.0] * 3 + [1.0] * 4,
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self.action_space = spaces.Discrete(7)
        model = Path(__file__).resolve().parent / "models"
        self._p.loadURDF(str(model / "floor.urdf"), [0, 0, -0.625], useFixedBase=True)
        self._p.loadURDF(
            str(model / "table_collision/table.urdf"), [0.5, 0, -0.625], useFixedBase=True
        )
        self._panda = Panda(client=self._p)
        self.object = self._p.loadURDF(str(model / "box_green.urdf"), [0.615, 0.1, 0.025])
        self.terminated = False
        self._prev_distance = 0.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self._panda.reset()
        jitter = options.get("reset_jitter", self.reset_jitter)
        q = np.array(self._panda.reset_jointPositions, dtype=float)
        q[:7] += self.np_random.uniform(-jitter, jitter, 7)
        for j, value in zip(self._panda.motorIndices, q):
            self._p.resetJointState(self._panda.pandaUid, j, float(value), targetVelocity=0)
        self._panda.joint_control(q)
        target_jitter = options.get("target_jitter", self.target_jitter)
        pos = np.array([0.615, 0.1, 0.025])
        pos[:2] += self.np_random.uniform(-target_jitter, target_jitter, 2)
        self._p.resetBasePositionAndOrientation(self.object, pos, [0, 0, 0, 1])
        self._p.resetBaseVelocity(self.object, [0, 0, 0], [0, 0, 0])
        # Settling is only at reset. Actions never teleport the arm or block.
        for _ in range(30):
            self._p.stepSimulation()
        self.terminated = False
        self.realAction = np.array([0.0, 0.0, 0.0, 0.04])
        self._prev_distance = self._get_info()["distance"]
        return self._get_obs(), self._get_info()

    def _get_obs_dict(self):
        obs = self._panda.getObservation()
        pos, orn = self._p.getBasePositionAndOrientation(self.object)
        obs["ee_to_object_pos"] = np.asarray(pos) - obs["eepose"][:3]
        obs["object_pose"] = np.asarray(pos + orn)
        return obs

    def _get_obs(self):
        return np.concatenate(list(self._get_obs_dict().values())).astype(np.float32)

    def _get_info(self):
        obs = self._get_obs_dict()
        distance = float(np.linalg.norm(obs["ee_to_object_pos"]))
        return {
            "distance": distance,
            "success": distance < self.success_threshold,
            "is_success": distance < self.success_threshold,
            "object_height": float(obs["object_pose"][2]),
        }

    def _termination(self):
        return self._get_info()["success"]

    def _get_reward(self, info):
        # progress, distance cost, time cost, one terminal success bonus.
        return float(
            100 * (self._prev_distance - info["distance"])
            - info["distance"]
            - 0.01
            + 10 * info["success"]
        )

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Action must be an integer in [0,6], got {action!r}")
        if self.terminated:
            raise RuntimeError("Episode has terminated; call reset() before step().")
        # one 1 cm Cartesian target increment, followed by IK and PD.
        self.realAction = np.r_[self.action_step * self.ACTIONS[int(action)], 0.04]
        self._panda.applyAction(self.realAction)
        for _ in range(self.action_repeat):
            self._p.stepSimulation()
            if self.render_mode == "human":
                time.sleep(self._timeStep)
        info = self._get_info()
        self.terminated = info["success"]
        reward = self._get_reward(info)
        self._prev_distance = info["distance"]
        return self._get_obs(), reward, self.terminated, False, info

    def render(self):
        if self.render_mode not in ("rgb_array", "human_image"):
            return None
        view = self._p.computeViewMatrixFromYawPitchRoll([0.40, 0.03, 0.25], 1.35, 50, -25, 0, 2)
        proj = self._p.computeProjectionMatrixFOV(48, 960 / 720, 0.02, 5)
        result = self._p.getCameraImage(960, 720, view, proj, shadow=1, renderer=p.ER_TINY_RENDERER)
        return np.asarray(result[2], dtype=np.uint8).reshape(720, 960, 4)[:, :, :3]

    def get_init_eepose(self):
        return self._panda.initial_eepose

    def close(self):
        if self._p.isConnected():
            self._p.disconnect()
