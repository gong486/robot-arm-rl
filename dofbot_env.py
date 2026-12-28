import os
import time
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from gymnasium.envs.registration import register
from pybullet_utils.bullet_client import BulletClient
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


class Dofbot:
    def __init__(self, urdfPath, client=None):
        self._p = p if client is None else client
        self.ll = [-np.pi, 0, 0, 0, -np.pi]
        self.ul = [np.pi, np.pi, np.pi, np.pi, np.pi]

        self.jr = [np.pi * 2.0, np.pi, np.pi, np.pi, 2.0 * np.pi]
        self.rp = [np.pi / 2.0, np.pi / 2.0, np.pi / 2.0, np.pi / 2.0, np.pi / 2.0]

        self.maxForce = 200.0
        self.fingerAForce = 2.5
        self.fingerBForce = 2.5
        self.fingerTipForce = 2

        self.dofbotUid = self._p.loadURDF(
            urdfPath, baseOrientation=self._p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=True
        )
        self.numJoints = 5
        self.gripper_joints = [5, 6, 7, 8, 9, 10]

        self.jointStartPositions = [1.57, 1, 1.57, 1.57, 1.57]
        self.desire_qpos = np.array(self.jointStartPositions)
        self.gripperAngle = 0.0

        self.motorIndices = []
        for jointIndex in range(self.numJoints):
            self._p.resetJointState(
                self.dofbotUid, jointIndex, self.jointStartPositions[jointIndex]
            )
            qIndex = self._p.getJointInfo(self.dofbotUid, jointIndex)[3]
            if qIndex > -1:
                self.motorIndices.append(jointIndex)

        self.jointPositions = self.get_jointPoses()

        self.gripperStartAngle = 0.0
        for i, jointIndex in enumerate(self.gripper_joints):
            self._p.resetJointState(self.dofbotUid, jointIndex, self.gripperStartAngle)

        self.endEffectorPos = []
        self.endEffectorOrn = []
        self.endEffectorEuler = []
        self.endEffectorPos, self.endEffectorOrn, self.endEffectorEuler = self.get_pose()

    def reset(self):
        self.gripperAngle = 0.0
        for jointIndex in range(self.numJoints):
            self._p.resetJointState(
                self.dofbotUid, jointIndex, self.jointStartPositions[jointIndex]
            )
        for i, jointIndex in enumerate(self.gripper_joints):
            self._p.resetJointState(self.dofbotUid, jointIndex, self.gripperAngle)
        self.jointPositions = self.get_jointPoses()
        self.endEffectorPos, self.endEffectorOrn, self.endEffectorEuler = self.get_pose()
        self.desire_qpos = np.array(self.jointStartPositions)
        self.joint_control(np.zeros(5))
        self.gripper_control(0.0)

    def joint_control(self, dqpos):
        self.desire_qpos = np.clip(self.desire_qpos + dqpos, self.ll, self.ul)
        jointPoses = self.desire_qpos
        for i in range(self.numJoints):
            self._p.setJointMotorControl2(
                bodyUniqueId=self.dofbotUid,
                jointIndex=i,
                controlMode=self._p.POSITION_CONTROL,
                targetPosition=jointPoses[i],
                targetVelocity=0,
                force=200,
                maxVelocity=10.0,
                positionGain=0.3,
                velocityGain=1,
            )
        self.jointPositions, self.gripperAngle = self.get_jointPoses()
        self.endEffectorPos, self.endEffectorOrn, self.endEffectorEuler = self.get_pose()
        return self.endEffectorPos, self.endEffectorOrn, self.endEffectorEuler

    def get_jointPoses(self):
        jointPoses = []
        for i in range(self.numJoints + 1):
            state = self._p.getJointState(self.dofbotUid, i)
            jointPoses.append(state[0])
        return jointPoses[: self.numJoints], self.gripperAngle

    def get_pose(self):
        # TCP sits 20 mm along the averaged fingertip frame.
        indices = [6, 8]
        positions = []
        quaternions = []

        for idx in indices:
            link_state = self._p.getLinkState(self.dofbotUid, idx)
            positions.append(np.array(link_state[0]))
            quaternions.append(np.array(link_state[1]))

        avg_pos = np.mean(positions, axis=0)

        rotations = R.from_quat(quaternions)  # scipy 自动归一化
        avg_rot = rotations.mean()
        avg_orn = avg_rot.as_quat()  # [x,y,z,w] 格式

        grip_pos = R.from_quat(avg_orn).apply(np.array([0, 0, 0.02])) + avg_pos

        pos = grip_pos
        orn = avg_orn
        euler = self._p.getEulerFromQuaternion(orn)
        return pos, orn, euler

    def getObservation(self):
        dofbot_obs = {}
        qpos, gripper = self.get_jointPoses()
        qpos.append(gripper)
        dofbot_obs["qpos"] = np.array(qpos)
        pos, orn, _euler = self.get_pose()
        dofbot_obs["eepose"] = np.array(list(pos) + list(orn))

        return dofbot_obs

    def gripper_control(self, gripperAngle):

        for joint in self.gripper_joints:
            self._p.setJointMotorControl2(
                self.dofbotUid,
                joint,
                self._p.POSITION_CONTROL,
                targetPosition=gripperAngle,
                force=2.5,
            )
        self.gripperAngle = gripperAngle


if "DofbotReachEnv-v1" not in gym.registry:
    register(id="DofbotReachEnv-v1", entry_point="dofbot_env:DofbotEnv", max_episode_steps=500)


class DofbotEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["human", "rgb_array"], "render_fps": 24}

    def __init__(self, render_mode="rgb_array", reset_jitter=0.02):
        self.render_mode = render_mode
        self.reset_jitter = reset_jitter
        self._timeStep = 1 / 120
        self.simuRepeatNum = 5
        urdf = Path(
            os.environ.get(
                "DOFBOT_URDF", "models/dofbot_urdf_with_gripper/dofbot_with_gripper.urdf"
            )
        ).resolve()
        if not urdf.is_file():
            raise FileNotFoundError(
                "Set DOFBOT_URDF to dofbot_with_gripper.urdf with its STL assets."
            )
        self._p = BulletClient(p.GUI if render_mode == "human" else p.DIRECT)
        self._p.setGravity(0, 0, -9.81)
        self._p.setTimeStep(self._timeStep)
        self._p.resetDebugVisualizerCamera(0.80, 55, -25, [0.10, 0, 0.20])
        self._p.setPhysicsEngineParameter(numSolverIterations=150)
        models = Path(__file__).resolve().parent / "models"
        self._p.loadURDF(str(models / "floor.urdf"), [0, 0, -0.625], useFixedBase=True)
        self._p.loadURDF(
            str(models / "table_collision/table.urdf"), [0.5, 0, -0.625], useFixedBase=True
        )
        self._dofbot = Dofbot(str(urdf), self._p)
        self.target_pos = np.array([0.20, 0.10, 0.025])
        self.object = self._p.loadURDF(str(models / "dofbot_box.urdf"), self.target_pos)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(20,), dtype=np.float32)
        self.ik_validation = self._validate_target()
        self.terminated = False

    def _validate_target(self):
        robot = self._dofbot

        def residual(q):
            for j, x in enumerate(q):
                self._p.resetJointState(robot.dofbotUid, j, float(x))
            return np.array(robot.get_pose()[0]) - self.target_pos

        sol = least_squares(
            residual,
            np.array(robot.jointStartPositions),
            bounds=(robot.ll, robot.ul),
            diff_step=1e-3,
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=500,
        )
        error = float(np.linalg.norm(residual(sol.x)))
        robot.reset()
        if error > 0.001:
            raise RuntimeError(f"Target TCP IK residual too large: {error} m")
        return {
            "target_position": self.target_pos.tolist(),
            "joint_solution": sol.x.tolist(),
            "position_residual_m": error,
            "orientation_constrained": False,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._dofbot.reset()
        q = np.array(self._dofbot.jointStartPositions) + self.np_random.uniform(
            -self.reset_jitter, self.reset_jitter, 5
        )
        q = np.clip(q, self._dofbot.ll, self._dofbot.ul)
        for j, x in enumerate(q):
            self._p.resetJointState(self._dofbot.dofbotUid, j, float(x), targetVelocity=0)
        self._dofbot.desire_qpos = q.copy()
        self._dofbot.joint_control(np.zeros(5))
        self._p.resetBasePositionAndOrientation(self.object, self.target_pos, [0, 0, 0, 1])
        self._p.resetBaseVelocity(self.object, [0, 0, 0], [0, 0, 0])
        for _ in range(30):
            self._p.stepSimulation()
        self.terminated = False
        self._prev_distance = self._get_info()["distance"]
        self.last_action = np.zeros(5)
        return self._get_obs(), self._get_info()

    def _get_obs_dict(self):
        obs = self._dofbot.getObservation()
        pos, orn = self._p.getBasePositionAndOrientation(self.object)
        inv = self._p.invertTransform(obs["eepose"][:3], obs["eepose"][3:])
        rel = self._p.multiplyTransforms(*inv, pos, orn)
        obs["grasp_pose"] = np.r_[rel[0], rel[1]]
        return obs

    def _get_obs(self):
        return np.concatenate(list(self._get_obs_dict().values())).astype(np.float32)

    def _get_info(self):
        pos, _orn, _ = self._dofbot.get_pose()
        obj, _ = self._p.getBasePositionAndOrientation(self.object)
        dist = float(np.linalg.norm(np.asarray(pos) - obj))
        return {"distance": dist, "success": dist < 0.01, "is_success": dist < 0.01}

    def _get_reward(self, info):
        return float(
            100 * (self._prev_distance - info["distance"])
            - info["distance"]
            - 0.01
            - 0.001 * np.sum(self.last_action**2)
            + 10 * info["success"]
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (5,) or not np.isfinite(action).all():
            raise ValueError("Expected five finite joint increments")
        if self.terminated:
            raise RuntimeError("Call reset after success")
        self.last_action = np.clip(action, -1, 1)
        self._dofbot.joint_control(0.03 * self.last_action)
        self._dofbot.gripper_control(0.0)
        for _ in range(self.simuRepeatNum):
            self._p.stepSimulation()
            if self.render_mode == "human":
                time.sleep(self._timeStep)
        info = self._get_info()
        reward = self._get_reward(info)
        self._prev_distance = info["distance"]
        self.terminated = info["success"]
        return self._get_obs(), reward, self.terminated, False, info

    def render(self):
        view = self._p.computeViewMatrixFromYawPitchRoll([0.10, 0, 0.20], 0.80, 55, -25, 0, 2)
        proj = self._p.computeProjectionMatrixFOV(45, 960 / 720, 0.01, 3)
        frame = self._p.getCameraImage(960, 720, view, proj, shadow=1, renderer=p.ER_TINY_RENDERER)[
            2
        ]
        return np.asarray(frame, dtype=np.uint8).reshape(720, 960, 4)[:, :, :3]

    def close(self):
        if self._p.isConnected():
            self._p.disconnect()
