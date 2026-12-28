import os

import numpy as np
import pybullet as p
import pybullet_data


class Panda:
    def __init__(self, urdfRootPath=None, initial_pos=(0, 0, 0), client=None):
        self._p = p if client is None else client
        self.urdfRootPath = urdfRootPath or pybullet_data.getDataPath()
        self.pandaEndEffectorIndex = 11
        self.fingerForce = 10
        self.initial_pos = initial_pos
        orn = [0, 0, 0, 1]
        self.pandaUid = self._p.loadURDF(
            os.path.join(self.urdfRootPath, "franka_panda/panda.urdf"),
            self.initial_pos,
            orn,
            useFixedBase=True,
        )
        self.numJoints = 9
        self.reset_jointPositions = [
            0.0,
            np.pi / 8,
            0,
            -np.pi * 5 / 8,
            0,
            np.pi * 3 / 4,
            np.pi / 4,
            0.04,
            0.04,
        ]
        self.motorIndices = []
        index = 0
        for j in range(self._p.getNumJoints(self.pandaUid)):
            self._p.changeDynamics(self.pandaUid, j, linearDamping=0, angularDamping=0)
            info = self._p.getJointInfo(self.pandaUid, j)
            jointIndex = info[0]
            jointType = info[2]
            if jointType in (self._p.JOINT_PRISMATIC, self._p.JOINT_REVOLUTE):
                self._p.resetJointState(self.pandaUid, j, self.reset_jointPositions[index])
                self.motorIndices.append(jointIndex)
                index += 1
        state = self._p.getLinkState(self.pandaUid, self.pandaEndEffectorIndex)
        self.initial_eepose = [state[0], state[1]]

    def reset(self):
        for joint, start in zip(self.motorIndices, self.reset_jointPositions):
            self._p.changeDynamics(self.pandaUid, joint, linearDamping=0, angularDamping=0)
            self._p.resetJointState(self.pandaUid, joint, start)
        self.joint_control(self.reset_jointPositions)

    def joint_control(self, jointPoses):
        for i in range(self.numJoints - 2):
            self._p.setJointMotorControl2(
                bodyUniqueId=self.pandaUid,
                jointIndex=self.motorIndices[i],
                controlMode=self._p.POSITION_CONTROL,
                targetPosition=jointPoses[i],
                targetVelocity=0,
                force=200,
                maxVelocity=1.0,
                positionGain=0.3,
                velocityGain=1,
            )
        self.gripper_control(jointPoses[-2:])

    def setInverseKine(self, pos, orn=None):
        if orn is None:
            jointPoses = self._p.calculateInverseKinematics(
                self.pandaUid,
                self.pandaEndEffectorIndex,
                pos,
                maxNumIterations=80,
                residualThreshold=1e-5,
            )
        else:
            orn_new = list(orn)  # PyBullet uses [x,y,z,w]; do not swap z and w.
            jointPoses = self._p.calculateInverseKinematics(
                self.pandaUid,
                self.pandaEndEffectorIndex,
                pos,
                orn_new,
                maxNumIterations=80,
                residualThreshold=1e-5,
            )
        return jointPoses[:7]

    def get_jointPoses(self):
        jointPoses = []
        for i in range(self.numJoints):
            state = self._p.getJointState(self.pandaUid, self.motorIndices[i])
            jointPoses.append(state[0])
        return np.array(jointPoses)

    def get_gripper_pose(self):
        state = self._p.getLinkState(self.pandaUid, self.pandaEndEffectorIndex)
        pos = state[0]
        orn = state[1]
        return pos, orn

    def getObservation(self):
        observation = {}
        observation["qpos"] = self.get_jointPoses()

        pos, orn = self.get_gripper_pose()
        observation["eepose"] = np.array(pos + orn)

        return observation

    def gripper_control(self, gripperAngle):
        self._p.setJointMotorControl2(
            self.pandaUid,
            9,
            self._p.POSITION_CONTROL,
            targetPosition=gripperAngle[0],
            force=self.fingerForce,
        )
        self._p.setJointMotorControl2(
            self.pandaUid,
            10,
            self._p.POSITION_CONTROL,
            targetPosition=gripperAngle[1],
            force=self.fingerForce,
        )

    # Keep the initial wrist orientation for all Cartesian increments.
    def applyAction(self, actions):
        state = self._p.getLinkState(self.pandaUid, self.pandaEndEffectorIndex)
        curr_eepos = np.array(state[0])
        desire_eepos = curr_eepos + np.array(actions[:3])
        desire_qpos = list(self.setInverseKine(desire_eepos, self.initial_eepose[1]))
        desire_qpos = desire_qpos + [actions[3], actions[3]]
        self.joint_control(desire_qpos)
