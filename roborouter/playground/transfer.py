"""Experimental policy-to-scene mappings. These controllers drive local MuJoCo only."""

import math
import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import MODELS
from ..poke import PokeSession
from ..sdk import RoboRouter
from .arm_scene import CHAINS
from .bench import Bench
from .dream_so101 import DreamEEFSession, JOINTS, SIZE, targets
from .tabletop import jpeg


class Arm:
    """Measured joints, gripper and tool for one simulated arm."""

    def __init__(self, scene, hardware, side="right"):
        self.hardware = hardware
        self.base = np.zeros(3)
        if hardware == "ur5e":
            self.m, self.d = scene.sim.m, scene.sim.d
            self.site = scene.sim.site
            self.act = np.arange(6)
            self.tool_rotation = scene.sim.tool_rotation
        else:
            self.m, self.d = scene.model, scene.data
            if hardware == "so101":
                site, names = "dream_tcp", JOINTS
            elif scene.dual:
                site = side + "_grasp_site"
                count = len(CHAINS[hardware][side + "_home"]) if hardware in CHAINS else 6
                names = [f"{side}_joint{i}" for i in range(1, count + 1)]
                self.base = self.d.body(side + "_arm").xpos.copy()
            else:
                site = "hand_tcp"
                names = [f"fr3_joint{i}" for i in range(1, 8)]
            self.act = np.array([self.m.actuator(n).id for n in names])
            self.site = self.m.site(site).id
            self.tool_rotation = np.eye(3)
        self.side = side
        self.joints = self.m.actuator_trnid[self.act, 0]
        self.q = self.m.jnt_qposadr[self.joints]
        self.v = self.m.jnt_dofadr[self.joints]
        self.limits = self.m.jnt_range[self.joints]

    def pose(self):
        return (
            self.d.site_xpos[self.site].copy() - self.base,
            self.d.site_xmat[self.site].reshape(3, 3) @ self.tool_rotation,
        )

    def opening(self):
        if self.hardware == "ur5e":
            value = 1 - np.mean(self.d.qpos[[6, 10]]) / 0.8
        elif self.hardware == "so101":
            value = (
                self.d.joint("gripper").qpos[0]
                / self.m.actuator("gripper").ctrlrange[1]
            )
        elif self.hardware in CHAINS:
            value = sum(self.d.joint(f"{self.side}_{pad}_finger").qpos[0] for pad in ("left", "right")) / .08
        elif self.hardware == "yam":
            joint = self.side + "_left_finger"
            value = 1 - self.d.joint(joint).qpos[0] / self.m.joint(joint).range[1]
        else:
            fingers = ("hand_finger_joint1", "hand_finger_joint2")
            value = sum(self.d.joint(n).qpos[0] for n in fingers) / sum(
                self.m.joint(n).range[1] for n in fingers
            )
        return float(np.clip(value, 0, 1))

    def set_opening(self, value):
        value = np.clip(value, 0, 1)
        if self.hardware == "ur5e":
            self.d.ctrl[6] = 255 * (1 - value)
        elif self.hardware == "so101":
            self.d.actuator("gripper").ctrl[0] = (
                value * self.m.actuator("gripper").ctrlrange[1]
            )
        elif self.hardware in CHAINS:
            for pad in ("left", "right"):
                self.d.actuator(f"{self.side}_{pad}_finger").ctrl[0] = .04 * value
        elif self.hardware == "yam":
            self.d.actuator(self.side + "_gripper").ctrl[0] = (
                1 - value
            ) * self.m.joint(self.side + "_left_finger").range[1]
        elif self.hardware == "fr3":
            self.d.actuator("hand_actuator8").ctrl[0] = (
                value * self.m.actuator("hand_actuator8").ctrlrange[1]
            )

    def set_joints(self, target):
        old = self.d.ctrl[self.act]
        self.d.ctrl[self.act] = np.clip(
            old + np.clip(target - old, -0.1, 0.1), *self.limits.T
        )

    def set_pose(self, xyz, orientation):
        pos, rot = self.pose()
        jp, jr = (np.zeros((3, self.m.nv)) for _ in range(2))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
        # Position-priority damped IK also works on the five-axis SO-101.
        jac = np.vstack((jp[:, self.v], 0.045 * jr[:, self.v]))
        err = np.r_[
            xyz - pos, 0.045 * Rotation.from_matrix(orientation @ rot.T).as_rotvec()
        ]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.02**2 * np.eye(6), err)
        self.set_joints(self.d.qpos[self.q] + dq)


class Transfer:
    def __init__(self, scene, hardware, model):
        self.scene, self.model, self.hardware = scene, model, hardware
        self.right = Arm(scene, hardware)
        self.left = Arm(scene, hardware, "left") if not isinstance(scene, Bench) and scene.dual else None
        self.poke = None
        self.steps = 0
        # Local tables face +X. Poke's published task frame faces -Y and
        # maps the robot's starting TCP to this canonical pose.
        self.axes = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        self.home, rotation = self.right.pose()
        self.origin = np.array([-0.13, -0.46, 0.49])
        self.tool = (self.axes @ rotation).T @ Rotation.from_quat(
            [0, 1, 0, 0]
        ).as_matrix()

    def image(self, role, size):
        if isinstance(self.scene, Bench):
            camera = {
                "right": "wrist_rgb",
                "overhead": "transfer_overhead",
                "front": "overview",
            }[role]
            return jpeg(self.scene.sim.image(camera), size)
        if role == "right":
            cam = "right_wrist" if self.scene.dual else {"so101": "wrist_cam", "fr3": "hand_wrist"}[self.hardware]
        elif role == "left":
            cam = "left_wrist"
        else:
            cam = self.scene.camera if role == "front" else "overhead"
        return self.scene.image(cam, size)

    def observation(self):
        p, r = self.right.pose()
        size = MODELS[self.model].size
        wrist = self.image("right", size)
        if self.model in ("poke-aurora", "wall-oss-1.0"):
            if self.model == "poke-aurora":
                p = self.origin + self.axes @ (p - self.home)
                r = self.axes @ r @ self.tool
                images = {"wrist": wrist}
            else:
                images = {"front": self.image("front", size), "right_wrist": wrist}
            return {
                "state": [
                    *p.tolist(),
                    *Rotation.from_matrix(r).as_quat().tolist(),
                    self.right.opening(),
                ],
                "images": images,
            }

        dream = self.model == "dream-1"
        state, eef = [], {}
        for side in ("right", "left") if dream else ("left", "right"):
            arm = getattr(self, side)
            joints = np.zeros(6)
            if arm is None:
                xyz, rot, opening = np.array([0, 0, 0.2]), np.eye(3), 1.0
            else:
                count = min(6, len(arm.q))
                joints[:count] = arm.d.qpos[arm.q[:count]]
                xyz, rot = arm.pose()
                opening = arm.opening()
            state.extend([*joints.tolist(), opening if dream else opening * 0.08])
            eef[side] = {
                "position": xyz.tolist(),
                "rotation_6d": rot[:, :2].T.ravel().tolist(),
            }
        other = (
            self.image("left", size)
            if self.left
            else jpeg(np.zeros((size[1], size[0], 3), dtype=np.uint8), size)
        )
        overhead = self.image("overhead", size)
        if dream:
            return {
                "state": state,
                "eef": eef,
                "images": {"wrist_r": wrist, "wrist_l": other, "overhead": overhead},
            }
        return {
            "state": state,
            "images": {
                "cam_right_wrist": wrist,
                "cam_left_wrist": other,
                "cam_high": overhead,
            },
        }

    def apply(self, row):
        if self.model in ("poke-aurora", "wall-oss-1.0"):
            pos, rot = np.array(row[:3]), Rotation.from_quat(row[3:7]).as_matrix()
            if self.model == "poke-aurora":
                pos = self.home + self.axes.T @ (pos - self.origin)
                rot = self.axes.T @ rot @ self.tool.T
            self.right.set_pose(pos, rot)
            self.right.set_opening(row[7])
        else:
            dream = self.model == "dream-1"
            arms = (self.right, self.left) if dream else (self.left, self.right)
            for offset, arm in zip((0, 7), arms):
                if arm is None:
                    continue
                target = arm.d.ctrl[arm.act].copy()
                n = min(len(target), 6)
                target[:n] = row[offset : offset + n]
                arm.set_joints(target)
                arm.set_opening(row[offset + 6] if dream else row[offset + 6] / 0.08)
        dt = MODELS[self.model].dt_s or 1 / 30
        rate = dt / self.right.m.opt.timestep
        ticks = round((self.steps + 1) * rate) - round(self.steps * rate)
        self.steps += 1
        if isinstance(self.scene, Bench):
            for _ in range(ticks):
                self.scene.sim._step()
        else:
            mujoco.mj_step(self.right.m, self.right.d, nstep=ticks)
        mujoco.mj_forward(self.right.m, self.right.d)

    def turn(self, prompt, key, variant, on_frame):
        obs = self.observation()
        if self.model == "poke-aurora":
            if self.poke is None:
                self.poke = PokeSession(
                    key or os.environ["POKE_API_KEY"],
                    variant or os.getenv("PLATFORM_MODEL"),
                ).__enter__()
            actions = self.poke.infer(prompt, obs["state"], obs["images"]["wrist"])
        else:
            actions = (
                RoboRouter({self.model: key})
                .infer(model=self.model, instruction=prompt, observation=obs)
                .actions
            )
        frames = []
        for i, row in enumerate(actions, 1):
            self.apply(row)
            if self.poke:
                self.poke.acknowledge(i)
            if i % max(1, math.ceil(len(actions) / 10)) == 0 or i == len(actions):
                frames.append(self.image("front", (480, 270)))
                if on_frame:
                    on_frame()
        if isinstance(self.scene, Bench):
            sim = self.scene.sim
            self.scene.frame = sim.tick(sim.snapshot(), [], self.scene.seed)
            self.scene.frame["frames"] = frames
        return frames

    def close(self):
        if self.poke:
            self.poke.__exit__(None, None, None)
            self.poke = None


class DreamDualArm(DreamEEFSession):
    """Retarget Dream's predicted tool poses through each arm's own Jacobian."""

    def __init__(self, scene, key):
        super().__init__(scene, key)
        self.arms = [Arm(scene, scene.hardware, side) for side in ("right", "left")]

    def camera_pair(self):
        return [self.scene.image(cam, SIZE).split(",", 1)[1]
                for cam in ("overhead", "right_wrist", "left_wrist")]

    def observation(self, prompt, window):
        obs = {"prompt": prompt, "embodiment": "other_embodiment"}
        for i, cam in enumerate(("overhead", "wrist_r", "wrist_l")):
            obs["video." + cam] = [frames[i] for frames in window]
        for arm in self.arms:
            prefix = "state." + arm.side
            pos, rotation = arm.pose()
            # The general EEF policy consumes TCP poses; the six nominal joint
            # channels in its transport schema have no cross-robot joint meaning.
            obs.update({
                prefix + "_arm": [0.] * 6,
                prefix + "_eef_xyz": pos.tolist(),
                prefix + "_eef_rot6": rotation[:, :2].T.ravel().tolist(),
                prefix + "_grip": [arm.opening()],
                prefix + "_gripper": [arm.opening()],
            })
        return obs

    @staticmethod
    def decode(actions):
        return list(zip(targets(actions, "right"), targets(actions, "left"), strict=True))

    def move(self, right, left):
        for arm, (xyz, rotation, opening) in zip(self.arms, (right, left)):
            arm.set_pose(xyz, rotation)
            arm.set_opening(opening)
        rate = 1 / (30 * self.scene.model.opt.timestep)
        steps = round((self.ticks + 1) * rate) - round(self.ticks * rate)
        mujoco.mj_step(self.scene.model, self.scene.data, nstep=steps)
