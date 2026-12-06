"""Dream-1 right-arm EEF control in the single SO-101 MuJoCo scene."""

from collections import deque
import re

import httpx
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..http_models import post, rows
from ..poke import ProviderError
from .tabletop import jpeg


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SIZE = (320, 176)
CHECKPOINT = "dreamlabs/dream-1-beta"


def targets(actions, side="right"):
    """Validate the entire arm trajectory before advancing physics."""
    parts = actions["per_key"]
    xyz = rows(parts[f"action.{side}_eef_xyz"], 3)
    axes = np.asarray(rows(parts[f"action.{side}_eef_rot6"], 6))
    opening = parts.get(f"action.{side}_grip", parts.get(f"action.{side}_gripper"))
    if isinstance(opening, list) and opening and not isinstance(opening[0], list):
        opening = [[v] for v in opening]
    # Dream predicts continuous targets. Saturate finite openings at the
    # simulated actuator limits, as in the Dream Labs YAM reference.
    opening = [float(np.clip(v, 0, 1)) for v, in rows(opening, 1)]
    rotations = []
    for x, y in axes.reshape(-1, 2, 3):
        if np.linalg.norm(x) < 1e-6:
            raise ValueError("Degenerate Dream tool orientation")
        x = x / np.linalg.norm(x)
        y = y - x * (x @ y)
        if np.linalg.norm(y) < 1e-6:
            raise ValueError("Degenerate Dream tool orientation")
        y /= np.linalg.norm(y)
        rotations.append(np.column_stack((x, y, np.cross(x, y))))
    return list(zip(xyz, rotations, opening, strict=True))


class DreamEEFSession:
    def __init__(self, scene, key):
        self.scene = scene
        self.http = httpx.Client(
            base_url="https://api.dreamlabs.ai/v1/",
            timeout=60,
            trust_env=False,
            headers={
                "Authorization": "Bearer " + key,
                "Dream-Client-Version": "1.1.12",
            },
        )
        self.session_id = None
        self.window = deque(maxlen=9)
        self.ticks = 0
    def turn(self, prompt):
        window = self.window.copy()
        window.append(self.camera_pair())
        reply = post(
            self.http,
            "get_action",
            {
                "checkpoint": CHECKPOINT,
                "session_id": self.session_id,
                "reset": False,
                "observation": self.observation(prompt, window),
            },
        )
        status = reply.get("status", {}).get("code", "")
        if status not in ("DA-0000", "DA-0001"):
            raise ProviderError(
                502,
                status if re.fullmatch(r"DA-\d{4}", str(status)) else "dream_rejected",
            )
        sid = reply.get("session_id")
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", sid):
            raise ValueError("Missing Dream session")
        self.session_id = sid
        trajectory = self.decode(reply["actions"])
        self.window = window
        frames = []
        for i, row in enumerate(trajectory):
            self.move(*row)
            self.ticks += 1
            if self.ticks % 6 == 0 and i + 1 < len(trajectory):
                self.window.append(self.camera_pair())
            if self.ticks % 3 == 0 or i + 1 == len(trajectory):
                frames.append(self.scene.image(self.scene.camera, (640, 360)))
                if self.scene.on_frame:
                    self.scene.on_frame()
        return frames

    def close(self):
        try:
            if self.session_id:
                post(
                    self.http,
                    "end_session",
                    {"checkpoint": CHECKPOINT, "session_id": self.session_id},
                )
        except (ProviderError, ValueError):
            pass
        finally:
            self.http.close()


class DreamSO101(DreamEEFSession):
    decode = staticmethod(targets)

    def __init__(self, scene, key):
        super().__init__(scene, key)
        self.blank = jpeg(np.zeros((176, 320, 3), dtype=np.uint8), SIZE).split(",", 1)[
            1
        ]
        m = scene.model
        self.site = m.site("dream_tcp").id
        self.dofs = [m.joint(n).dofadr[0] for n in JOINTS]
        self.actuators = [m.actuator(n).id for n in JOINTS]
        self.limits = m.actuator_ctrlrange[self.actuators]
        self.grip_limit = float(m.actuator("gripper").ctrlrange[1])

    def camera_pair(self):
        return tuple(
            self.scene.image(cam, SIZE).split(",", 1)[1]
            for cam in ("overhead", "wrist_cam")
        )

    def observation(self, prompt, window):
        d = self.scene.data
        tool = d.site("dream_tcp")  # Fixed base is the world origin.
        opening = float(np.clip(d.joint("gripper").qpos[0] / self.grip_limit, 0, 1))
        # The base policy is bimanual. The absent left arm is parked and its camera
        # is masked; only the right EEF trajectory can drive the simulated arm.
        return {
            "prompt": prompt,
            "embodiment": "other_embodiment",
            "state.right_arm": [0.0] * 6,
            "state.left_arm": [0.0] * 6,
            "state.right_eef_xyz": tool.xpos.tolist(),
            "state.right_eef_rot6": tool.xmat.reshape(3, 3)[:, :2].T.ravel().tolist(),
            "state.right_grip": [opening],
            "state.right_gripper": [opening],
            "state.left_eef_xyz": [0.0, 0.0, 0.2],
            "state.left_eef_rot6": [1, 0, 0, 0, 1, 0],
            "state.left_grip": [1.0],
            "state.left_gripper": [1.0],
            "video.overhead": [pair[0] for pair in window],
            "video.wrist_r": [pair[1] for pair in window],
            "video.wrist_l": [self.blank] * len(window),
        }

    def move(self, position, rotation, opening):
        m, d = self.scene.model, self.scene.data
        tool = d.site("dream_tcp")
        linear, angular = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, linear, angular, self.site)
        # Position has priority on this 5-DoF arm. A small rotation weight
        # leaves the unattainable sixth constraint soft near singularities.
        weight = 0.045
        jac = np.vstack((linear[:, self.dofs], weight * angular[:, self.dofs]))
        angle = Rotation.from_matrix(rotation @ tool.xmat.reshape(3, 3).T).as_rotvec()
        error = np.r_[position - tool.xpos, weight * angle]
        delta = np.linalg.solve(jac.T @ jac + 0.02**2 * np.eye(5), jac.T @ error)
        measured = np.array([d.joint(n).qpos[0] for n in JOINTS])
        command = d.ctrl[self.actuators]
        d.ctrl[self.actuators] = np.clip(
            command + np.clip(measured + delta - command, -0.1, 0.1),
            self.limits[:, 0],
            self.limits[:, 1],
        )
        d.actuator("gripper").ctrl[0] = opening * self.grip_limit
        dt = m.opt.timestep
        steps = round((self.ticks + 1) / (30 * dt)) - round(self.ticks / (30 * dt))
        mujoco.mj_step(m, d, nstep=steps)
