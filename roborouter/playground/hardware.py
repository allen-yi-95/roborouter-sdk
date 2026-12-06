"""Local scenes and the model contracts they can actually execute."""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..contracts import MODELS
from .install_assets import install_hardware
from .arm_scene import CHAINS, add_dual_arm
from .profiles import HARDWARE
from .tabletop import jpeg
from .props import CATALOG, add_props, default_assets


ASSETS = {
    "so101": ("robotstudio_so101", "so101.xml"),
    "yam": ("i2rt_yam", "yam.xml"),
    "fr3": ("franka_fr3", "fr3.xml"),
}
SIDES = ("right", "left")

ROOM = """<mujoco>
<option timestep="0.002" integrator="implicitfast"/>
<visual><global offwidth="640" offheight="360"/><headlight diffuse=".42 .42 .42" ambient=".22 .22 .22"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1=".29 .36 .31" rgb2=".72 .75 .70" width="256" height="1536"/></asset>
<worldbody>
  <light pos=".4 -.5 1.6" dir="-.2 .3 -1" directional="true" diffuse=".60 .60 .60"/>
  <geom name="table" type="box" pos=".17 0 -.035" size="1.25 1.15 .035" rgba=".59 .63 .56 1"/>
  <camera name="overhead" pos=".22 0 .95" xyaxes="0 1 0 -1 0 0" fovy="53"/>
</worldbody></mujoco>"""


class JointScene:
    def __init__(self, hardware, assets=None):
        self.assets = default_assets(hardware) if assets is None else assets
        xml = ET.fromstring(ROOM)
        add_props(xml, hardware, self.assets)
        self.on_frame = None
        self.hardware = hardware
        self.dual = hardware == "yam" or hardware in CHAINS
        if hardware in CHAINS:
            add_dual_arm(xml, hardware)
        room = mujoco.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
        if hardware in ASSETS:
            self.attach_menagerie(room, hardware)
        self.model = room.compile()
        self.data = mujoco.MjData(self.model)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.15, 0, 0.2 if hardware != "fr3" else 0.45]
        self.camera.distance = {"so101": 0.85, "fr3": 1.95}.get(hardware, 1.55)
        self.camera.azimuth = 132
        self.camera.elevation = -22
        self.renderer = mujoco.Renderer(self.model, height=360, width=640)
        self.reset(0)

    @staticmethod
    def attach_menagerie(room, hardware):
        folder, filename = ASSETS[hardware]
        root = install_hardware(folder)
        for side in SIDES if hardware == "yam" else ("",):
            arm = mujoco.MjSpec.from_file(str(root / filename))
            arm.meshdir = str(root / "assets")
            if hardware == "so101":
                # Dream Labs SO-101 tool convention: z points down the fingers,
                # x points across the jaws in the closing direction.
                arm.body("gripper").add_site(
                    name="dream_tcp",
                    pos=[-0.0097, -0.0002, -0.09653],
                    quat=[0, 0, 1, 0],
                    group=4,
                )
            if hardware == "fr3":
                hand_root = install_hardware("franka_emika_panda")
                hand = mujoco.MjSpec.from_file(str(hand_root / "hand.xml"))
                hand.meshdir = str(hand_root / "assets")
                hand.body("hand").add_site(name="tcp", pos=[0, 0, 0.103], group=4)
                # Aim an offset wrist camera at the space between the open fingers.
                hand.body("hand").add_camera(
                    name="wrist", pos=[0, -0.065, 0.035],
                    xyaxes=[1, 0, 0, 0, -0.72, 0.69], fovy=90,
                )
                arm.attach(hand, prefix="hand_", site=arm.site("attachment_site"))
            if side:
                arm.body("link_6").add_camera(
                    name="wrist", pos=[0, -0.04, 0.045], quat=[0, 1, 0, 0], fovy=80
                )
            offset = {"right": -0.22, "left": 0.22, "": 0}[side]
            room.attach(
                arm,
                prefix=side + "_" if side else "",
                frame=room.worldbody.add_frame(pos=[0, offset, 0]),
            )

    def reset(self, seed):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if self.hardware in CHAINS:
            for side in SIDES:
                for i, rest in enumerate(CHAINS[self.hardware][side + "_home"], 1):
                    name = f"{side}_joint{i}"
                    mrange = m.joint(name).range
                    d.joint(name).qpos[0] = d.actuator(name).ctrl[0] = np.clip(rest, *mrange)
                for pad in ("left", "right"):
                    name = f"{side}_{pad}_finger"
                    d.joint(name).qpos[0] = d.actuator(name).ctrl[0] = .04
        elif self.hardware == "yam":
            for side in SIDES:
                for i, q in enumerate([0, 1.047, 1.047, 0, 0, 0], 1):
                    joint = side + "_joint" + str(i)
                    d.joint(joint).qpos[0] = q
                    d.actuator(joint).ctrl[0] = q
        elif self.hardware == "so101":
            for name, q in zip(
                (
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow_flex",
                    "wrist_flex",
                    "wrist_roll",
                    "gripper",
                ),
                (0.0, -0.838, 0.74, 1.145, 0.0, 1.2),
            ):
                d.joint(name).qpos[0] = q
                d.actuator(name).ctrl[0] = q
        elif m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        if self.hardware == "fr3":
            for name in ("hand_finger_joint1", "hand_finger_joint2"):
                d.joint(name).qpos[0] = m.joint(name).range[1]
            d.actuator("hand_actuator8").ctrl[0] = m.actuator("hand_actuator8").ctrlrange[1]
        # Robot keyframes may omit the free props preceding the attached arms.
        rng = np.random.default_rng(seed)
        for key in self.assets:
            adr = m.jnt_qposadr[m.body(key).jntadr[0]]
            d.qpos[adr : adr + 7] = m.qpos0[adr : adr + 7]
            if seed and CATALOG[key].kind == "object":
                d.qpos[adr : adr + 2] += rng.uniform(-0.008, 0.008, 2)
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, nstep=120)
        mujoco.mj_forward(m, d)
        self.home = d.ctrl.copy()

    def image(self, camera, size=(640, 360)):
        self.renderer.update_scene(self.data, camera=camera)
        return jpeg(self.renderer.render(), size)

    def views(self):
        views = {
            "overview": self.image(self.camera),
            "overhead": self.image("overhead"),
        }
        if self.dual:
            for side in SIDES:
                views[side + "_wrist"] = self.image(side + "_wrist")
        if self.hardware == "so101":
            views["wrist"] = self.image("wrist_cam")
        if self.hardware == "fr3":
            views["wrist"] = self.image("hand_wrist")
        return views

    def offline_turn(self, turn):
        frames = []
        for i in range(12):
            phase = math.pi * (turn + (i + 1) / 12)
            self.data.ctrl[0] = self.home[0] + 0.27 * math.sin(phase)
            mujoco.mj_step(self.model, self.data, nstep=16)
            frames.append(self.image(self.camera, (480, 270)))
            if self.on_frame:
                self.on_frame()
        return frames

    def dream_observation(self):
        state, eef = [], {}
        size = MODELS["dream-1"].size
        images = {"overhead": self.image("overhead", size)}
        for side, camera_role in zip(SIDES, ("wrist_r", "wrist_l")):
            prefix = side + "_"
            state.extend(
                float(self.data.joint(prefix + "joint" + str(i)).qpos[0])
                for i in range(1, 7)
            )
            # Menagerie's fingers slide inward from their open position.
            state.append(
                float(
                    np.clip(
                        1
                        - self.data.joint(prefix + "left_finger").qpos[0]
                        / self.model.joint(prefix + "left_finger").range[1],
                        0,
                        1,
                    )
                )
            )
            base = self.data.body(prefix + "arm")
            tool = self.data.site(prefix + "grasp_site")
            rot = base.xmat.reshape(3, 3).T
            orientation = rot @ tool.xmat.reshape(3, 3)
            eef[side] = {
                "position": (rot @ (tool.xpos - base.xpos)).tolist(),
                "rotation_6d": orientation[:, :2].T.ravel().tolist(),
            }
            images[camera_role] = self.image(prefix + "wrist", size)
        return {"state": state, "eef": eef, "images": images}

    def apply_dream(self, actions):
        frames = []
        for i, row in enumerate(actions):
            for offset, side in zip((0, 7), SIDES):
                for j in range(6):
                    self.data.actuator(f"{side}_joint{j + 1}").ctrl[0] = row[offset + j]
                self.data.actuator(side + "_gripper").ctrl[0] = (
                    1 - row[offset + 6]
                ) * self.model.joint(side + "_left_finger").range[1]
            # Absolute targets at 30 Hz on a 2 ms world clock.
            count = round((i + 1) / 30 / self.model.opt.timestep) - round(
                i / 30 / self.model.opt.timestep
            )
            mujoco.mj_step(self.model, self.data, nstep=count)
            if i % max(1, math.ceil(len(actions) / 10)) == 0:
                frames.append(self.image(self.camera, (480, 270)))
                if self.on_frame:
                    self.on_frame()
        return frames

    def close(self):
        self.renderer.close()
