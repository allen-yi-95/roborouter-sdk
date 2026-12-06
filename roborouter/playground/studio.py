"""Browser and CLI control of local physics and provider predictions."""

import os

import mujoco
import numpy as np
from uuid import uuid4

from ..contracts import MODELS
from ..http_models import UpstreamUnavailable
from ..sdk import RoboRouter
from .dream_so101 import DreamSO101
from .render_scene import display_pose
from .bench import Bench
from .transfer import DreamDualArm, Transfer
from .arm_scene import CHAINS
from .props import CATALOG, body_name, default_assets, selection
from .hardware import HARDWARE, JointScene


class PlacementError(ValueError):
    """A user-facing placement constraint without provider data."""


class Studio:
    def __init__(self):
        self.dream = None
        self.transfer = None
        self.scene = None
        self.hardware = None
        self.reset("ur5e", 0)

    def reset(self, hardware, seed, assets=None):
        if (
            not isinstance(hardware, str)
            or hardware not in HARDWARE
            or type(seed) is not int
            or not 0 <= seed < 10
        ):
            raise ValueError("Unknown hardware or layout")
        if assets is not None:
            ids = selection(assets)
        elif hardware == self.hardware:
            ids = self.assets
        else:
            ids = default_assets(hardware)
        if hardware != self.hardware or ids != self.assets:
            new = None
            if hardware == "ur5e":
                new = Bench(assets=ids)
            else:
                new = JointScene(hardware, ids)
            self.close_policy()
            if self.scene:
                self.scene.close()
            self.scene = new
            self.scene_id = uuid4().hex
        self.close_policy()
        self.assets = ids
        if self.scene:
            self.scene.reset(seed)
        self.hardware, self.seed = hardware, seed
        self.turn, self.frames, self.placements = 0, [], {}
        self.max_turns = 12
        self.model, self.prompt, self.active = None, None, True
        self.version = uuid4().hex
        self.refresh()

    def refresh(self):
        if isinstance(self.scene, Bench):
            view = self.scene.view()
            self.cameras = {k: view[k] for k in ("overview", "wrist")}
            self.frames, self.placements = view["frames"], view["placements"]
        else:
            self.cameras = self.scene.views() if self.scene else {}

    def physics(self):
        if isinstance(self.scene, Bench):
            return self.scene.sim.m, self.scene.sim.d
        return self.scene.model, self.scene.data

    def movable(self):
        if not self.scene or self.turn or not self.active:
            return {}
        model, _ = self.physics()
        names = [body_name(self.hardware, key) for key in self.assets]
        return {
            name: np.flatnonzero(model.geom_bodyid == model.body(name).id).tolist()
            for name in names
        }

    def place(self, name, delta):
        if not isinstance(name, str) or name not in self.movable():
            raise PlacementError("Reset the scene before moving a prop.")
        if (
            not isinstance(delta, list)
            or len(delta) != 2
            or not all(
                type(v) in (int, float) and np.isfinite(v) and abs(v) <= 2
                for v in delta
            )
        ):
            raise PlacementError("Keep the prop on the tabletop.")
        model, data = self.physics()
        joint_id = model.body(name).jntadr[0]
        q = model.jnt_qposadr[joint_id]
        v = model.jnt_dofadr[joint_id]
        xy = data.qpos[q : q + 2] + delta
        if self.hardware == "ur5e":
            outside = not (-0.9 <= xy[0] <= 0.9 and -1.15 <= xy[1] <= 0.35)
        else:
            outside = np.any(np.abs(xy) > 1)
        if outside:
            raise PlacementError("Keep the prop on the tabletop.")
        original = data.qpos[q : q + 2].copy()
        data.qpos[q : q + 2] = xy
        mujoco.mj_forward(model, data)
        moving = model.body(name).id
        for contact in data.contact:
            bodies = model.geom_bodyid[contact.geom]
            if moving in bodies and 0 not in bodies and contact.dist < -0.002:
                data.qpos[q : q + 2] = original
                mujoco.mj_forward(model, data)
                raise PlacementError(
                    "Choose a clear spot beside the other props and robot."
                )
        data.qvel[v : v + 6] = 0
        mujoco.mj_forward(model, data)
        if isinstance(self.scene, Bench):
            sim = self.scene.sim
            self.scene.frame = sim.tick(sim.snapshot(), [], self.seed)
        self.refresh()
        self.version = uuid4().hex

    def model_binary(self):
        model, _ = self.physics()
        buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, buffer=buffer)
        return buffer.tobytes()

    def live_frame(self):
        _, data = self.physics()
        if isinstance(self.scene, Bench):
            from .tabletop import jpeg

            sim = self.scene.sim
            cameras = {
                name: jpeg(sim.image(cam), (480, 270))
                for name, cam in (("overview", "overview"), ("wrist", "wrist_rgb"))
            }
        else:
            cameras = self.scene.views()
        return dict(
            qpos=data.qpos.tolist(),
            pose=display_pose(data),
            time=float(data.time),
            cameras=cameras,
        )

    def view(self):
        return dict(
            hardware=self.hardware,
            qpos=self.physics()[1].qpos.tolist() if self.scene else [],
            pose=display_pose(self.physics()[1]) if self.scene else None,
            engine=mujoco.__version__,
            scene_id=self.scene_id,
            assets=list(self.assets),
            catalog={k: {"label": p.label, "kind": p.kind} for k, p in CATALOG.items()},
            movable=self.movable(),
            hardware_options=HARDWARE,
            models={
                k: {"env": v.env, "configured": bool(os.getenv(v.env))}
                for k, v in MODELS.items()
            },
            turn=self.turn,
            max_turns=self.max_turns,
            seed=self.seed,
            active=self.active,
            model=self.model,
            prompt=self.prompt,
            version=self.version,
            cameras=self.cameras,
            frames=self.frames,
            placements=self.placements,
        )

    def step(self, model, prompt, api_key=None, provider_model=None, *, max_turns=None, on_frame=None):
        if max_turns is not None:
            if type(max_turns) is not int or max_turns < 1:
                raise ValueError("Enter a positive whole number of turns.")
            if self.turn and self.max_turns != max_turns:
                raise ValueError("Reset before changing the turn limit.")
        if not self.active or not self.scene or self.turn >= self.max_turns:
            raise ValueError("Reset the scene to run another turn.")
        if model != "script" and model not in MODELS:
            raise ValueError("Unknown provider model.")
        if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 1024:
            raise ValueError("Enter an instruction.")
        if self.model and (model, prompt) != (self.model, self.prompt):
            raise ValueError("Reset before changing model or instruction.")
        connected = isinstance(self.scene, Bench) and self.scene.session is not None
        connected = (
            connected
            or self.dream is not None
            or (self.transfer and self.transfer.poke)
        )
        if model != "script" and not (
            connected or api_key or os.getenv(MODELS[model].env)
        ):
            raise ValueError("Enter the provider key or set the environment variable.")
        self.version = uuid4().hex
        physics = self.scene.sim if isinstance(self.scene, Bench) else self.scene
        if max_turns is not None:
            self.max_turns = max_turns
        if isinstance(self.scene, Bench):
            self.scene.max_turns = self.max_turns
        physics.on_frame = on_frame
        try:
            dedicated = (model == "poke-aurora" and self.hardware == "ur5e") or (
                model == "dream-1" and (self.hardware in ("so101", "yam") or self.hardware in CHAINS)
            )
            if model != "script" and not dedicated:
                if self.transfer is None:
                    self.transfer = Transfer(self.scene, self.hardware, model)
                self.frames = self.transfer.turn(
                    prompt, api_key, provider_model, on_frame
                )
            elif isinstance(self.scene, Bench):
                mode = "script" if model == "script" else "poke"
                self.scene.step(
                    mode, prompt, api_key=api_key, provider_model=provider_model
                )
            elif model == "script":
                self.frames = self.scene.offline_turn(self.turn)
            elif self.hardware == "so101" or self.hardware in CHAINS:
                if self.dream is None:
                    controller = DreamSO101 if self.hardware == "so101" else DreamDualArm
                    self.dream = controller(
                        self.scene, api_key or os.environ[MODELS[model].env]
                    )
                self.frames = self.dream.turn(prompt)
            else:
                result = RoboRouter({model: api_key}).infer(
                    model=model,
                    instruction=prompt,
                    observation=self.scene.dream_observation(),
                )
                self.frames = self.scene.apply_dream(result.actions)
            self.model, self.prompt = model, prompt
            self.turn += 1
            self.active = self.turn < self.max_turns
            self.refresh()
            if not self.active:
                self.close_policy()
        except UpstreamUnavailable:
            # Dream returned no action chunk. A manual retry can observe the
            # same local scene, using the existing session after a completed turn.
            if self.turn == 0:
                self.close_policy()
            raise
        except Exception:
            self.active = False
            self.close_policy()
            raise
        finally:
            physics.on_frame = None

    def predict(self, model, prompt, observation, key, provider_model=None):
        if model not in MODELS:
            raise ValueError("Unknown provider model.")
        self.version = uuid4().hex
        result = RoboRouter({model: key}).infer(
            model=model,
            instruction=prompt,
            observation=observation,
            provider_model=provider_model,
        )
        return {
            "channels": result.action_spec.channels,
            "units": result.action_spec.units,
            "frame": result.action_spec.frame,
            "actions": result.actions,
        }

    def close_policy(self):
        if self.transfer is not None:
            transfer, self.transfer = self.transfer, None
            transfer.close()
        if self.dream is not None:
            self.dream.close()
            self.dream = None

    def stop(self):
        self.close_policy()
        if isinstance(self.scene, Bench):
            self.scene.stop()
        self.active = False
        self.version = uuid4().hex

    def close(self):
        self.close_policy()
        if self.scene:
            self.scene.close()
