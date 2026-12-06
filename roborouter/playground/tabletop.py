"""A simulation-only worker. Each tick starts from the caller's exact checkpoint."""
import base64
import io
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from .simulation import Simulation
from .build_scene import build


from .props import CATALOG, add_props, body_name, default_assets, placements


def tabletop_model(ids):
    root = ET.parse(build()).getroot()
    world = root.find("worldbody")
    world.remove(world.find("body[@name='red_block']"))
    world.remove(world.find("geom[@name='target']"))
    ET.SubElement(world, "camera", name="transfer_overhead", pos="0 -.52 .95", xyaxes="1 0 0 0 1 0", fovy="55")
    add_props(root, "ur5e", ids)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def jpeg(image, size):
    result = io.BytesIO()
    Image.fromarray(image).resize(size, Image.Resampling.BILINEAR).save(result, 'JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(result.getvalue()).decode()


class Tabletop(Simulation):
    # Reuse the calibrated robot's IK, servos, proprioception and fisheye camera.
    # Keep the signed legacy demonstration and its source fingerprint intact.
    def __init__(self, assets=None):
        self.on_frame = None
        baseline = Simulation(render=False)
        self.__dict__.update(baseline.__dict__)
        self.assets = default_assets("ur5e") if assets is None else assets
        self.m = tabletop_model(self.assets)
        self.m.actuator_gainprm[:] = baseline.m.actuator_gainprm
        self.m.actuator_biasprm[:] = baseline.m.actuator_biasprm
        self.d, self.scratch = mujoco.MjData(self.m), mujoco.MjData(self.m)
        for name in ('qpos','qvel'):
            # Copy only the arm and gripper state preceding the first free object.
            count = int(getattr(baseline.m, 'jnt_qposadr' if name == 'qpos' else 'jnt_dofadr')[baseline.m.joint('block_free').id])
            getattr(self.d,name)[:count] = getattr(baseline.d,name)[:count]
        self.d.ctrl[:] = baseline.d.ctrl
        self.block = next((self.m.body(body_name("ur5e", k)).id for k in self.assets if CATALOG[k].kind == "object"), 0)
        self.site = self.m.site('flange_site').id
        self.renderer = mujoco.Renderer(self.m,height=360,width=640)
        self.cube_renderer = mujoco.Renderer(self.m,height=512,width=512)
        self._prepare_fisheye()
        for _ in range(600):
            self._step()
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.initial = self.snapshot()

    def snapshot(self):
        data = np.empty(mujoco.mj_stateSize(self.m, self.state_spec))
        mujoco.mj_getState(self.m,self.d,data,self.state_spec)
        return data.tolist()

    def tick(self, checkpoint, actions, layout_seed=0):
        state = np.asarray(self.initial if checkpoint is None else checkpoint, dtype=float)
        if state.shape != (len(self.initial),) or not np.all(np.isfinite(state)):
            raise ValueError('invalid_checkpoint')
        mujoco.mj_setState(self.m,self.d,state,self.state_spec)
        mujoco.mj_forward(self.m,self.d)
        if isinstance(layout_seed, bool) or not isinstance(layout_seed, int) or not 0 <= layout_seed < 10:
            raise ValueError('invalid_layout_seed')
        if checkpoint is None and layout_seed:
            rng = np.random.default_rng(layout_seed)
            for key in self.assets:
                if CATALOG[key].kind != "object":
                    continue
                name = body_name("ur5e", key)
                joint = self.m.body_jntadr[self.m.body(name).id]
                address = self.m.jnt_qposadr[joint]
                self.d.qpos[address:address+2] += rng.uniform(-.008, .008, size=2)
            mujoco.mj_forward(self.m, self.d)
            for _ in range(80):
                self._step()
        frames = []
        if len(actions) > 512:
            raise ValueError('too_many_actions')
        for i, row in enumerate(actions):
            values = np.asarray(row,dtype=float)
            if values.shape != (8,) or not np.all(np.isfinite(values)) or abs(np.linalg.norm(values[3:7])-1) > .02:
                raise ValueError('invalid_actions')
            self.action(values)
            if (i+1) % max(3,math.ceil(len(actions)/10)) == 0:
                frames.append(jpeg(self.image('overview'),(480,270)))
                if self.on_frame:
                    self.on_frame()
        # Report what happened in the world independently of the language prompt.
        checkpoint = self.snapshot()
        placements = self.placements()
        if placements and float(self.state()[7]) > .6:
            for _ in range(600):
                self._step()
            stable = self.placements()
            placements = {k:v for k,v in placements.items() if stable.get(k)==v}
            mujoco.mj_setState(self.m,self.d,np.asarray(checkpoint),self.state_spec)
            mujoco.mj_forward(self.m,self.d)
        else:
            placements = {}
        return dict(checkpoint=checkpoint,state=self.state().tolist(),
                    wrist=jpeg(self.image(),(640,360)), overview=jpeg(self.image('overview'),(640,360)),
                    frames=frames, placements=placements)

    def placements(self):
        return placements(self.m, self.d, self.assets, "ur5e")
