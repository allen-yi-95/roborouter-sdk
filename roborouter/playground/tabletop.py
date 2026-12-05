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


def geom(parent, **attrs):
    return ET.SubElement(parent, 'geom', attrs)


def tabletop_model():
    root = ET.parse(build()).getroot()
    world = root.find('worldbody')
    apple = world.find("body[@name='red_block']")
    apple.attrib.update(pos='-.10 -.52 .036')
    apple.find('geom').attrib.update(type='ellipsoid', size='.029 .028 .031', rgba='.81 .065 .045 1')
    geom(apple, type='capsule', fromto='0 0 .026 .003 0 .039', size='.0025', rgba='.24 .14 .06 1', mass='.0001')
    world.remove(world.find("geom[@name='target']"))
    pear = ET.SubElement(world, 'body', name='pear', pos='-.23 -.45 .034')
    ET.SubElement(pear, 'freejoint')
    geom(pear, type='ellipsoid', size='.027 .026 .031', mass='.045', rgba='.56 .72 .15 1')
    geom(pear, type='ellipsoid', size='.016 .016 .023', pos='0 0 .03', mass='.014', rgba='.56 .72 .15 1')
    banana = ET.SubElement(world, 'body', name='banana', pos='-.08 -.68 .025')
    ET.SubElement(banana, 'freejoint')
    for segment in ['-.05 .012 .008 -.02 0 0','-.02 0 0 .02 0 0','.02 0 0 .05 .018 .008']:
        geom(banana, type='capsule', fromto=segment, size='.012', mass='.013', rgba='.95 .74 .06 1')
    for label, y, radius, height, color in [
        ('plate', -.52, .077, .007, '.81 .86 .91 1'), ('bowl', -.71, .060, .024, '.15 .49 .44 1')
    ]:
        dish = ET.SubElement(world,'body',name=label,pos=f'.13 {y} 0')
        geom(dish,type='cylinder',size=f'{radius} .003',pos='0 0 .003',rgba=color)
        for i in range(20):
            a, b = (i*math.tau/20, (i+1)*math.tau/20)
            coords = [radius*math.cos(a),radius*math.sin(a),height,radius*math.cos(b),radius*math.sin(b),height]
            geom(dish,type='capsule',fromto=' '.join(map(str,coords)),size='.008',rgba=color)
            if label == 'bowl':
                geom(dish,type='capsule',fromto=' '.join(map(str,[*coords[:2],.009,*coords[3:5],.009])),size='.009',rgba=color)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def jpeg(image, size):
    result = io.BytesIO()
    Image.fromarray(image).resize(size, Image.Resampling.BILINEAR).save(result, 'JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(result.getvalue()).decode()


class Tabletop(Simulation):
    # Reuse the calibrated robot's IK, servos, proprioception and fisheye camera.
    # Keep the signed legacy demonstration and its source fingerprint intact.
    def __init__(self):
        self.on_frame = None
        baseline = Simulation(render=False)
        self.__dict__.update(baseline.__dict__)
        self.m = tabletop_model()
        self.m.actuator_gainprm[:] = baseline.m.actuator_gainprm
        self.m.actuator_biasprm[:] = baseline.m.actuator_biasprm
        self.d, self.scratch = mujoco.MjData(self.m), mujoco.MjData(self.m)
        for name in ('qpos','qvel'):
            # Copy only the arm and gripper state preceding the first free object.
            count = int(getattr(baseline.m, 'jnt_qposadr' if name == 'qpos' else 'jnt_dofadr')[baseline.m.joint('block_free').id])
            getattr(self.d,name)[:count] = getattr(baseline.d,name)[:count]
        self.d.ctrl[:] = baseline.d.ctrl
        self.block = self.m.body('red_block').id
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
            for name in ('red_block', 'pear', 'banana'):
                joint = self.m.body_jntadr[self.m.body(name).id]
                address = self.m.jnt_qposadr[joint]
                self.d.qpos[address:address+2] += rng.uniform(-.018, .018, size=2)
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
        placements = {}
        for fruit, name in [('apple','red_block'),('pear','pear'),('banana','banana')]:
            pos = self.d.xpos[self.m.body(name).id]
            for target, radius in [('plate',.065),('bowl',.048)]:
                delta = pos - self.d.xpos[self.m.body(target).id]
                if np.linalg.norm(delta[:2]) < radius and .009 < delta[2] < .085:
                    placements[fruit] = target
        return placements
