"""Build simplified dual-arm MuJoCo scenes from joint transforms in SI units."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .props import numbers

CHAINS = json.loads(Path(__file__).with_name("arm-kinematics.json").read_text())
SHELL = ".74 .78 .77 1"
JOINT = ".18 .24 .23 1"
PAD = ".11 .13 .12 1"


def add_geom(body, shape, size, color, **attrs):
    ET.SubElement(body, "geom", type=shape, size=size, rgba=color,
                  contype="2", conaffinity="1", **attrs)


def add_dual_arm(xml, profile):
    ET.SubElement(xml, "compiler", angle="radian")
    spec = CHAINS[profile]
    motors = ET.SubElement(xml, "actuator")
    for side, offset in (("right", -.23), ("left", .23)):
        chain = spec.get(side, spec["right"])
        # OpenArm supplies both shoulder mount offsets in one torso frame.
        if profile == "openarm-2":
            base, *chain = chain
            x, y, z = base["pos"]
            mount = [-x, -y, z + .45]
        else:
            mount = [0, offset, .07]
        body = ET.SubElement(xml.find("worldbody"), "body", name=side+"_arm", pos=numbers(mount))
        add_geom(body, "cylinder", ".045 .025", JOINT)
        if profile == "openarm-2":
            # The vendor torso faces the opposite direction from the tabletop.
            body = ET.SubElement(body, "body", quat="0 0 0 1")
        i = 0
        for link in chain:
            xyz = numbers(link["pos"])
            if sum(v*v for v in link["pos"]) > .0001:
                add_geom(body, "capsule", ".018", SHELL, fromto="0 0 0 "+xyz)
            body = ET.SubElement(body, "body", pos=xyz, quat=numbers(link["quat"]), gravcomp="1")
            if "axis" in link:
                i += 1
                name = f"{side}_joint{i}"
                limits = numbers(link["range"])
                ET.SubElement(body, "joint", name=name, axis=numbers(link["axis"]),
                              range=limits, damping="1.5", armature=".025")
                add_geom(body, "sphere", ".024", JOINT)
                ET.SubElement(motors, "position", name=name, joint=name, kp="140", kv="10",
                              ctrlrange=limits, forcerange="-35 35")
        # TCP +Z points out along the jaws; both pads open symmetrically.
        ET.SubElement(body, "site", name=side+"_grasp_site", size=".004", group="4")
        ET.SubElement(body, "camera", name=side+"_wrist", pos="0 -.065 -.083",
                      xyaxes="1 0 0 0 -.8 .6", fovy="75")
        add_geom(body, "box", ".049 .019 .014", JOINT, pos="0 0 -.058")
        for pad, sign in (("left", 1), ("right", -1)):
            name = f"{side}_{pad}_finger"
            finger = ET.SubElement(body, "body", pos=numbers([.0045*sign, 0, -.02]), gravcomp="1")
            ET.SubElement(finger, "joint", name=name, type="slide", axis=f"{sign} 0 0",
                          range="0 .04", damping="1")
            add_geom(finger, "box", ".004 .009 .032", PAD, friction="1.2 .02 .001")
            ET.SubElement(motors, "position", name=name, joint=name, kp="500", kv="6",
                          ctrlrange="0 .04", forcerange="-16 16")
