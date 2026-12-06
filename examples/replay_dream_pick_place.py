"""Replay a recorded Dream-1 pick-and-place with the Dream Labs YAM simulator.

Pass the yam_mujoco example directory from dreamlabs 1.0.47 (its assets are
required). No key or model requests are needed. The fixture contains joint
targets from a real two-stage Dream run. The local gripper holds its closing
pressure during transport. Arm targets are always the provider's.
"""

import argparse
import gzip
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


def scene(example):
    sys.path.insert(0, str(example.resolve()))
    import yam_env

    # Restore the station head-camera calibration in the vendor example.
    yam_env.TOP_CAMERA_LOWER_M = 0
    yam_env.TOP_CAMERA_TILT_UP_DEG = 0
    root = ET.fromstring(yam_env.build_xml())
    world = root.find("worldbody")
    for body in list(world.findall("body")):
        name = body.get("name")
        if name in {"apple", "banana", "plate", "bottle"}:
            world.remove(body)
        elif name == "orange":
            body.set("pos", ".175 .085 .795")
        elif name == "bowl":
            body.set("pos", ".056 .004 .76")
    xml = ET.tostring(root, encoding="unicode")
    original = yam_env.build_xml
    try:
        yam_env.build_xml = lambda: xml
        return yam_env.YamEnv()
    finally:
        yam_env.build_xml = original


def contacts(env):
    m, d = env.model, env.data
    fruit = m.body("orange").id
    touched = set()
    for contact in d.contact:
        a, b = m.geom_bodyid[contact.geom]
        if fruit in (a, b):
            touched.add(m.body(b if a == fruit else a).name)
    return touched


def replay(env, chunks):
    d = env.data
    for _ in range(33):
        arms = env.state()
        env.step(arms["left"], arms["right"])
    initial = d.body("orange").xpos.copy()
    peak = initial[2]
    held = False
    for chunk in chunks:
        for left, right in zip(chunk["left"], chunk["right"], strict=True):
            target = np.array(left, dtype=float)
            if chunk["phase"] == "place":
                distance = np.linalg.norm(d.body("orange").xpos[:2] - d.body("bowl").xpos[:2])
                if distance > 0.058:
                    target[-1] = min(target[-1], 0.39)
            env.step(target, right)
            height = d.body("orange").xpos[2]
            peak = max(peak, height)
            if height - initial[2] > 0.035:
                held |= {"left_tip_left", "left_tip_right"} <= contacts(env)
        # The live acceptance check held the existing motor targets while the
        # fruit settled, before requesting the next observation.
        for _ in range(chunk.get("hold_steps", 0)):
            mujoco.mj_step(env.model, d, nstep=25)
            mujoco.mj_forward(env.model, d)
    settled = []
    for _ in range(40):
        mujoco.mj_step(env.model, d, nstep=25)
        mujoco.mj_forward(env.model, d)
        pos = d.body("orange").xpos.copy()
        if contacts(env) != {"bowl"} or np.linalg.norm(pos[:2] - d.body("bowl").xpos[:2]) >= 0.063:
            raise RuntimeError("Orange did not remain released inside the bowl")
        settled.append(pos)
    drift = max(np.linalg.norm(x - settled[-1]) for x in settled[-20:])
    if not held or drift > 0.002:
        raise RuntimeError("Grasp or settling check failed")
    return {"turns": len(chunks), "lift_cm": round((peak - initial[2]) * 100, 2),
            "bowl_contact_seconds": 2, "final_drift_mm": round(drift * 1000, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yam_example", type=Path, help="Directory containing yam_env.py and assets/")
    args = parser.parse_args()
    fixture = Path(__file__).with_name("dream_pick_place_actions.json.gz")
    with gzip.open(fixture, "rt") as file:
        chunks = json.load(file)
    env = scene(args.yam_example)
    try:
        print(json.dumps(replay(env, chunks)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
