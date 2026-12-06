import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from roborouter.contracts import validate
from roborouter.playground.studio import Studio
from roborouter.playground.arm_scene import CHAINS
from roborouter.playground.transfer import Arm
from roborouter.sdk import Prediction
from roborouter.contracts import MODELS


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.s = Studio()
        self.addCleanup(self.s.close)

    def test_franka_hand_lifts_and_releases_a_free_block(self):
        self.s.reset("fr3", 0, ["block"])
        scene = self.s.scene
        arm = Arm(scene, "fr3")
        model, data = scene.model, scene.data
        # Place the block on the tabletop within a comfortable vertical reach.
        address = model.jnt_qposadr[model.body("block").jntadr[0]]
        data.qpos[address : address + 2] = [0.47, 0]
        mujoco.mj_forward(model, data)
        rotation = np.diag([1., -1., -1.])

        def move(height, opening, ticks):
            target = np.array([0.47, 0, height])
            for _ in range(ticks):
                pos, _ = arm.pose()
                delta = target - pos
                scale = min(1, 0.008 / max(0.0001, np.linalg.norm(delta)))
                arm.set_pose(pos + scale * delta, rotation)
                arm.set_opening(opening)
                mujoco.mj_step(model, data, nstep=10)
                mujoco.mj_forward(model, data)

        self.assertGreater(arm.opening(), 0.95)
        move(0.13, 1, 550)
        move(0.021, 1, 380)
        move(0.021, 0, 100)
        move(0.20, 0, 450)
        self.assertGreater(data.body("block").xpos[2], 0.15)
        self.assertAlmostEqual(arm.opening() * 0.08, 0.036, delta=0.004)
        move(0.20, 1, 100)
        self.assertGreater(arm.opening(), 0.95)
        self.assertLess(data.body("block").xpos[2], 0.005)

    def test_poke_uses_real_wrist_state_and_acknowledges_on_all_trial_arms(self):
        for hardware in ("so101", "yam", "fr3", *CHAINS):
            with self.subTest(hardware=hardware), patch(
                "roborouter.playground.transfer.PokeSession"
            ) as provider:
                self.s.reset(hardware, 0)
                session = provider.return_value.__enter__.return_value

                def action(prompt, state, image):
                    validate(
                        "poke-aurora",
                        prompt,
                        {"state": state, "images": {"wrist": image}},
                    )
                    self.assertTrue(np.isfinite(state).all())
                    row = state.copy()
                    row[2] += 0.015
                    return [row] * 6

                session.infer.side_effect = action
                self.s.step("poke-aurora", "lift", "fixture", "chosen-mono")
                np.testing.assert_allclose(
                    session.infer.call_args.args[1][:3], [-0.13, -0.46, 0.49]
                )
                self.assertAlmostEqual(abs(session.infer.call_args.args[1][4]), 1.0)
                self.assertTrue(self.s.frames)
                session.acknowledge.assert_called_with(6)
                arm = self.s.transfer.right
                before = arm.pose()[0]
                self.s.step("poke-aurora", "lift")
                self.assertGreater(arm.pose()[0][2], before[2])
                provider.assert_called_once_with("fixture", "chosen-mono")
                self.s.stop()
                session.__exit__.assert_called_once()

    def test_joint_and_cartesian_transfer_contracts(self):
        for hw in ("ur5e", "so101", "yam", "fr3", *CHAINS):
            for model in ("dream-1", "dm05", "wall-oss-1.0"):
                if model == "dream-1" and hw in ("so101", "yam", *CHAINS):
                    continue
                with self.subTest(hardware=hw, model=model), patch(
                    "roborouter.playground.transfer.RoboRouter"
                ) as sdk:
                    self.s.reset(hw, 0)

                    def predict(*, model, instruction, observation):
                        state, _ = validate(model, instruction, observation)
                        row = state.copy()
                        row[0 if model != "dm05" else 7] += 0.025
                        return Prediction([row] * 3, MODELS[model], "not_needed")

                    sdk.return_value.infer.side_effect = predict
                    self.s.step(model, "move", "fixture")
                    self.assertEqual(self.s.turn, 1)
                    self.assertTrue(self.s.frames)
                    arm = self.s.transfer.right
                    self.assertTrue(np.isfinite(arm.d.qpos).all())
                    self.assertTrue(np.all(arm.d.ctrl[arm.act] >= arm.limits[:, 0]))
                    self.assertTrue(np.all(arm.d.ctrl[arm.act] <= arm.limits[:, 1]))

    def test_dream_eef_on_each_simplified_arm_pair(self):
        for hw in CHAINS:
            with self.subTest(hw=hw), patch("roborouter.playground.dream_so101.post") as post:
                self.s.reset(hw, 0)

                def predict(client, path, body):
                    if path == "end_session":
                        return {}
                    obs = body["observation"]
                    self.assertEqual(obs["embodiment"], "other_embodiment")
                    parts = {}
                    for side in ("right", "left"):
                        prefix = f"state.{side}_"
                        xyz = obs[prefix + "eef_xyz"].copy()
                        xyz[2] += .012
                        for name, target in (("eef_xyz", xyz), ("eef_rot6", obs[prefix + "eef_rot6"]), ("grip", [.2])):
                            parts[f"action.{side}_{name}"] = [target] * 5
                    self.assertTrue(obs["video.wrist_l"] != obs["video.wrist_r"], "Each wrist should see its own tabletop view")
                    # Source arm ranges are in radians.
                    self.assertGreater(np.ptp(self.s.scene.model.joint("right_joint1").range), 1.0)
                    return {"session_id": "test", "status": {"code": "DA-0000"}, "actions": {"per_key": parts}}

                post.side_effect = predict
                self.s.step("dream-1", "Lift both hands", "test")
                self.assertEqual(self.s.turn, 1)
                self.assertTrue(self.s.frames)
                for side in ("right", "left"):
                    self.assertAlmostEqual(self.s.scene.data.actuator(side+"_left_finger").ctrl[0], .008)
                self.s.stop()
