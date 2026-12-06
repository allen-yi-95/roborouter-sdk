import unittest
from unittest.mock import patch

import numpy as np

from roborouter.contracts import validate
from roborouter.playground.studio import Studio
from roborouter.sdk import Prediction
from roborouter.contracts import MODELS


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.s = Studio()
        self.addCleanup(self.s.close)

    def test_poke_uses_real_wrist_state_and_acknowledges_on_all_trial_arms(self):
        for hardware in ("so101", "yam", "fr3"):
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
        for hw in ("ur5e", "so101", "yam", "fr3"):
            for model in ("dream-1", "dm05", "wall-oss-1.0"):
                if model == "dream-1" and hw in ("so101", "yam"):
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
