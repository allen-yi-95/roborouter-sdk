import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from roborouter.playground.studio import Studio


class LiveViewTests(unittest.TestCase):
    def test_export_drag_and_stream_the_same_simulation(self):
        studio = Studio()
        self.addCleanup(studio.close)
        for hardware, fruit in (("ur5e", "red_block"), ("so101", "apple")):
            studio.reset(hardware, 0)
            model, data = studio.physics()
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "scene.mjb"
                path.write_bytes(studio.model_binary())
                self.assertEqual(
                    mujoco.MjModel.from_binary_path(str(path)).nq, model.nq
                )
            before = data.body(fruit).xpos.copy()
            old_revision, old_cameras = studio.version, studio.cameras
            studio.place(fruit, [0.035, -0.015])
            self.assertNotEqual(studio.version, old_revision)
            self.assertNotEqual(studio.cameras, old_cameras)
            np.testing.assert_allclose(
                data.body(fruit).xpos[:2], before[:2] + [0.035, -0.015]
            )
            times = []

            def sample():
                frame = studio.live_frame()
                self.assertEqual(frame["qpos"], data.qpos.tolist())
                self.assertIn("wrist", frame["cameras"])
                times.append(frame["time"])

            studio.step("script", "offline", on_frame=sample)
            self.assertGreater(len(times), 1)
            self.assertTrue(np.all(np.diff(times) > 0))
            with self.assertRaises(ValueError):
                studio.place(fruit, [0.01, 0.0])
