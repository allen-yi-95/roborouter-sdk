import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from roborouter.playground.props import CATALOG, add_props, placements
from roborouter.playground.studio import Studio


class PropTests(unittest.TestCase):
    def test_drop_into_each_open_vessel(self):
        for target in ("plate", "bowl", "tray", "basket"):
            with self.subTest(target=target):
                xml = ET.fromstring(
                    '<mujoco><asset/><worldbody><geom type="plane" size="1 1 .01"/></worldbody></mujoco>'
                )
                ids = ("block", target)
                add_props(xml, "so101", ids)
                model = mujoco.MjModel.from_xml_string(
                    ET.tostring(xml, encoding="unicode")
                )
                data = mujoco.MjData(model)
                q = model.jnt_qposadr[model.body("block").jntadr[0]]
                data.qpos[q : q + 3] = [*model.body(target).pos[:2], 0.15]
                mujoco.mj_step(model, data, nstep=700)
                mujoco.mj_forward(model, data)
                height = data.body("block").xpos[2] - data.body(target).xpos[2]
                self.assertGreater(height, 0.001)
                self.assertLess(height, 0.009)
                self.assertEqual(
                    placements(model, data, ids, "so101"), {"block": target}
                )

    def test_reconfigure_reset_drag_and_reject_stale_edits(self):
        studio = Studio()
        self.addCleanup(studio.close)
        for hw in ("ur5e", "so101", "yam", "fr3"):
            studio.reset(hw, 2, list(CATALOG))
            self.assertEqual(len(studio.movable()), len(CATALOG))
            studio.reset(hw, 2, ["can", "tray"])
            self.assertEqual(set(studio.movable()), {"can", "tray"})
            model, data = studio.physics()
            before = data.body("tray").xpos.copy()
            cameras = studio.cameras.copy()
            studio.place("tray", [0.005, 0.005])
            np.testing.assert_allclose(
                data.body("tray").xpos[:2], before[:2] + 0.005, atol=1e-6
            )
            self.assertNotEqual(studio.cameras, cameras)
            scene_id = studio.scene_id
            studio.reset(hw, 1)
            self.assertEqual(studio.scene_id, scene_id)
            version = studio.version
            for invalid in (["typo"], ["can", "can"], "tray"):
                with self.assertRaises(ValueError):
                    studio.reset(hw, 0, invalid)
                self.assertEqual(studio.version, version)
            studio.step("script", "offline motion")
            self.assertFalse(studio.movable())
        studio.reset("ur5e", 0, [])
        self.assertFalse(studio.movable())
        studio.step("script", "empty table")
