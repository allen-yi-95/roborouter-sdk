import gzip
import struct
import unittest

import mujoco
import numpy as np

from roborouter.playground.render_scene import RenderScene, display_pose


class RenderSceneTests(unittest.TestCase):
    def test_mesh_bundles_reuse_robot_after_props_change(self):
        def model(scale):
            return mujoco.MjModel.from_xml_string(
                f"""<mujoco><asset>
                <mesh name="link" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
                <mesh name="fruit" vertex="0 0 0 1 0 0 0 1 0 0 0 {scale}"/>
                <material name="dw_apple"/>
                </asset><worldbody><geom type="mesh" mesh="link"/>
                <geom type="mesh" mesh="fruit" material="dw_apple"/>
                <geom type="sphere" size=".1" group="3"/></worldbody></mujoco>"""
            )

        display = RenderScene()
        first = display.describe("first", model(1))
        native = model(2)
        second = display.describe("second", native)
        self.assertEqual(first["bundles"]["robot"], second["bundles"]["robot"])
        self.assertNotEqual(first["bundles"]["props"], second["bundles"]["props"])
        self.assertEqual([g["id"] for g in second["geoms"]], [0, 1])
        for url in second["bundles"].values():
            packet = gzip.decompress(display.blobs[url])
            verts, faces = struct.unpack_from("<II", packet)
            self.assertEqual(len(packet), 8 + 12 * (verts + faces))
            indices = np.frombuffer(packet, "<u4", offset=8 + 12 * verts)
            self.assertLess(indices.max(), verts)
        data = mujoco.MjData(native)
        mujoco.mj_forward(native, data)
        pose = display_pose(data)
        np.testing.assert_equal(pose["positions"], data.geom_xpos.ravel())
        np.testing.assert_equal(pose["rotations"], data.geom_xmat.ravel())
