import json
import os
import unittest
from unittest.mock import patch

from examples.make_observation import make_observation
from roborouter.contracts import MODELS, validate
from roborouter.playground.studio import Studio
from roborouter.sdk import Prediction


class StudioTests(unittest.TestCase):
    def setUp(self):
        self.studio = Studio()
        self.addCleanup(self.studio.close)

    def test_hardware_profiles_render_distinct_physics_and_replay(self):
        s = self.studio
        initial = set()
        for hardware in ("ur5e", "so101", "yam", "fr3"):
            s.reset(hardware, 2)
            overview = s.view()["cameras"]["overview"]
            initial.add(overview)
            s.step("script", "Preview motion")
            self.assertTrue(s.view()["frames"])
            self.assertNotEqual(overview, s.view()["cameras"]["overview"])
        self.assertEqual(len(initial), 4)
        s.reset("mirror", 0)
        self.assertFalse(s.view()["cameras"])

    def test_reference_hardware_can_be_selected_without_a_simulator(self):
        for hw in ("mirror", "openyam", "maker-arm", "metal-arm", "rebot-b601-dm", "openarm-2"):
            with self.subTest(hardware=hw):
                self.studio.reset(hw, 0)
                view = self.studio.view()
                self.assertEqual(view["hardware"], hw)
                self.assertEqual(view["assets"], [])
                self.assertFalse(view["hardware_options"][hw]["scene"])
                self.assertEqual(set(view["models"]), set(MODELS))
                self.assertIsNone(view["model"])
                self.assertFalse(view["cameras"])

    def test_run_budget_is_shared_with_ur_bench(self):
        s = self.studio
        for invalid in (0, -1, 2.5, True):
            with self.subTest(limit=invalid), self.assertRaisesRegex(ValueError, "positive whole number"):
                s.step("script", "Preview", max_turns=invalid)
        with patch.object(s.scene.sim, "tick", return_value=s.scene.frame):
            s.step("script", "Preview", max_turns=73)
            with self.assertRaisesRegex(ValueError, "Reset"):
                s.step("script", "Preview", max_turns=15)
            for _ in range(71):
                s.step("script", "Preview")
            self.assertTrue(s.active)
            s.step("script", "Preview")
        self.assertEqual(s.turn, 73)
        self.assertFalse(s.active)
        self.assertFalse(s.scene.active)
        with self.assertRaisesRegex(ValueError, "Reset"):
            s.step("script", "Preview")
        s.reset("ur5e", 0)
        self.assertEqual(s.view()["max_turns"], 12)

    def test_dual_yam_observation_order_and_action_application(self):
        s = self.studio
        s.reset("yam", 1)
        scene = s.scene
        scene.data.joint("right_joint1").qpos[0] = 0.1
        scene.data.joint("left_joint1").qpos[0] = -0.1
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("roborouter.playground.studio.RoboRouter", autospec=True) as sdk,
        ):
            row = [0.05, 1, 1, 0, 0, 0, 0.25, -0.15, 1, 1, 0, 0, 0, 0.75]
            sdk.return_value.infer.return_value = Prediction(
                [row], MODELS["dream-1"], "closed"
            )
            s.step("dream-1", "hold", "test-dream")
            sdk.assert_called_once_with({"dream-1": "test-dream"})
            args = sdk.return_value.infer.call_args.kwargs
            state, _ = validate(args["model"], args["instruction"], args["observation"])
            self.assertEqual((state[0], state[7]), (0.1, -0.1))
            for index, side in enumerate(("right", "left")):
                self.assertAlmostEqual(
                    scene.data.actuator(side + "_joint1").ctrl[0], row[index * 7]
                )
                self.assertAlmostEqual(
                    scene.data.actuator(side + "_gripper").ctrl[0],
                    (1 - row[index * 7 + 6])
                    * scene.model.joint(side + "_left_finger").range[1],
                )
            self.assertNotIn("test-dream", json.dumps(s.view()))
            self.assertEqual(s.turn, 1)

    def test_file_predictions_use_model_contract_independent_of_scene(self):
        s = self.studio
        for hardware, model in (
            ("mirror", "poke-aurora"),
            ("fr3", "dream-1"),
            ("yam", "wall-oss-1.0"),
            ("so101", "dm05"),
        ):
            s.reset(hardware, 0)
            before = s.view()["cameras"]
            obs = make_observation(model)
            with patch("roborouter.playground.studio.RoboRouter", autospec=True) as sdk:
                sdk.return_value.infer.return_value = Prediction(
                    [obs["state"]], MODELS[model], "not_needed"
                )
                result = s.predict(model, "hold", obs, "test-key")
                sdk.assert_called_once_with({model: "test-key"})
                self.assertEqual(result["actions"], [obs["state"]])
                self.assertEqual(before, s.view()["cameras"])
                self.assertEqual(s.turn, 0)
                self.assertNotIn("test-key", json.dumps(s.view()))
        s.reset("so101", 0)
        with patch("roborouter.playground.studio.RoboRouter") as sdk:
            with self.assertRaises(ValueError):
                s.step("unknown-policy", "hold", "test-key")
            with self.assertRaises(ValueError):
                s.predict("unknown-policy", "hold", {}, "test-key")
            sdk.assert_not_called()


class HttpBoundaryTests(unittest.TestCase):
    def test_local_origin_version_and_provider_key_delivery(self):
        from http.client import HTTPConnection
        from http.server import HTTPServer
        from threading import Thread
        from unittest.mock import Mock
        from roborouter.playground.web import make_handler

        studio = Mock(version="revision")
        studio.view.return_value = {"version": "next"}
        studio.predict.return_value = {"actions": [[0]]}
        with HTTPServer(("127.0.0.1", 0), make_handler(studio)) as server:
            port = server.server_port
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def submit(origin, version):
                conn = HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    body = json.dumps(
                        {
                            "key": "fixture-only",
                            "model": "dm05",
                            "prompt": "hold",
                            "observation": {},
                            "version": version,
                        }
                    )
                    conn.request(
                        "POST",
                        "/predict",
                        body,
                        {"Origin": origin, "Content-Type": "application/json"},
                    )
                    response = conn.getresponse()
                    return response.status, response.read()
                finally:
                    conn.close()

            try:
                origin = f"http://127.0.0.1:{port}"
                self.assertEqual(submit("https://example.org", "revision")[0], 403)
                self.assertEqual(submit(origin, "stale")[0], 409)
                studio.predict.assert_not_called()
                status, data = submit(origin, "revision")
                self.assertEqual(status, 200)
                self.assertNotIn(b"fixture-only", data)
                studio.predict.assert_called_once_with(
                    "dm05", "hold", {}, "fixture-only", None
                )
            finally:
                server.shutdown()
                thread.join()
