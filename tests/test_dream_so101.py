import json
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from roborouter.http_models import UpstreamUnavailable
from roborouter.playground.dream_so101 import targets
from roborouter.playground.studio import Studio


class DreamSO101Tests(unittest.TestCase):
    def test_closed_loop_uses_right_eef_and_releases_session(self):
        studio = Studio()
        self.addCleanup(studio.close)
        studio.reset("so101", 0)
        initial = studio.scene.data.site("dream_tcp").xpos.copy()
        received = []

        def respond(request):
            body = json.loads(request.content)
            received.append((request.url.path, body))
            result = {"status": {"code": "DA-0000"}, "session_id": "fixture-session"}
            if request.url.path.endswith("get_action"):
                obs = body["observation"]
                pos = np.array(obs["state.right_eef_xyz"]) + [0, 0, 0.025]
                result["actions"] = {
                    "per_key": {
                        "action.right_eef_xyz": [pos.tolist()] * 12,
                        "action.right_eef_rot6": [obs["state.right_eef_rot6"]] * 12,
                        "action.right_grip": [[0.25]] * 12,
                        "action.right_arm": None,
                    }
                }
            return httpx.Response(200, json=result)

        client = httpx.Client(
            base_url="https://example.test/v1/", transport=httpx.MockTransport(respond)
        )
        with patch(
            "roborouter.playground.dream_so101.httpx.Client", return_value=client
        ):
            studio.step("dream-1", "hold", "fixture")
            studio.step("dream-1", "hold")
            studio.stop()

        self.assertEqual(
            [r[0] for r in received],
            ["/v1/get_action", "/v1/get_action", "/v1/end_session"],
        )
        first, second = (r[1] for r in received[:2])
        self.assertIsNone(first["session_id"])
        self.assertEqual(second["session_id"], received[2][1]["session_id"])
        obs = first["observation"]
        self.assertEqual(obs["embodiment"], "other_embodiment")
        self.assertNotEqual(obs["video.wrist_r"], obs["video.wrist_l"])
        self.assertGreater(len(second["observation"]["video.wrist_r"]), 1)
        self.assertGreater(studio.scene.data.site("dream_tcp").xpos[2], initial[2])
        self.assertAlmostEqual(
            studio.scene.data.actuator("gripper").ctrl[0],
            studio.scene.model.actuator("gripper").ctrlrange[1] / 4,
        )
        self.assertIsNone(studio.dream)
        self.assertIn("wrist", studio.view()["cameras"])

    def test_503_preserves_the_turn_for_explicit_retry(self):
        studio = Studio()
        self.addCleanup(studio.close)
        studio.reset("so101", 0)
        statuses = iter([503, 200, 503, 200])
        requests = []
        original_client = httpx.Client

        def respond(request):
            if request.url.path.endswith("end_session"):
                return httpx.Response(200, json={})
            body = json.loads(request.content)
            requests.append(body)
            if next(statuses) == 503:
                return httpx.Response(503)
            obs = body["observation"]
            return httpx.Response(200, json={
                "status": {"code": "DA-0000"}, "session_id": "fixture",
                "actions": {"per_key": {
                    "action.right_eef_xyz": [obs["state.right_eef_xyz"]],
                    "action.right_eef_rot6": [obs["state.right_eef_rot6"]],
                    "action.right_grip": [[0.5]],
                }},
            })

        with patch("roborouter.playground.dream_so101.httpx.Client",
                   side_effect=lambda **kwargs: original_client(
                       **kwargs, transport=httpx.MockTransport(respond))):
            for turn in (0, 1):
                before = studio.view()
                with self.assertRaises(UpstreamUnavailable):
                    studio.step("dream-1", "hold", "fixture")
                self.assertTrue(studio.active)
                self.assertEqual(studio.turn, turn)
                self.assertEqual(studio.view()["qpos"], before["qpos"])
                self.assertEqual(studio.cameras, before["cameras"])
                self.assertEqual(len(requests), 2 * turn + 1)
                studio.step("dream-1", "hold", "fixture")
                self.assertEqual(requests[-1], requests[-2])
                self.assertEqual(requests[-1]["session_id"], "fixture" if turn else None)
                self.assertEqual(studio.turn, turn + 1)

    def test_simulated_gripper_saturates_finite_dream_targets(self):
        parts = {"action.right_eef_xyz": [[0, 0, 0.2]] * 2,
                 "action.right_eef_rot6": [[1, 0, 0, 0, 1, 0]] * 2,
                 "action.right_grip": [[-0.039], [1.02]]}
        self.assertEqual([p[2] for p in targets({"per_key": parts})], [0, 1])
        parts["action.right_grip"][0] = [float("nan")]
        with self.assertRaises(ValueError):
            targets({"per_key": parts})

    def test_rejects_joint_only_and_malformed_pose_before_execution(self):
        with self.assertRaises(KeyError):
            targets({"q_r_chunk": [[0] * 7]})
        with self.assertRaises(ValueError):
            targets(
                {
                    "per_key": {
                        "action.right_eef_xyz": [[0, 0, 0.2]],
                        "action.right_eef_rot6": [[1, 0, 0, 1, 0, 0]],
                        "action.right_grip": [[1.0]],
                    }
                }
            )
