import re
from uuid import uuid4
import httpx

from .contracts import vector
from .poke import ProviderError


class UpstreamUnavailable(ProviderError):
    """The provider explicitly returned 503 instead of an action response."""

    def __init__(self):
        super().__init__(503, "upstream_http_503")


def post(client, path, body):
    try:
        response = client.post(path, json=body)
    except httpx.RequestError as exc:
        raise ProviderError(502, "upstream_outcome_unknown") from exc
    if response.status_code == 503:
        raise UpstreamUnavailable()
    if not response.is_success:
        raise ProviderError(
            response.status_code, f"upstream_http_{response.status_code}"
        )
    if len(response.content) > 1_000_000:
        raise ValueError("Oversized provider response")
    return response.json()


def rows(chunk, width):
    if not isinstance(chunk, list) or not 1 <= len(chunk) <= 512:
        raise ValueError("Invalid action horizon")
    return [vector(row, width) for row in chunk]


def grip(value):
    if not -0.01 <= value <= 1.01:
        raise ValueError("Invalid gripper action")
    return min(1, max(value, 0))


def decode_dream(actions):
    if "q_r_chunk" in actions and "q_l_chunk" in actions:
        right, left = (rows(actions[k], 7) for k in ("q_r_chunk", "q_l_chunk"))
        return [
            r[:6] + [grip(r[6])] + l[:6] + [grip(l[6])]
            for r, l in zip(right, left, strict=True)
        ]
    parts = actions["per_key"]

    def arm(side):
        prefix = "action." + side
        g = parts.get(prefix + "_grip", parts.get(prefix + "_gripper"))
        if isinstance(g, list) and g and not isinstance(g[0], list):
            g = [[v] for v in g]
        return [
            a + [grip(b[0])]
            for a, b in zip(rows(parts[prefix + "_arm"], 6), rows(g, 1), strict=True)
        ]

    return [r + l for r, l in zip(arm("right"), arm("left"), strict=True)]


def dream(key, prompt, state, images, eef, *, transport=None):
    observation = {"prompt": prompt, "embodiment": "yam"}
    for side, start in (("right", 0), ("left", 7)):
        prefix = "state." + side
        observation.update(
            {
                prefix + "_arm": state[start : start + 6],
                prefix + "_gripper": [state[start + 6]],
                prefix + "_grip": [state[start + 6]],
                prefix + "_eef_xyz": eef[side]["position"],
                prefix + "_eef_rot6": eef[side]["rotation_6d"],
            }
        )
    for name, frames in images.items():
        observation["video." + name] = [f.split(",", 1)[1] for f in frames]
    headers = {
        "Authorization": "Bearer " + key,
        "Dream-Client-Version": "1.0.14",
        "User-Agent": "dream-client/1.0.14 " + uuid4().hex[:8],
    }
    checkpoint = "dreamlabs/dream-1-beta"
    with httpx.Client(
        base_url="https://api.dreamlabs.ai/v1/",
        headers=headers,
        timeout=60,
        trust_env=False,
        transport=transport,
    ) as client:
        value = post(
            client,
            "get_action",
            {
                "checkpoint": checkpoint,
                "session_id": None,
                "reset": False,
                "observation": observation,
            },
        )
        sid = value.get("session_id")
        valid_id = isinstance(sid, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", sid)
        cleanup = "unknown"
        try:
            if value.get("status", {}).get("code") not in ("DA-0000", "DA-0001"):
                raise ProviderError(502, "dream_rejected")
            if not valid_id:
                raise ValueError("Missing Dream session")
            actions = decode_dream(value["actions"])
        finally:
            if valid_id:
                try:
                    end = post(
                        client,
                        "end_session",
                        {"checkpoint": checkpoint, "session_id": sid},
                    )
                    if end.get("status", {}).get("code") == "DA-0000":
                        cleanup = "closed"
                except (ProviderError, ValueError):
                    pass
    return actions, cleanup


def dm05(key, prompt, state, images, *, transport=None):
    with httpx.Client(
        base_url="https://maas.dexmal.com/api/v1/",
        headers={"X-API-Key": key},
        timeout=45,
        trust_env=False,
        transport=transport,
    ) as client:
        body = post(
            client,
            "action",
            {
                "model_id": "dm05",
                "robot_id": "mirror",
                "action_type": "JOINT",
                "prompt": prompt,
                "state": state,
                "images": {k: v[0] for k, v in images.items()},
            },
        )
    if body.get("code") != 2000:
        raise ProviderError(502, "dexmal_rejected")
    return rows(body["data"]["actions"], 14)
