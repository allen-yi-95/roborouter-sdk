<a href="https://datumwell.io"><img src="roborouter/playground/datumwell-logo.png" alt="Datumwell" width="174"></a>

# RoboRouter Python SDK

[![Tests](https://github.com/allen-yi-95/roborouter-sdk/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/allen-yi-95/roborouter-sdk/actions/workflows/test.yml)

RoboRouter is [Datumwell](https://datumwell.io)’s open-source Python SDK for robotics inference. Send a task instruction, camera images and robot state to a supported model. The SDK returns predicted actions with their coordinate frame, channel order and units. Requests go directly to the provider using your own API key.

[Quickstart](#use-the-sdk) · [Supported models](#supported-models) · [Local Playground](#run-the-local-playground) · [Changelog](CHANGELOG.md)

## Installation

Requires Python 3.12 or later. Install from the repository to use the examples alongside the SDK.

```sh
git clone https://github.com/allen-yi-95/roborouter-sdk.git
cd roborouter-sdk
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
roborouter models
```

The last command lists the model IDs, hardware profiles and credential names locally. You can also [try the simulator](#run-the-local-playground) before requesting a provider key.

## Use the SDK

Start with a [PokeBot API key](https://api.pokebot.com/). Set it in the same shell and generate a synthetic wrist image and UR5e state for a first request.

```sh
export POKE_API_KEY='your-pokebot-key'
python examples/make_observation.py poke-aurora observation.json
```

If PokeBot lists several models for your account, set `PLATFORM_MODEL` to the provider’s model ID. To check the connection, run **either** of the following examples. Each makes one inference request on your provider account and may incur charges.

**Python**

```python
import json
from pathlib import Path

from roborouter import RoboRouter

observation = json.loads(Path("observation.json").read_text())
prediction = RoboRouter.from_env().infer(
    model="poke-aurora",
    instruction="Hold the current pose.",
    observation=observation,
)
print(prediction.action_spec.channels)
print(prediction.actions[0])
```

**CLI**

```sh
roborouter infer --model poke-aurora \
  --instruction 'Hold the current pose.' \
  --observation observation.json
```

The Poke result contains rows of `x, y, z, qx, qy, qz, qw, gripper`. Inspect `action_spec` for the frame and units. With your own robot, replace the synthetic observation with synchronized camera images and measured state. The SDK returns actions for your application to handle. It does not execute them on hardware or automatically retry inference.

## Supported models

| Model and provider | Hardware profile | Camera inputs (RGB JPEG) | Credential |
| --- | --- | --- | --- |
| [Poke-Aurora](https://api.pokebot.com/) · `poke-aurora` | UR5e · end-effector pose | `wrist` · 640×360 | `POKE_API_KEY` |
| [Dream-1](https://dreamlabs.ai/) · `dream-1` | I²RT YAM · right arm first | `overhead`, `wrist_l`, `wrist_r` · 320×176 | `DREAM1_API_KEY` |
| [DM0.5](https://maas.dexmal.com/) · `dm05` | Dexmal Mirror DOS-W1 · left arm first | `cam_high`, `cam_left_wrist`, `cam_right_wrist` · 448×448 | `DEXMAL_API_KEY` |
| [WALL-OSS-1.0](https://x2robot.com/en/docs/quantax1pro/v1/model-development/wallx-api/api-usage-instruction) · `wall-oss-1.0` | Franka · end-effector pose | `front`, `right_wrist` · 480×360 | `WALLX_API_KEY` |

Generate an example for any model by passing its ID to [make_observation.py](examples/make_observation.py). Images are JPEG data URIs keyed by camera name. Dream-1 also takes both end-effector poses and accepts synchronized frame windows. WALL uses XYZ position, an XYZW quaternion and a normalized gripper value of 0 for open. See the [model contracts](roborouter/contracts.py) for channel order, coordinate frames and units.

## Run the local Playground

Install the optional dependencies, start the loopback server and open [the local Playground](http://127.0.0.1:8765):

```sh
python -m pip install -e '.[playground]'
roborouter playground
```

Select hardware, then choose a model and input. **Simulation** renders local MuJoCo physics. Offline mode uses scripted motion. A live turn sends simulated observations to your provider and applies the returned actions. **Observation file** accepts an SDK observation JSON or generates a synthetic example and shows predicted actions, channels, frame and units. File predictions do not move the simulator.

Hardware, model and input are independent. Every hardware option offers local simulation and recorded observations with every provider. **Recommended** marks a hardware-specific API contract: the current DM0.5 endpoint requests Mirror, and the WALL endpoint requests Franka. You may still try either on any simulated arm. Poke and Dream have no hardware recommendation label.

| Hardware | Local simulation |
| --- | --- |
| UR5e + Robotiq 2F-85 | Arm and parallel gripper |
| SO-101 | Five-axis arm and gripper |
| I²RT YAM | Dual arm and grippers |
| Franka Research 3 | Franka Hand parallel gripper (80 mm opening) and wrist camera |
| Anvil Robotics OpenYAM, MakerMods Maker Arm, MakerMods Metal Arm, Seeed Studio reBot B601-DM, Enactic OpenArm 2.0 | Dual-arm joint chains with simplified links, parallel grippers and wrist cameras |
| Dexmal Mirror DOS-W1 | Approximate fixed-base dual-arm scene with the published six-axis limits and nominal reach |

The five simplified arm chains use joint transforms and limits from the `dream_ik/assets` kinematic descriptions in Dream Labs’ `dreamlabs` 1.0.47 distribution. The simulated mounts, masses, contacts, servos, cameras and grippers are approximations. The Mirror scene uses the published 647 mm arm reach and joint limits with estimated link dimensions. These scenes exercise model I/O and motion in simulation. [Dream Labs hardware demonstrations](https://dreamlabs.ai/research/dream-1/) · [Dexmal Mirror specifications](https://dev.dexmal.com/product/dos-w1)

Dream-1 on these six scenes accepts each arm's measured tool pose and three camera views. The simulator converts both predicted tool trajectories to arm-specific joints with damped inverse kinematics. The mobile base is fixed during tabletop tasks.

Experimental Poke runs use a single wrist view, align the starting TCP to [Poke’s task-frame Home](https://developers.pokebot.com/docs/roboapi/latest/calibration), then apply Cartesian targets with bounded inverse kinematics at 30 Hz. WALL uses base-frame Cartesian targets at 15 Hz. Both drive the right arm in dual-arm scenes. Cross-hardware joint experiments map the first six joints by index, pad missing inputs with zeros, and hold extra joints. A missing arm gets a black wrist view and its outputs are ignored. For DM0.5 the experimental bridge interprets joint targets as radians and uses a reference 0–0.08 m gripper span at 30 Hz; these are simulation assumptions, not a Mirror calibration.

The dual YAM scene renders three synchronized cameras and maps joint positions and gripper targets in right-arm-first order. On SO-101, Dream-1 receives overhead and wrist observations, with a blank image for the absent left wrist. MuJoCo maps the predicted right-hand tool poses to the five arm joints and drives the gripper from the predicted opening. Each turn continues the same provider session. [PokeBot](https://developers.pokebot.com/docs/roboapi/latest) documents UR, Franka and dual-arm setups. The UR5e scene follows the [Poke single-arm hardware specification](https://developers.pokebot.com/docs/roboapi/latest/hardware). Its parallel-lock linkage and wide-angle wrist image are simulated approximations. A physical installation requires its own Home and three-point calibration.

The interactive overview uses Three.js with poses from the native MuJoCo 4.1.0 simulation. It loads compact display meshes and reuses the robot geometry when the tabletop changes. Drag the background to orbit, scroll or pinch to zoom, and drag objects or containers before turn one to change the starting layout. Camera thumbnails stream from the same local Python simulation during each turn. While a provider is thinking, the cameras hold the last physical state. First use downloads the checksum-verified Three.js package to the local asset cache.

In **Tabletop assets**, select any combination of seven objects and four destinations, then choose **Apply selection** to start a fresh layout. Drag each prop in the overview before the first turn. The library includes an apple, pear, banana, lemon, bell pepper, tomato tin and wooden block, with a dinner plate, stoneware bowl, serving tray and produce crate. For example, run `roborouter run --hardware so101 --assets lemon can tray --mode script` to preview the same selection locally.

The robot meshes come from MuJoCo Menagerie. Datumwell authors the tabletop props procedurally in [props.py](roborouter/playground/props.py). The browser and sensor cameras use the same geometry and poses. Vessels have separate floors and walls so objects can land inside them. The gallery thumbnails are renders of the actual assets.

In Simulation, **Run** continues from the current turn until the selected turn limit (a positive whole number, default 12). **Run one turn** advances once. **Stop** finishes the in-flight turn and ends the session. A failed request stops the loop without a retry.

Leave the API key field blank to use the selected provider’s environment variable from the shell that launched the Playground. Enter a key to override it for this run. Entered keys stay in browser/process memory, and changing models or resetting clears the input. Each live turn and each file prediction uses the selected provider account. For Poke, use the single-arm provider model ID available on your account.

The Playground downloads pinned [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) assets on first use and verifies their SHA-256 hashes. On headless Linux, install Mesa OSMesa and set both `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`. To run a live SO-101 grasp with your Dream Labs key, set `DREAM1_API_KEY` and run `roborouter run --hardware so101 --mode dream-1 --turns 12 --prompt "Pick up the red apple."`. To preview offline:

```sh
roborouter run --hardware so101 --mode script --layout 1 --turns 1
```

<details>
<summary>What was validated in v0.1.0?</summary>

### Recorded Dream-1 pick-and-place

A dual YAM picked up an orange and released it into a bowl in the Dream Labs reference scene. The first 12 Dream-1 responses controlled the grasp. From that recorded grasp a fresh session supplied four more responses for placement. During transport the simulator capped the left gripper opening at 0.39 while the fruit was more than 5.8 cm horizontally from the bowl center. All arm targets came from Dream-1. A comparison without grip retention dropped the fruit on the table.

Replay the same actions and check the physics locally. Install the Playground dependencies and supply the `dream_examples/yam_mujoco` directory (including assets) from Dream Labs’ `dreamlabs` 1.0.47 distribution. The replay runs offline in the provider’s reference scene and checks finger contact, lift, release and settling.

```bash
python examples/replay_dream_pick_place.py /path/to/dream_examples/yam_mujoco
```

In one live Poke run on layout 1, the model returned 480 actions over 12 turns. The apple moved and finished off the plate. Separately, a synthetic observation sent to each live API returned 48×14 actions for Dream-1, 50×14 for DM0.5 and 32×8 for WALL. Those three adapters are available in Python and the CLI. The v0.1.0 tabletop run used the Poke adapter.

</details>

## Development

With the Playground extra installed, fetch the simulation assets and run the tests. Provider responses are mocked and the physics tests run locally.

```sh
roborouter assets
python -m unittest discover -s tests -v
```

## License

RoboRouter is licensed under [Apache-2.0](LICENSE). The robot assets retain their [third-party licenses](licenses/). Obtain model access and credentials from each provider.
