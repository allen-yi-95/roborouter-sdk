# Changelog

## Unreleased

- Equip the simulated Franka Research 3 with an actuated Franka Hand. Policies now control the fingers and observe their measured opening and fingertip pose.

- Run all four policies on all ten simulated hardware profiles. Add six simplified dual-arm scenes and bimanual Dream end-effector control. Reserve recommendation labels for hardware-specific provider contracts.

- Include an offline physics replay of a live Dream-1 dual-YAM orange-to-bowl run with local grip retention.

- Make the local run budget a user-selected positive number of turns. Include five additional hardware profiles in the shared Hardware selector for every model and constrain SO-101 gripper predictions to the simulated actuator limits.

- Select hardware independently of model, with recommended pairings and experimental simulator mappings. Recorded observation prediction uses the selected model’s contract on any hardware profile.

- Keep the current simulation turn available for manual retry when Dream-1 returns HTTP 503 before delivering actions.

- Load compact, cacheable robot visuals independently of the full physics model. Keep dragged props at their released position while the simulation confirms placement.

- Add a selectable, draggable pick-and-place library with seven objects and four open containers in all four simulated robot scenes. Render the shared prop geometry with material-specific finishes and shadows in the interactive overview.

- Upgrade MuJoCo from 3.3.7 to 4.1.0. Add a WASM 3D viewport, draggable tabletop fruit before a run, and live sensor frames during each turn.

- Add continuous Run alongside Run one turn. Stop after the current turn or let the session reach its limit.

- Show the blocking setting and how to fix it next to disabled Playground run controls.

- Run Dream-1 on the simulated single-arm SO-101 with live overhead and wrist observations, end-effector IK and session cleanup.

- Add SO-101, dual YAM and Franka FR3 simulation scenes. The Datumwell Playground supports provider-key entry, model selection, live Poke/UR5e and Dream-1/YAM turns, and recorded-observation predictions across all four adapters.

- Rename the Poke-Aurora credential from `PLATFORM_API_KEY` to `POKE_API_KEY` in the SDK, CLI and Playground. Set the new variable to your existing provider key.

- Identify Datumwell as the project maintainer in the README and package metadata.

## 0.1.0 — 2026-12-05

- Direct, bring-your-own-key Python and CLI inference for Poke-Aurora, Dream-1, Dexmal DM0.5 and WALL-OSS-1.0. Each result identifies its hardware profile, coordinate frame, units and channel order.
- Local UR5e MuJoCo Playground with wrist and overview cameras, 10 reproducible layouts, scripted offline motion and interactive Poke sessions.
- Live acceptance results and the first tabletop placement outcome are recorded in the README. CI uses controlled provider responses and real local physics.
