const byId = (id) => document.getElementById(id);
const labels = {
  script: "Offline · scripted motion",
  "poke-aurora": "Poke-Aurora",
  "dream-1": "Dream-1",
  dm05: "DM0.5",
  "wall-oss-1.0": "WALL-OSS-1.0",
};
let state,
  busy = false,
  placing = false,
  continuous = false,
  stopping = false,
  timer,
  generation = 0;
function options(node, entries, current) {
  node.replaceChildren(
    ...entries.map(([value, label]) => new Option(label, value)),
  );
  if (entries.some(([value]) => value === current)) node.value = current;
}
let observation = null;
let observationIssue = "";
function cameras() {
  if (byId("input").value !== "file") return state.cameras;
  const images = observation?.images || {};
  return Object.fromEntries(
    Object.entries(images)
      .map(([name, frames]) => [
        name,
        Array.isArray(frames) ? frames.at(-1) : frames,
      ])
      .filter(
        ([, image]) =>
          typeof image === "string" &&
          image.startsWith("data:image/jpeg;base64,"),
      ),
  );
}
async function loadObservation() {
  const current = ++generation;
  observation = null;
  observationIssue = "Loading the observation…";
  clearResult();
  render();
  const f = byId("file").files[0];
  try {
    let value;
    if (byId("example").checked) {
      const res = await fetch(
        "/example/" + encodeURIComponent(byId("model").value),
      );
      if (!res.ok) throw Error("Choose a model with an observation example.");
      value = await res.json();
    } else if (f) {
      if (f.size > 11_500_000)
        throw Error("Choose a file smaller than 11.5 MB.");
      value = JSON.parse(await f.text());
    }
    if (
      value &&
      (typeof value.images !== "object" || !Array.isArray(value.state))
    )
      throw Error("The observation needs images and a state array.");
    if (current === generation) {
      observation = value;
      observationIssue = "";
      byId("status").textContent = "";
      render();
    }
  } catch (e) {
    if (current === generation) {
      observationIssue = e instanceof SyntaxError ? "The file is not valid JSON. Choose another file." : e.message;
      controls();
    }
  }
}
let viewport, viewportModule, mounted, requested, mountRequest, loadId = 0;
let sensorHardware;
const sensorLabels = {overhead:"Overhead", wrist:"Wrist", right_wrist:"Right wrist", left_wrist:"Left wrist"};
function sensors(images) {
  const panel = byId("sensors");
  panel.hidden = byId("input").value === "file" || !state.hardware_options[state.hardware].scene;
  if (panel.hidden) return;
  if (sensorHardware !== state.hardware) {
    sensorHardware = state.hardware;
    panel.replaceChildren();
    for (const name of Object.keys(images).filter(k => k !== "overview")) {
      const figure = document.createElement("figure"), img = document.createElement("img");
      const label = document.createElement("figcaption");
      img.dataset.camera = name; img.alt = label.textContent = sensorLabels[name] || name;
      figure.append(img,label); panel.append(figure);
    }
  }
  for (const img of panel.querySelectorAll("img")) img.src = images[img.dataset.camera];
}
async function loadScene() {
  const hardware = state.hardware_options[state.hardware].scene ? state.hardware : null;
  const sceneId = hardware ? state.scene_id : null;
  if (requested === sceneId) return;
  requested = sceneId;
  const id = ++loadId;
  mounted = null;
  mountRequest?.abort();
  const {signal} = mountRequest = new AbortController();
  viewport?.clear();
  byId("orbit-hint").textContent = hardware ? "Loading interactive view…" : "";
  if (!hardware) return;
  try {
    viewportModule ??= import("/viewport.js");
    const manifest = fetch("/display/" + sceneId, {signal}).then(response => {
      if (!response.ok) throw Error("Missing scene");
      return response.json();
    });
    const [module, description] = await Promise.all([viewportModule, manifest]);
    if (id !== loadId) return;
    viewport = module;
    await viewport.mount(description, hardware, signal);
    if (id !== loadId) return;
    mounted = sceneId;
    configureDragging();
    viewport.update(state.pose);
  } catch (error) {
    if (id !== loadId) return;
    console.warn("Interactive viewport:", error.message);
    byId("orbit-hint").textContent = "3D view unavailable. Showing the simulation cameras.";
  }
  picture();
}
function configureDragging() {
  if (!viewport || mounted !== state.scene_id) return;
  const movable = !busy && !continuous && state.active && !state.turn ? (state.movable || {}) : {};
  viewport.editing(movable, (object, delta) => request("place", {object, delta}));
  byId("orbit-hint").textContent = Object.keys(movable).length
    ? "Drag objects or containers to place · Drag background to orbit · Scroll to zoom"
    : "Drag to orbit · Scroll or pinch to zoom";
}
function liveFrame(frame) {
  state.qpos = frame.qpos;
  state.pose = frame.pose;
  state.cameras = frame.cameras;
  if (mounted === state.scene_id) viewport.update(frame.pose);
  sensors(frame.cameras);
  picture();
}
async function streamedState(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "", final;
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      pending += value;
      let newline;
      while ((newline = pending.indexOf("\n")) >= 0) {
        const event = JSON.parse(pending.slice(0,newline));
        pending = pending.slice(newline + 1);
        if (event.error) throw Error(event.error);
        if (event.frame) liveFrame(event.frame);
        if (event.state) final = event.state;
      }
    }
    if (!final || pending) throw Error("Frame stream interrupted. Check the current turn before continuing.");
    return final;
  } finally { reader.releaseLock(); }
}
function picture() {
  clearInterval(timer);
  const src = cameras()[byId("camera").value];
  const orbit = mounted === state.scene_id && byId("input").value === "scene" && byId("camera").value === "overview";
  byId("orbit").hidden = !orbit;
  byId("view").hidden = !src || orbit;
  byId("placeholder").hidden = !!src;
  if (src) {
    byId("view").src = src;
    byId("view").alt =
      byId("input").value === "file"
        ? "Selected observation camera frame"
        : "Selected robot in the local MuJoCo scene";
  } else
    byId("placeholder").textContent =
      "Choose an observation JSON or use a synthetic example.";
}
let libraryScene, suggestedPrompt = byId("prompt").value.trim();
function syncLibrary() {
  const panel = byId("library");
  panel.hidden = byId("input").value === "file" || !state.hardware_options[state.hardware].scene;
  if (panel.hidden) return;
  if (libraryScene !== state.scene_id) {
    libraryScene = state.scene_id;
    const root = byId("asset-groups");
    root.replaceChildren();
    for (const [kind, title] of [["object", "Pick objects"], ["container", "Place containers"]]) {
      const group = document.createElement("fieldset");
      const legend = document.createElement("legend");
      legend.textContent = title;
      group.append(legend);
      for (const [id, prop] of Object.entries(state.catalog)) {
        if (prop.kind !== kind) continue;
        const card = document.createElement("label");
        const check = document.createElement("input");
        check.type = "checkbox";
        check.value = id;
        check.checked = state.assets.includes(id);
        check.addEventListener("change", controls);
        const image = new Image();
        image.src = "/props/" + id + ".webp";
        image.alt = "";
        card.append(check, image, document.createTextNode(prop.label));
        group.append(card);
      }
      root.append(group);
    }
    const item = state.assets.find(id => state.catalog[id].kind === "object");
    const vessel = state.assets.find(id => state.catalog[id].kind === "container");
    if (item && vessel && byId("prompt").value.trim() === suggestedPrompt) {
      const prep = ["plate", "tray"].includes(vessel) ? "on" : "in";
      suggestedPrompt = "Pick up the " + state.catalog[item].label.toLowerCase() +
        " and place it " + prep + " the " + state.catalog[vessel].label.toLowerCase() + ".";
      byId("prompt").value = suggestedPrompt;
    }
  }
  const locked = busy || continuous || !!state.turn || !state.active;
  const choices = [...panel.querySelectorAll("input")];
  choices.forEach(input => { input.disabled = locked; });
  const dirty = choices.some(input => input.checked !== state.assets.includes(input.value));
  byId("apply-assets").disabled = locked || !dirty;
  byId("asset-count").textContent = state.assets.length + " on table";
  byId("asset-note").textContent = state.turn || !state.active ? "Reset to edit the tabletop." :
    dirty ? "Applying starts a fresh layout." : "Choose props, then drag them in the overview.";
  return dirty;
}
byId("apply-assets").onclick = () => request("reset", {
  hardware: state.hardware,
  seed: state.seed,
  assets: [...byId("asset-groups").querySelectorAll(":checked")].map(node => node.value),
});
function controls() {
  const pendingAssets = syncLibrary();
  configureDragging();
  const hw = state.hardware_options[state.hardware],
    model = byId("model").value;
  const file = byId("input").value === "file",
    live = model !== "script";
  const supported = file ? live : hw.scene;
  for (const option of byId("hardware").options) {
    const choice = state.hardware_options[option.value];
    const recommended = file ? choice.observation_model === model : choice.scene && choice.recommended.includes(model);
    option.textContent = choice.name + (recommended ? " · Recommended" : "");
  }
  byId("dream-hardware").hidden = model !== "dream-1";
  const locked = !file && !!state.model;
  const limitInput = byId("turn-limit");
  if (state.turn) limitInput.value = state.max_turns;
  const limit = limitInput.valueAsNumber;
  byId("limit-label").hidden = file;
  limitInput.disabled = busy || locked;
  if (!file) byId("turn").textContent = "Turn " + state.turn + (Number.isInteger(limit) ? " / " + limit : "") + (state.active ? "" : " · Ended");
  byId("credentials").hidden = !live;
  byId("variant-label").hidden = model !== "poke-aurora";
  byId("file-label").hidden = !file;
  byId("prompt-label").hidden = !live;
  byId("layout").disabled = busy || !hw.scene || file;
  byId("hardware").disabled = byId("reset").disabled = busy;
  byId("input").disabled = busy || !hw.scene || (locked && state.active);
  byId("model").disabled = busy || locked;
  const connected = locked && state.active && (model === "poke-aurora" || (model === "dream-1" && state.hardware === "so101"));
  byId("key").disabled = busy || connected;
  byId("prompt").disabled = byId("variant").disabled = busy || locked;
  byId("file").disabled = busy || byId("example").checked;
  byId("example").disabled = busy;
  byId("stop").hidden = file;
  byId("stop").textContent = continuous ? (stopping ? "Stopping…" : "Stop") : "End session";
  byId("stop").disabled = continuous ? stopping : busy || !state.active || !state.turn;
  byId("replay").disabled = busy || file || !state.frames.length;
  byId("camera").disabled = !Object.keys(cameras()).length;
  const credential = state.models[model];
  if (live) {
    byId("env").textContent = credential.env;
    byId("key").placeholder = connected
      ? "Provider session connected"
      : credential.configured
        ? "Optional override"
        : "Enter your provider key";
  }
  const hint = file
    ? "Send a recorded observation to the provider and inspect the returned actions."
    : live
      ? "Each live turn requests one action chunk from the provider."
      : "Preview motion locally without an API key.";
  const reasons = [];
  if (busy) {
    reasons.push(continuous
      ? stopping ? "Finishing the current turn before stopping." : "Running turn " + (state.turn + 1) + " of " + limit + "…"
      : "Waiting for the current request to finish.");
  } else if (pendingAssets) {
    reasons.push("Apply the asset selection before running.");
  } else if (!file && !state.active) {
    reasons.push(state.turn >= state.max_turns
      ? "Turn limit reached. Click Reset to start a new run."
      : "This run has ended. Click Reset to start again.");
  } else if (!supported) {
    reasons.push(file ? "Choose a provider model for prediction." : "Choose an observation file for this hardware.");
  } else {
    if (!file && (!Number.isInteger(limit) || limit < 1 || limit > 60)) reasons.push("Choose a turn limit between 1 and 60.");
    if (live && !byId("prompt").value.trim())
      reasons.push("Enter a task in Instruction.");
    if (live && !(connected || credential.configured || byId("key").value.trim()))
      reasons.push("Enter a provider API key or set " + credential.env + " and restart the Playground.");
    if (file && !observation)
      reasons.push(observationIssue || "Choose an observation JSON file or select Use a synthetic example.");
  }
  let transferHint = "";
  if (!file && live && !hw.recommended.includes(model)) {
    transferHint = "Experimental mapping. ";
    if (state.hardware === "fr3") transferHint += "This scene moves the flange only. ";
    if (state.hardware === "yam" && ["poke-aurora","wall-oss-1.0"].includes(model))
      transferHint += "Controls the right arm. ";
  }
  byId("compat").textContent = supported ? transferHint + hint : "";
  byId("run-reason").textContent = reasons.join(" ");
  byId("continuous").hidden = file;
  byId("continuous").disabled = reasons.length > 0 || continuous;
  byId("continuous").textContent = continuous ? "Running…" : "Run";
  byId("continuous").title = "Continue from the current turn to the selected turn limit.";
  byId("run").classList.toggle("primary", file);
  byId("run").textContent = busy && !continuous ? "Working…" : file ? "Predict actions" : "Run one turn";
  byId("run").disabled = reasons.length > 0 || continuous;
  document.body.classList.toggle("working", busy);
  const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";
  const cli = byId("cli");
  cli.hidden = !supported;
  cli.querySelector("pre").textContent =
    (model === "poke-aurora" && byId("variant").value
      ? "export PLATFORM_MODEL=" + quote(byId("variant").value) + "\n"
      : "") +
    (file && byId("example").checked
      ? "python examples/make_observation.py " + model + " observation.json\n"
      : "") +
    (file
      ? "roborouter infer --model " +
        model +
        " --observation observation.json --instruction " +
        quote(byId("prompt").value)
      : "roborouter run --hardware " +
        state.hardware +
        " --mode " +
        (model === "poke-aurora" ? "poke" : model) +
        " --layout " +
        (state.seed + 1) +
        " --assets " + state.assets.join(" ") +
        " --turns " + (Number.isInteger(limit) && limit >= 1 && limit <= 60 ? limit : 1) +
        (live ? " --prompt " + quote(byId("prompt").value) : ""));
}
function render() {
  const hw = state.hardware_options[state.hardware];
  options(
    byId("hardware"),
    Object.entries(state.hardware_options).map(([id, h]) => [id, h.name]),
    state.hardware,
  );
  byId("layout").value = String(state.seed);
  if (!hw.scene) {
    byId("input").value = "file";
    if (byId("model").value === "script") byId("model").value = hw.recommended[0] || "dream-1";
  }
  if (state.model && byId("input").value === "scene") {
    byId("model").value = state.model;
    if (state.model !== "script") byId("prompt").value = state.prompt;
  }
  byId("scene-title").textContent = hw.name;
  const cameraLabels = {
    overview: "Overview",
    overhead: "Overhead",
    wrist: "Wrist",
    right_wrist: "Right wrist",
    left_wrist: "Left wrist",
  };
  options(
    byId("camera"),
    Object.keys(cameras()).map((k) => [k, cameraLabels[k] || k]),
    byId("camera").value,
  );
  byId("turn").textContent =
    byId("input").value === "scene"
      ? "Turn " + state.turn
      : "Observation input";
  loadScene();
  sensors(state.cameras);
  if (mounted === state.scene_id && !placing) viewport.update(state.pose);
  byId("orbit-hint").hidden = byId("input").value === "file";
  picture();
  controls();
}
function clearKey() {
  byId("key").value = "";
}
function clearResult() {
  byId("result").hidden = true;
  byId("result").querySelector("pre").textContent = "";
}
async function request(path, args) {
  if (busy || !state) return;
  busy = true;
  placing = path === "place";
  clearInterval(timer);
  byId("status").textContent = "";
  controls();
  try {
    const res = await fetch("/" + path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: path === "step" ? "application/x-ndjson" : "application/json" },
      body: JSON.stringify({ ...args, version: state.version }),
    });
    const data = res.headers.get("Content-Type") === "application/x-ndjson" ? await streamedState(res) : await res.json();
    if (!res.ok) throw Error(data.error || "Request failed.");
    state = data;
    if (path === "reset") libraryScene = null;
    if (data.prediction) {
      const panel = byId("result");
      panel.hidden = false;
      panel.open = true;
      panel.querySelector("pre").textContent = JSON.stringify(
        data.prediction,
        null,
        2,
      );
      byId("status").textContent =
        data.prediction.actions.length + " actions returned.";
    } else if (path === "step") {
      byId("status").textContent = Object.entries(state.placements)
        .map(([a, b]) => a + " → " + b)
        .join(", ");
    }
    return true;
  } catch (e) {
    byId("status").textContent = e.message;
    try {
      const res = await fetch("/state");
      if (res.ok) state = await res.json();
    } catch {}
    if (e.message === "upstream_http_503") {
      const provider = labels[args.model] || "The model provider";
      const next = path === "step" && state.active
        ? "The scene is saved. Try Run one turn again shortly."
        : "Try again shortly.";
      byId("status").textContent = provider + " is temporarily unavailable (HTTP 503). " + next;
    }
    return false;
  } finally {
    busy = false;
    placing = false;
    render();
  }
}
for (let i = 0; i < 10; i++)
  byId("layout").add(new Option(String(i + 1), String(i)));
options(byId("model"), Object.entries(labels), "script");
byId("camera").onchange = picture;
function reset(hardware, seed) {
  generation++;
  observationIssue = "";
  observation = null;
  clearKey();
  clearResult();
  byId("file").value = "";
  byId("example").checked = false;
  return request("reset", { hardware, seed });
}
byId("hardware").onchange = () => {
  const hw = byId("hardware").value;
  if (hw === "mirror") {
    byId("input").value = "file";
    if (byId("model").value === "script") byId("model").value = "dm05";
  } else if (!state.hardware_options[state.hardware].scene) {
    byId("input").value = "scene";
  }
  reset(hw, Number(byId("layout").value));
};
byId("layout").onchange = byId("reset").onclick = () =>
  reset(state.hardware, Number(byId("layout").value));
byId("input").onchange = () => {
  generation++;
  observationIssue = "";
  observation = null;
  byId("file").value = "";
  byId("example").checked = false;
  clearKey();
  clearResult();
  const hw = state.hardware_options[state.hardware];
  if (byId("input").value === "file" && byId("model").value === "script")
    byId("model").value = hw.observation_model || hw.recommended[0] || "dream-1";
  render();
};
byId("model").onchange = () => {
  generation++;
  observationIssue = "";
  observation = null;
  clearKey();
  clearResult();
  byId("file").value = "";
  byId("example").checked = false;
  render();
};
for (const id of ["key", "variant", "prompt", "turn-limit"]) byId(id).oninput = controls;
byId("file").onchange = byId("example").onchange = loadObservation;
byId("stop").onclick = () => {
  if (continuous) {
    stopping = true;
    controls();
    return;
  }
  clearKey();
  return request("stop", {});
};
function stepArgs() {
  const model = byId("model").value,
    file = byId("input").value === "file";
  const args = {
    model,
    prompt: model === "script" ? "Scripted motion" : byId("prompt").value,
    max_turns: file ? undefined : byId("turn-limit").valueAsNumber,
    observation: file ? observation : undefined,
  };
  const override = byId("key").value.trim();
  if (model !== "script" && override) args.key = override;
  if (model === "poke-aurora" && byId("variant").value)
    args.provider_model = byId("variant").value.trim();
  return args;
}
byId("run").onclick = () =>
  request(byId("input").value === "file" ? "predict" : "step", stepArgs());
byId("continuous").onclick = async () => {
  if (byId("continuous").disabled || byId("input").value !== "scene") return;
  continuous = true;
  stopping = false;
  const args = stepArgs();
  try {
    while (state.active && !stopping) {
      if (!(await request("step", args))) return;
    }
    if (stopping && state.active) {
      clearKey();
      await request("stop", {});
    }
  } finally {
    continuous = false;
    stopping = false;
    controls();
  }
};
byId("replay").onclick = () => {
  clearInterval(timer);
  let i = 0;
  timer = setInterval(() => {
    if (i >= state.frames.length) {
      picture();
      return;
    }
    byId("orbit").hidden = true;
    byId("view").hidden = false;
    byId("view").src = state.frames[i++];
  }, 150);
};
addEventListener("pagehide", () => {
  stopping = true;
  clearKey();
});
fetch("/state")
  .then((r) => r.json())
  .then((data) => {
    state = data;
    render();
  })
  .catch(() => {
    byId("placeholder").textContent = "Scene unavailable.";
    byId("run-reason").textContent = "Could not load the local scene. Restart the Playground and refresh.";
  });
