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
  timer,
  generation = 0;
function options(node, entries, current) {
  node.replaceChildren(
    ...entries.map(([value, label]) => new Option(label, value)),
  );
  if (entries.some(([value]) => value === current)) node.value = current;
}
let observation = null;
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
      byId("status").textContent = "";
      render();
    }
  } catch (e) {
    if (current === generation)
      byId("status").textContent =
        e instanceof SyntaxError ? "The file is not valid JSON." : e.message;
  }
}
function picture() {
  clearInterval(timer);
  const src = cameras()[byId("camera").value];
  byId("view").hidden = !src;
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
function controls() {
  const hw = state.hardware_options[state.hardware],
    model = byId("model").value;
  const file = byId("input").value === "file",
    live = model !== "script";
  const supported = file
    ? hw.inference.includes(model)
    : hw.scene && (!live || hw.live === model);
  const locked = !file && !!state.model;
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
  byId("stop").disabled = busy || !state.active || !state.turn;
  byId("replay").disabled = busy || file || !state.frames.length;
  byId("camera").disabled = busy || !Object.keys(cameras()).length;
  const credential = state.models[model];
  if (live) {
    byId("env").textContent = credential.env;
    byId("key").placeholder = connected
      ? "Provider session connected"
      : credential.configured
        ? "Optional override"
        : "Enter your provider key";
  }
  let hint = file
    ? "Send a recorded observation to the provider and inspect the returned actions."
    : live
      ? "One provider request per turn. Actions run in the local simulator."
      : "Preview motion locally without an API key.";
  if (!supported) {
    const compatible = file
      ? hw.inference.map((k) => labels[k])
      : [labels.script, ...(hw.live ? [labels[hw.live]] : [])];
    hint = compatible.length
      ? "Available here: " + compatible.join(" or ") + "."
      : "This hardware has no recorded-observation adapter. Choose Simulation.";
    if (!file && hw.inference.includes(model))
      hint += " Choose Observation file to use this model.";
  }
  byId("compat").textContent = hint;
  byId("run").textContent = busy
    ? "Working…"
    : file
      ? "Predict actions"
      : "Run one turn";
  byId("run").disabled =
    busy ||
    !supported ||
    (!file && !state.active) ||
    (live &&
      (!byId("prompt").value.trim() ||
        !(connected || credential.configured || byId("key").value.trim()))) ||
    (file && !observation);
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
        " --turns 1" +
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
    if (byId("model").value === "script") byId("model").value = hw.inference[0];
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
      ? "Turn " + state.turn + " / 12" + (state.active ? "" : " · Ended")
      : "Observation input";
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
  clearInterval(timer);
  byId("status").textContent = "";
  controls();
  try {
    const res = await fetch("/" + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...args, version: state.version }),
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "Request failed.");
    state = data;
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
  } catch (e) {
    byId("status").textContent = e.message;
    try {
      const res = await fetch("/state");
      if (res.ok) state = await res.json();
    } catch {}
  } finally {
    busy = false;
    render();
  }
}
for (let i = 0; i < 10; i++)
  byId("layout").add(new Option(String(i + 1), String(i)));
options(byId("model"), Object.entries(labels), "script");
byId("camera").onchange = picture;
function reset(hardware, seed) {
  generation++;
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
    byId("model").value = "dm05";
  } else {
    byId("input").value = "scene";
  }
  reset(hw, Number(byId("layout").value));
};
byId("layout").onchange = byId("reset").onclick = () =>
  reset(state.hardware, Number(byId("layout").value));
byId("input").onchange = () => {
  generation++;
  observation = null;
  byId("file").value = "";
  byId("example").checked = false;
  clearKey();
  clearResult();
  const hw = state.hardware_options[state.hardware];
  if (byId("input").value === "file" && byId("model").value === "script")
    byId("model").value = hw.inference[0] || "dream-1";
  render();
};
byId("model").onchange = () => {
  generation++;
  observation = null;
  clearKey();
  clearResult();
  byId("file").value = "";
  byId("example").checked = false;
  render();
};
for (const id of ["key", "variant", "prompt"]) byId(id).oninput = controls;
byId("file").onchange = byId("example").onchange = loadObservation;
byId("stop").onclick = () => {
  clearKey();
  return request("stop", {});
};
byId("run").onclick = async () => {
  const model = byId("model").value,
    file = byId("input").value === "file";
  const args = {
    model,
    prompt: model === "script" ? "Scripted motion" : byId("prompt").value,
    observation: file ? observation : undefined,
  };
  const override = byId("key").value.trim();
  if (model !== "script" && override) args.key = override;
  if (model === "poke-aurora" && byId("variant").value)
    args.provider_model = byId("variant").value.trim();
  await request(file ? "predict" : "step", args);
};
byId("replay").onclick = () => {
  clearInterval(timer);
  let i = 0;
  timer = setInterval(() => {
    if (i >= state.frames.length) {
      picture();
      return;
    }
    byId("view").src = state.frames[i++];
  }, 150);
};
addEventListener("pagehide", clearKey);
fetch("/state")
  .then((r) => r.json())
  .then((data) => {
    state = data;
    render();
  })
  .catch(
    () =>
      (byId("placeholder").textContent =
        "Could not load the local scene. Restart the Playground and refresh."),
  );
