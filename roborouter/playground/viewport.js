// Render the authoritative Python scene in its native Z-up coordinate system.
// WASM runs forward kinematics on streamed joint positions. Physics advances
// only in the local worker that supplies the provider observations.
import * as THREE from "/vendor/three.module.min.js";
import { OrbitControls } from "/vendor/OrbitControls.js";

const canvas = document.querySelector("#orbit");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe7ebe3);
scene.add(new THREE.HemisphereLight(0xffffff, 0x858b80, 2));
const sun = new THREE.DirectionalLight(0xfff4db, 2.3);
sun.position.set(1, -2, 4);
scene.add(sun);
const camera = new THREE.PerspectiveCamera(40, 1, 0.005, 60);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, canvas);
controls.minDistance = 0.1;
controls.maxDistance = 5;
controls.maxPolarAngle = Math.PI * 0.495;
const draw = () => renderer.render(scene, camera);
controls.addEventListener("change", draw);
new ResizeObserver(() => {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  draw();
}).observe(canvas);

const worker = new Worker("/geometry-worker.js", { type: "module" });
let epoch = 0,
  objects = [],
  pending;
worker.onmessage = ({ data: msg }) => {
  if (msg.epoch !== epoch) return;
  if (msg.error) {
    pending?.reject(Error(msg.error));
    pending = null;
    return;
  }
  if (msg.geoms) {
    for (const geom of msg.geoms) {
      const shape = geometry(geom);
      if (!shape) continue;
      const rgba = geom.rgba;
      const mesh = new THREE.Mesh(
        shape,
        new THREE.MeshStandardMaterial({
          color: new THREE.Color(...rgba.slice(0, 3)),
          roughness: 0.68,
          transparent: rgba[3] < 1,
          opacity: rgba[3],
          side: THREE.DoubleSide,
        }),
      );
      mesh.userData.geom = geom.id;
      objects.push([geom.id, mesh]);
      scene.add(mesh);
    }
    pending?.resolve();
    pending = null;
  } else applyPose(msg.positions, msg.rotations);
};
worker.onerror = () => {
  pending?.reject(Error("WASM worker unavailable"));
  pending = null;
};
const transform = new THREE.Matrix4();

function geometry({ type, size: [x, y, z], vertices, faces }) {
  if (type === 0) return new THREE.PlaneGeometry(2 * (x || 4), 2 * (y || 4));
  if (type === 2 || type === 4) {
    return new THREE.SphereGeometry(1, 24, 16).scale(
      x,
      type === 2 ? x : y,
      type === 2 ? x : z,
    );
  }
  if (type === 3)
    return new THREE.CapsuleGeometry(x, 2 * y, 8, 16).rotateX(Math.PI / 2);
  if (type === 5)
    return new THREE.CylinderGeometry(x, x, 2 * y, 32).rotateX(Math.PI / 2);
  if (type === 6) return new THREE.BoxGeometry(2 * x, 2 * y, 2 * z);
  if (type !== 7) return null;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(vertices, 3));
  g.setIndex(new THREE.BufferAttribute(faces, 1));
  g.computeVertexNormals();
  return g;
}

export function clear() {
  for (const [, mesh] of objects) {
    scene.remove(mesh);
    mesh.geometry.dispose();
    mesh.material.dispose();
  }
  objects = [];
  pending?.reject(Error("Scene replaced"));
  pending = null;
  worker.postMessage({ type: "clear", epoch: ++epoch });
}

export function mount(bytes, hardware) {
  clear();
  const ur = hardware === "ur5e";
  controls.target.set(
    ur ? 0 : 0.14,
    ur ? -0.46 : 0,
    hardware === "fr3" ? 0.35 : 0.16,
  );
  const scale = hardware === "so101" ? 0.62 : 1.05;
  camera.position
    .copy(controls.target)
    .add(new THREE.Vector3(0.85, -1, 0.65).multiplyScalar(scale));
  controls.update();
  return new Promise((resolve, reject) => {
    pending = { resolve, reject };
    worker.postMessage({ type: "mount", epoch, bytes }, [bytes]);
  });
}

export function update(qpos) {
  worker.postMessage({ type: "pose", epoch, qpos });
}

function applyPose(positions, matrices) {
  for (const [id, mesh] of objects) {
    mesh.position.fromArray(positions, 3 * id);
    const r = matrices.subarray(9 * id, 9 * id + 9);
    transform.set(
      r[0],
      r[1],
      r[2],
      0,
      r[3],
      r[4],
      r[5],
      0,
      r[6],
      r[7],
      r[8],
      0,
      0,
      0,
      0,
      1,
    );
    mesh.quaternion.setFromRotationMatrix(transform);
  }
  draw();
}

// Drag fruit along its horizontal plane before the first turn. The server
// validates and applies the release to its native scene and returns fresh views.
const ray = new THREE.Raycaster(),
  pointer = new THREE.Vector2();
let held,
  movable = {},
  onDrop;
export function editing(groups, commit) {
  movable = groups;
  onDrop = commit;
}
function pointerRay(e) {
  const box = canvas.getBoundingClientRect();
  pointer.set(
    (2 * (e.clientX - box.left)) / box.width - 1,
    1 - (2 * (e.clientY - box.top)) / box.height,
  );
  ray.setFromCamera(pointer, camera);
}
canvas.addEventListener(
  "pointerdown",
  (e) => {
    if (e.button !== 0 || !Object.keys(movable).length || held) return;
    pointerRay(e);
    const hit = ray.intersectObjects(
      objects.map(([, mesh]) => mesh),
      false,
    )[0];
    if (!hit) return;
    const group = Object.entries(movable).find(([, ids]) =>
      ids.includes(hit.object.userData.geom),
    );
    if (!group) return;
    const parts = objects
      .filter(([id]) => group[1].includes(id))
      .map(([, mesh]) => [mesh, mesh.position.clone()]);
    held = {
      id: e.pointerId,
      name: group[0],
      parts,
      plane: new THREE.Plane(new THREE.Vector3(0, 0, 1), -hit.point.z),
      start: hit.point.clone(),
      delta: new THREE.Vector3(),
    };
    canvas.setPointerCapture(e.pointerId);
    controls.enabled = false;
    e.stopImmediatePropagation();
  },
  true,
);
canvas.addEventListener("pointermove", (e) => {
  if (held?.id !== e.pointerId) return;
  pointerRay(e);
  const next = ray.ray.intersectPlane(held.plane, new THREE.Vector3());
  if (!next) return;
  held.delta.copy(next).sub(held.start);
  for (const [mesh, start] of held.parts)
    mesh.position.copy(start).add(held.delta);
  draw();
});
function release(e) {
  if (held?.id !== e.pointerId) return;
  const { name, parts, delta } = held;
  held = null;
  controls.enabled = true;
  for (const [mesh, start] of parts) mesh.position.copy(start);
  draw();
  if (e.type === "pointerup" && delta.lengthSq() > 1e-8)
    onDrop(name, [delta.x, delta.y]);
}
canvas.addEventListener("pointerup", release);
canvas.addEventListener("pointercancel", release);
