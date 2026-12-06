// Render the authoritative Python scene in its native Z-up coordinate system.
// Sensor frames and display transforms come from the same native simulation.
import * as THREE from "/vendor/three-0.180.0/three.module.min.js";
import { OrbitControls } from "/vendor/three-0.180.0/OrbitControls.js";

const canvas = document.querySelector("#orbit");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe7ebe3);
scene.add(new THREE.HemisphereLight(0xffffff, 0x9d968a, 1.7));
const sun = new THREE.DirectionalLight(0xfff4db, 2.1);
sun.position.set(1, -2, 4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, {
  left: -1.2,
  right: 1.2,
  top: 1.2,
  bottom: -1.2,
  near: 0.1,
  far: 7,
});
sun.shadow.normalBias = 0.0006;
sun.shadow.bias = -0.00012;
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

const textures = {};
for (const name of ["wood-grain", "fruit-skin"]) {
  const tex = new THREE.TextureLoader().load("/" + name + ".png", draw);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  textures[name] = tex;
}
function surfaceMap(shape, material) {
  const timber = ["dw_table", "dw_wood", "dw_maple"].includes(material);
  const skin = [
    "dw_apple",
    "dw_pear",
    "dw_banana",
    "dw_lemon",
    "dw_pepper",
  ].includes(material);
  if (!timber && !skin) return null;
  const scale = material === "dw_table" ? 3 : 12;
  const positions = shape.attributes.position,
    normals = shape.attributes.normal;
  const coords = new Float32Array(positions.count * 2);
  for (let i = 0; i < positions.count; i++) {
    const x = positions.getX(i),
      y = positions.getY(i),
      z = positions.getZ(i);
    const top = Math.abs(normals.getZ(i)) > 0.65;
    coords[i * 2] = scale * (top || Math.abs(normals.getX(i)) < 0.65 ? x : y);
    coords[i * 2 + 1] = scale * (top ? y : z);
  }
  shape.setAttribute("uv", new THREE.BufferAttribute(coords, 2));
  return textures[timber ? "wood-grain" : "fruit-skin"];
}
let objects = [],
  bundles = new Map();
async function fetchBundle(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw Error("Display meshes are unavailable");
  const bytes = await response.arrayBuffer(),
    header = new DataView(bytes);
  const meshes = [];
  for (let offset = 0; offset < bytes.byteLength; ) {
    const nv = header.getUint32(offset, true),
      nf = header.getUint32(offset + 4, true);
    offset += 8;
    const vertices = new Float32Array(bytes, offset, 3 * nv);
    offset += vertices.byteLength;
    const faces = new Uint32Array(bytes, offset, 3 * nf);
    offset += faces.byteLength;
    meshes.push({ vertices, faces });
  }
  return meshes;
}

function buildMeshes(geoms, groups) {
  for (const geom of geoms) {
    const buffers = groups[geom.group]?.[geom.mesh];
    const shape = geometry({ ...geom, ...buffers });
    if (!shape) continue;
    const rgba = geom.rgba;
    const mesh = new THREE.Mesh(
      shape,
      new THREE.MeshStandardMaterial({
        color: new THREE.Color().setRGB(
          ...rgba.slice(0, 3),
          THREE.SRGBColorSpace,
        ),
        map: surfaceMap(shape, geom.material),
        roughness: geom.roughness > 0 ? geom.roughness : 0.62,
        metalness: Math.max(0, geom.metallic),
        transparent: rgba[3] < 1,
        opacity: rgba[3],
        side: THREE.DoubleSide,
      }),
    );
    mesh.castShadow = geom.type !== 0;
    mesh.receiveShadow = true;
    mesh.userData.geom = geom.id;
    objects.push([geom.id, mesh]);
    scene.add(mesh);
  }
}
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
  held = null;
  controls.enabled = true;
}

export async function mount(description, hardware, signal) {
  const loaded = await Promise.all(
    Object.entries(description.bundles).map(async ([name, url]) => [
      name,
      url,
      bundles.get(url) || (await fetchBundle(url, signal)),
    ]),
  );
  if (signal.aborted) return;
  bundles = new Map(loaded.map(([, url, meshes]) => [url, meshes]));

  clear();
  const ur = hardware === "ur5e";
  controls.target.set(
    ur ? 0 : 0.18,
    ur ? -0.46 : 0,
    hardware === "fr3" ? 0.35 : 0.11,
  );
  const scale = hardware === "so101" ? 0.62 : 1.05;
  camera.position
    .copy(controls.target)
    .add(new THREE.Vector3(0.85, -1, 0.85).multiplyScalar(scale));
  controls.update();
  buildMeshes(
    description.geoms,
    Object.fromEntries(loaded.map(([name, , meshes]) => [name, meshes])),
  );
}

export function update({ positions, rotations }) {
  if (held) return;
  for (const [id, mesh] of objects) {
    mesh.position.fromArray(positions, 3 * id);
    const r = rotations.slice(9 * id, 9 * id + 9);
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

// Drag tabletop props along its horizontal plane before the first turn. The server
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
  if (e.type === "pointerup" && delta.lengthSq() > 1e-8) {
    // Keep the released pose visible until request() renders the server's
    // accepted pose or, on rejection, restores the last authoritative state.
    onDrop(name, [delta.x, delta.y]);
  } else {
    for (const [mesh, start] of parts) mesh.position.copy(start);
    draw();
  }
}
canvas.addEventListener("pointerup", release);
canvas.addEventListener("pointercancel", release);
canvas.addEventListener("lostpointercapture", release);
