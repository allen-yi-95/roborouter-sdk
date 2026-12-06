import loadMuJoCo from "/vendor/mujoco.js";

const ready = loadMuJoCo();
let model, data;
self.onmessage = async ({ data: { type, epoch, bytes, qpos } }) => {
  try {
    const mj = await ready;
    if (type === "clear") {
      data?.delete();
      model?.delete();
      data = model = null;
    } else if (type === "mount") {
      const vfs = new mj.MjVFS();
      try {
        vfs.addBuffer("scene.mjb", new Uint8Array(bytes));
        model = mj.MjModel.from_binary_path("scene.mjb", vfs);
      } finally {
        vfs.delete();
      }
      data = new mj.MjData(model);
      const geoms = [];
      for (let id = 0; id < model.ngeom; id++) {
        if (model.geom_group[id] > 2) continue;
        const mat = model.geom_matid[id];
        const rgba =
          mat < 0
            ? model.geom_rgba.slice(id * 4, id * 4 + 4)
            : model.mat_rgba.slice(mat * 4, mat * 4 + 4);
        if (!rgba[3]) continue;
        const type = model.geom_type[id],
          g = {
            id,
            type,
            rgba,
            material: mat >= 0 ? mj.mj_id2name(model, mj.mjtObj.mjOBJ_MATERIAL.value, mat) : "",
            roughness: mat >= 0 ? model.mat_roughness[mat] : 0,
            metallic: mat >= 0 ? model.mat_metallic[mat] : 0,
            size: model.geom_size.slice(3 * id, 3 * id + 3),
          };
        if (type === 7) {
          const n = model.geom_dataid[id],
            a = model.mesh_vertadr[n],
            b = model.mesh_faceadr[n];
          g.vertices = new Float32Array(
            model.mesh_vert.subarray(3 * a, 3 * (a + model.mesh_vertnum[n])),
          );
          g.faces = new Uint32Array(
            model.mesh_face.subarray(3 * b, 3 * (b + model.mesh_facenum[n])),
          );
        }
        geoms.push(g);
      }
      self.postMessage({ epoch, geoms });
    } else if (type === "pose" && model && qpos?.length === model.nq) {
      data.qpos.set(qpos);
      mj.mj_kinematics(model, data);
      const positions = data.geom_xpos.slice(),
        rotations = data.geom_xmat.slice();
      self.postMessage({ epoch, positions, rotations }, [
        positions.buffer,
        rotations.buffer,
      ]);
    }
  } catch (e) {
    self.postMessage({ epoch, error: String(e) });
  }
};
