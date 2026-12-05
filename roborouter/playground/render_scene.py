"""Small, cacheable display meshes; collisions and camera geometry stay native."""

import gzip
import hashlib
import struct

import mujoco
import numpy as np


def mesh_packet(vertices, faces):
    if len(faces) > 16000:
        # Weld nearby display vertices, using at most a millimetre per cell.
        span = np.ptp(vertices, axis=0).max()
        cell = min(span / 120, 0.001)
        if cell > 0:
            grid = np.floor((vertices - vertices.min(axis=0)) / cell).astype(np.int32)
            codes = np.ravel_multi_index(grid.T, grid.max(axis=0) + 1)
            _, groups, counts = np.unique(
                codes, return_inverse=True, return_counts=True
            )
            vertices = np.column_stack(
                [np.bincount(groups, weights=axis) / counts for axis in vertices.T]
            )
            a, b, c = groups[faces].T
            keep = (a != b) & (a != c) & (b != c)
            faces = np.column_stack((a[keep], b[keep], c[keep]))
    return b"".join(
        (
            struct.pack("<II", len(vertices), len(faces)),
            vertices.astype("<f4", copy=False).tobytes(),
            faces.astype("<u4", copy=False).tobytes(),
        )
    )


class RenderScene:
    def __init__(self):
        self.revision = None
        self.groups = {}
        self.blobs = {}

    def describe(self, revision, model):
        if self.revision == revision:
            return self.geoms
        geoms = []
        meshes = {"robot": {}, "props": {}}
        for i in range(model.ngeom):
            mat = int(model.geom_matid[i])
            rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i]
            if model.geom_group[i] > 2 or not rgba[3]:
                continue
            material = model.material(mat).name if mat >= 0 else ""
            geom = dict(
                id=i,
                type=int(model.geom_type[i]),
                rgba=rgba.tolist(),
                material=material,
                size=model.geom_size[i].tolist(),
                roughness=float(model.mat_roughness[mat]) if mat >= 0 else 0,
                metallic=float(model.mat_metallic[mat]) if mat >= 0 else 0,
            )
            if geom["type"] == mujoco.mjtGeom.mjGEOM_MESH:
                group = "props" if material.startswith("dw_") else "robot"
                mesh = int(model.geom_dataid[i])
                geom["group"] = group
                geom["mesh"] = meshes[group].setdefault(mesh, len(meshes[group]))
            geoms.append(geom)

        groups, blobs = {}, {}
        for group, indices in meshes.items():
            if not indices:
                continue
            signature = hashlib.sha256()
            arrays = []
            for mesh in indices:
                v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
                vertices = model.mesh_vert[v : v + model.mesh_vertnum[mesh]]
                faces = model.mesh_face[f : f + model.mesh_facenum[mesh]]
                signature.update(struct.pack("<II", len(vertices), len(faces)))
                signature.update(vertices)
                signature.update(faces)
                arrays.append((vertices, faces))
            fingerprint = signature.digest()
            if group in self.groups and self.groups[group][0] == fingerprint:
                _, path = self.groups[group]
                blob = self.blobs[path]
            else:
                packet = b"".join(mesh_packet(v, f) for v, f in arrays)
                path = "/display-mesh/" + hashlib.sha256(packet).hexdigest()
                blob = gzip.compress(packet, compresslevel=1, mtime=0)
            groups[group] = (fingerprint, path)
            blobs[path] = blob
        self.groups, self.blobs = groups, blobs
        self.revision = revision
        self.geoms = {"geoms": geoms, "bundles": {g: v[1] for g, v in groups.items()}}
        return self.geoms


def display_pose(data):
    return {
        "positions": data.geom_xpos.ravel().tolist(),
        "rotations": data.geom_xmat.ravel().tolist(),
    }
