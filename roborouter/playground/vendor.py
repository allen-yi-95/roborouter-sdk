"""Pinned browser assets served from loopback, without a CDN or Node runtime."""

from functools import lru_cache
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
from threading import Lock

import httpx

from .install_assets import target


PACKAGES = {
    "mujoco": (
        "https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-4.1.0.tgz",
        "d312a6de29c529eb8a928f487e670346abee6e1dcd632bd3e9765b559eabc900",
    ),
    "three": (
        "https://registry.npmjs.org/three/-/three-0.180.0.tgz",
        "ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144",
    ),
}
FILES = {
    "mujoco.js": ("mujoco", "mujoco.js"),
    "mujoco.wasm": ("mujoco", "mujoco.wasm"),
    "three.module.min.js": ("three", "build/three.module.min.js"),
    "three.core.min.js": ("three", "build/three.core.min.js"),
    "OrbitControls.js": ("three", "examples/jsm/controls/OrbitControls.js"),
}


_locks = {name: Lock() for name in PACKAGES}


@lru_cache(maxsize=2)
def package(name):
    url, digest = PACKAGES[name]
    cache = target / "viewer"
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / (digest + ".tgz")
    blob = path.read_bytes() if path.exists() else b""
    if hashlib.sha256(blob).hexdigest() != digest:
        response = httpx.get(url, timeout=60)
        response.raise_for_status()
        blob = response.content
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("Browser package digest mismatch")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(blob)

        Path(temp.name).replace(path)
    with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
        return {
            file: archive.extractfile("package/" + member).read()
            for file, (owner, member) in FILES.items()
            if name == owner
        }


def asset(name):
    owner = FILES[name][0]
    with _locks[owner]:
        data = package(owner)[name]
    if name == "OrbitControls.js":
        data = data.replace(b"from 'three';", b"from './three.module.min.js';")
    return data
