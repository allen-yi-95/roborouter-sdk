"""Datumwell tabletop props. Dimensions in the shape recipes are millimetres."""

from dataclasses import dataclass
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class Prop:
    label: str
    kind: str
    # Interior half-widths for the placement test. Round vessels use one radius.
    opening: tuple = ()
    rim: float = 0


CATALOG = {
    "apple": Prop("Red apple", "object"),
    "pear": Prop("Green pear", "object"),
    "banana": Prop("Banana", "object"),
    "lemon": Prop("Lemon", "object"),
    "pepper": Prop("Bell pepper", "object"),
    "can": Prop("Tomato tin", "object"),
    "block": Prop("Wooden block", "object"),
    "plate": Prop("Dinner plate", "container", (0.067,), 0.014),
    "bowl": Prop("Stoneware bowl", "container", (0.052,), 0.044),
    "tray": Prop("Serving tray", "container", (0.076, 0.051), 0.018),
    "basket": Prop("Produce crate", "container", (0.064, 0.046), 0.037),
}
MATERIALS = {
    "table": (".81 .72 .59", 0.77, 0),
    # Display RGB, PBR roughness, metallic factor.
    "apple": (" .72 .055 .035", 0.38, 0),
    "pear": (".57 .67 .12", 0.64, 0),
    "banana": (".96 .75 .12", 0.52, 0),
    "lemon": (".91 .75 .065", 0.62, 0),
    "pepper": (".83 .22 .04", 0.32, 0),
    "stem": (".29 .18 .07", 0.86, 0),
    "leaf": (".20 .36 .085", 0.65, 0),
    "tin": (".64 .66 .64", 0.29, 0.67),
    "paper": (".67 .16 .095", 0.78, 0),
    "ivory": (".94 .88 .71", 0.62, 0),
    "porcelain": (".86 .84 .75", 0.27, 0),
    "cobalt": (".16 .31 .49", 0.24, 0),
    "celadon": (".23 .49 .43", 0.34, 0),
    "clay": (".57 .39 .24", 0.84, 0),
    "maple": (".69 .47 .26", 0.72, 0),
    "wood": (".46 .29 .16", 0.78, 0),
    "blue": (".18 .40 .56", 0.64, 0),
}


def default_assets(hardware):
    if hardware == "mirror":
        return ()
    if hardware == "ur5e":
        return ("apple", "pear", "banana", "plate", "bowl")
    return ("apple", "plate")


def selection(ids):
    if not isinstance(ids, (list, tuple)) or not all(
        isinstance(i, str) and i in CATALOG for i in ids
    ):
        raise ValueError("Unknown tabletop asset")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate tabletop asset")
    return tuple(i for i in CATALOG if i in ids)


def body_name(hardware, key):
    return "red_block" if hardware == "ur5e" and key == "apple" else key


def numbers(values):
    return " ".join(f"{n:.7g}" for n in values)


def mm(*values):
    return numbers(v * 0.001 for v in values)


def geom(body, shape, material, mass=0, **attrs):
    if not mass:
        attrs.update(contype="0", conaffinity="0")
    return ET.SubElement(
        body, "geom", type=shape, material="dw_" + material, mass=str(mass), **attrs
    )


def surface(asset, body, name, rings, material, mass=0, annular=False):
    """Closed triangle surface from equally sized rings, in bottom-to-top order."""
    n = len(rings[0])
    vertices = [v for ring in rings for xyz in ring for v in xyz]
    faces = []
    for r in range(len(rings) if annular else len(rings) - 1):
        for i in range(n):
            a, b = r * n + i, r * n + (i + 1) % n
            c, d = (a + n) % (len(rings) * n), (b + n) % (len(rings) * n)
            faces.extend((a, b, d, a, d, c))
    last = (len(rings) - 1) * n
    for i in range(1, n - 1) if not annular else ():
        faces.extend((0, i + 1, i, last, last + i, last + i + 1))
    mesh = "dw_shape_" + name
    ET.SubElement(
        asset, "mesh", name=mesh, vertex=mm(*vertices), face=" ".join(map(str, faces))
    )
    geom(body, "mesh", material, mass, mesh=mesh)


def lathe(asset, body, name, profile, material, mass=0, lobes=0, annular=False):
    rings = []
    for radius, z in profile:
        ring = []
        for i in range(40):
            a = math.tau * i / 40
            r = radius * (1 + lobes * math.cos(5 * a))
            ring.append((r * math.cos(a), r * math.sin(a), z))
        rings.append(ring)
    surface(asset, body, name, rings, material, mass, annular)


def cylinder(body, material, radius, bottom, top, mass=0):
    geom(
        body,
        "cylinder",
        material,
        mass,
        size=mm(radius, (top - bottom) / 2),
        pos=mm(0, 0, (bottom + top) / 2),
    )


def box(body, material, half, pos, mass=0, **attrs):
    geom(body, "box", material, mass, size=mm(*half), pos=mm(*pos), **attrs)


def stalk(body, z, material="stem"):
    geom(body, "capsule", material, size=mm(2), fromto=mm(0, 0, z, 4, 0, z + 10))


def object_shape(asset, body, key):
    fruit = {
        "apple": (
            [
                (9, 0),
                (17, 2),
                (24, 10),
                (29, 25),
                (28, 38),
                (24, 47),
                (15, 51),
                (5, 47),
            ],
            0.035,
            47,
        ),
        "pear": (
            [(8, 0), (18, 4), (25, 14), (26, 26), (20, 38), (12, 48), (9, 60), (4, 64)],
            0.025,
            63,
        ),
        "pepper": (
            [(13, 0), (21, 3), (24, 16), (26, 35), (24, 44), (17, 48), (6, 42)],
            0.14,
            42,
        ),
    }
    if key in fruit:
        profile, lobes, z = fruit[key]
        lathe(asset, body, key, profile, key, 0.065, lobes)
        stalk(body, z, "leaf" if key == "pepper" else "stem")
        if key == "pear":
            geom(
                body,
                "ellipsoid",
                "leaf",
                size=mm(11, 4, 1),
                pos=mm(9, 0, 68),
                quat=".98 0 -.2 0",
            )
    elif key in ("banana", "lemon"):
        rings = []
        sections = (
            [
                (-52, 2, 23),
                (-46, 7, 18),
                (-32, 11, 10),
                (-8, 13, 0),
                (13, 12, -1),
                (33, 10, 6),
                (48, 6, 17),
                (54, 2, 25),
            ]
            if key == "banana"
            else [
                (-34, 2, 0),
                (-30, 6, 0),
                (-25, 10, 0),
                (-17, 17, 0),
                (0, 21, 0),
                (17, 18, 0),
                (26, 11, 0),
                (30, 6, 0),
                (35, 2, 1),
            ]
        )
        for x, rise, offset in sections:
            rings.append(
                [
                    (
                        x,
                        rise * math.cos(math.tau * i / 20),
                        (15 if key == "banana" else 21)
                        + offset
                        + rise * math.sin(math.tau * i / 20),
                    )
                    for i in range(20)
                ]
            )
        surface(asset, body, key, rings, key, 0.055)
        if key == "banana":
            geom(body, "capsule", "stem", size=mm(2.5), fromto=mm(51, 0, 36, 56, 0, 44))
    elif key == "can":
        cylinder(body, "tin", 19, 0, 51, 0.065)
        cylinder(body, "paper", 19.3, 3, 48)
        for z in (7, 10, 41):
            cylinder(body, "ivory", 19.5, z, z + 1)
        for z in (0, 49):
            cylinder(body, "tin", 20, z, z + 2)
        geom(body, "ellipsoid", "tin", size=mm(7, 4, 1), pos=mm(2, 0, 52))
    elif key == "block":
        box(body, "maple", (18, 18, 18), (0, 0, 18), 0.045)
        for z in (5, 30):
            box(body, "blue", (18.2, 18.2, 1.5), (0, 0, z))


def dish(asset, body, key):
    plate = key == "plate"
    # Closed profile turns back down inside the vessel. A convex collision hull
    # across this mesh would seal the mouth, so we build separate wall segments.
    profile = (
        [
            (32, 0),
            (42, 1),
            (58, 4),
            (74, 9),
            (77, 12),
            (76, 14),
            (72, 14),
            (57, 8),
            (42, 5),
            (2, 5),
        ]
        if plate
        else [
            (25, 0),
            (32, 2),
            (40, 9),
            (49, 24),
            (58, 40),
            (58, 44),
            (54, 44),
            (53, 40),
            (44, 26),
            (35, 12),
            (25, 5),
            (2, 5),
        ]
    )
    mat = "porcelain" if plate else "celadon"
    lathe(asset, body, key, profile, mat)
    r = 74 if plate else 57
    z = 11 if plate else 40
    lathe(
        asset,
        body,
        key + "_stripe",
        [(r - 0.5, z - 1), (r + 0.6, z), (r + 0.5, z + 1), (r - 0.5, z + 1)],
        "cobalt" if plate else "clay",
        annular=True,
    )
    floor = 42 if plate else 30
    hidden = dict(group="3", rgba="0 0 0 0", friction=".85 .015 .001")
    geom(body, "cylinder", mat, 0.14, size=mm(floor, 2.5), pos=mm(0, 0, 2.5), **hidden)
    # Each wedge follows the sloped wall from the floor to the rim. Adjacent
    # wedges meet but never span the vessel's interior.
    top = 14 if plate else 44
    radius = 76 if plate else 56
    for i in range(24):
        a = math.tau * i / 24
        mid = (floor + radius) / 2
        tangent = radius * math.tan(math.pi / 24)
        slant = math.hypot(radius - floor, top - 4)
        tilt = math.atan2(radius - floor, top - 4)
        xaxis = (-math.sin(a), math.cos(a), 0)
        yaxis = (
            -math.cos(a) * math.cos(tilt),
            -math.sin(a) * math.cos(tilt),
            math.sin(tilt),
        )
        box(
            body,
            mat,
            (tangent, 2, slant / 2),
            (mid * math.cos(a), mid * math.sin(a), (top + 4) / 2),
            0.006,
            xyaxes=numbers(xaxis + yaxis),
            **hidden,
        )


def rectangular(body, key):
    tray = key == "tray"
    x, y, h = (78, 53, 18) if tray else (67, 49, 37)
    mat = "maple" if tray else "wood"
    box(body, mat, (x, y, 2.5), (0, 0, 2.5), 0.15)
    # Low serving lip or open slatted crate, including solid corner posts.
    rails = [(5, h)] if tray else [(5, 16), (21, h)]
    for sign in (-1, 1):
        for bottom, top in rails:
            z = (bottom + top) / 2
            box(body, mat, (x, 2, (top - bottom) / 2), (0, sign * (y - 2), z), 0.012)
            box(body, mat, (2, y - 4, (top - bottom) / 2), (sign * (x - 2), 0, z), 0.01)
        for side in (-1, 1):
            if not tray:
                box(
                    body,
                    "maple",
                    (3, 3, h / 2),
                    (sign * (x - 5), side * (y - 5), h / 2),
                    0.004,
                )
    for k in (-1, 0, 1):
        box(body, "wood", (x - 5, 0.45, 0.15), (0, k * 21, 5.05))


def add_props(root, hardware, ids):
    asset, world = root.find("asset"), root.find("worldbody")
    textures = {
        "wood-grain": ("table", "wood", "maple"),
        "fruit-skin": ("apple", "pear", "pepper", "banana", "lemon"),
    }
    textured = {}
    for texture, keys in textures.items():
        ET.SubElement(
            asset,
            "texture",
            name=texture,
            type="2d",
            file=str(Path(__file__).with_name(texture + ".png")),
        )
        textured.update({k: texture for k in keys})
    desk = world.find("geom[@name='table']")
    if desk is not None:
        desk.attrib.pop("rgba", None)
        desk.set("material", "dw_table")
    for key, (rgb, rough, metal) in MATERIALS.items():
        ET.SubElement(
            asset,
            "material",
            name="dw_" + key,
            rgba=rgb.strip() + " 1",
            roughness=str(rough),
            metallic=str(metal),
            specular=str((1 - rough) * 0.65),
            shininess=str(1 - rough),
            **(
                {
                    "texture": textured[key],
                    "texuniform": "true",
                    "texrepeat": "3 3" if key == "table" else "12 12",
                }
                if key in textured
                else {}
            ),
        )
    # Slots keep small objects nearest the arm and separate the larger vessels.
    if hardware == "ur5e":
        picks = [
            (-0.10, -0.52),
            (-0.23, -0.45),
            (-0.08, -0.68),
            (-0.24, -0.61),
            (-0.34, -0.53),
            (-0.22, -0.76),
            (-0.37, -0.69),
        ]
        places = [(0.13, -0.52), (0.13, -0.71), (0.32, -0.52), (0.32, -0.71)]
    else:
        picks = [
            (0.23, 0),
            (0.19, -0.09),
            (0.30, -0.10),
            (0.30, 0.04),
            (0.17, 0.06),
            (0.20, -0.20),
            (0.33, -0.22),
        ]
        places = [(0.29, 0.16), (0.10, 0.22), (0.47, 0.04), (0.48, -0.14)]
    slots = {"object": iter(picks), "container": iter(places)}
    for key in ids:
        x, y = next(slots[CATALOG[key].kind])
        body = ET.SubElement(
            world, "body", name=body_name(hardware, key), pos=numbers((x, y, 0.002))
        )
        ET.SubElement(body, "freejoint")
        if CATALOG[key].kind == "object":
            object_shape(asset, body, key)
        elif key in ("plate", "bowl"):
            dish(asset, body, key)
        else:
            rectangular(body, key)


def placements(model, data, ids, hardware):
    result = {}
    for item in ids:
        if CATALOG[item].kind != "object":
            continue
        pos = data.body(body_name(hardware, item)).xipos
        for target in ids:
            shape = CATALOG[target]
            if not shape.opening:
                continue
            vessel = data.body(target)
            delta = vessel.xmat.reshape(3, 3).T @ (pos - vessel.xpos)
            inside = (
                np.linalg.norm(delta[:2]) < shape.opening[0]
                if len(shape.opening) == 1
                else np.all(np.abs(delta[:2]) < shape.opening)
            )
            if inside and 0 < delta[2] < shape.rim + 0.045:
                result[item] = target
    return result
