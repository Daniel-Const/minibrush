"""Builds Snelly the snail, minibrush's mascot and test model.

Run it with `cargo xtask snelly`. The shape comes from the mockup in
docs/superpowers/specs/assets. Points are worked out in the side view first,
as (forward, up), then placed in Blender's space, where Snelly faces -Y and
is the same on both sides of X = 0.
"""

import math
import sys

import bpy
from mathutils import Vector

# The main shade of each ramp in the mockup.
COLOURS = {
    "Body": "#7cc451",
    "Shell": "#f28b3c",
    "Eye": "#ffffff",
    "Jetpack": "#9ba8bf",
    "Flame": "#ffc93c",
    "Strap": "#2f2b52",
}

FRAMES = 24
FPS = 24

SHELL_CENTRE = (-0.15, 1.04)
EYE_SIDE = 0.26
TANK_FORWARD = -1.29
TANK_SIDE = 0.24


def at(forward, up, side=0.0):
    return Vector((side, -forward, up))


# ---------- shapes: a list of points and a list of faces ----------


def flipped(face):
    """The same face from behind, split into triangles along the same diagonal."""
    return (face[0], *reversed(face[1:]))


def facing_out(verts, faces):
    """Turns a closed shape the right way out if it is inside out."""
    volume = 0.0
    for face in faces:
        a = verts[face[0]]
        for b, c in zip(face[1:], face[2:]):
            volume += a.dot(verts[b].cross(verts[c]))
    return verts, faces if volume > 0 else [flipped(f) for f in faces]


def other_side(verts, faces):
    return [Vector((-v.x, v.y, v.z)) for v in verts], [flipped(f) for f in faces]


def symmetrical(verts, faces):
    """Replaces the X < 0 half with an exact mirror image of the other half."""

    def key(v, sign=1):
        return round(sign * v.x, 4), round(v.y, 4), round(v.z, 4)

    index = {key(v): i for i, v in enumerate(verts)}
    partner = [index[key(v, -1)] for v in verts]
    verts = [
        v if v.x >= 0 else Vector((-verts[p].x, verts[p].y, verts[p].z))
        for v, p in zip(verts, partner)
    ]
    out = []
    for face in faces:
        middle = sum(verts[i].x for i in face)
        if middle > -1e-4:
            out.append(face)
        if middle > 1e-4:
            out.append(flipped([partner[i] for i in face]))
    return verts, out


def cap(ring):
    """Covers a ring of 4 or 6 with quads."""
    if len(ring) == 4:
        return [tuple(ring)]
    a, b, c, d, e, f = ring
    return [(f, a, b, e), (e, b, c, d)]


def tube(rings, point=None):
    """Joins rings of points into a closed shape, ending in a point if given."""
    n = len(rings[0])
    verts = [v for ring in rings for v in ring]
    faces = cap(range(n))
    for j in range(len(rings) - 1):
        for k in range(n):
            m = (k + 1) % n
            faces.append((j * n + k, (j + 1) * n + k, (j + 1) * n + m, j * n + m))
    last = [len(verts) - n + k for k in range(n)]
    if point is None:
        faces += [flipped(f) for f in cap(last)]
    else:
        verts.append(point)
        faces += [(a, len(verts) - 1, b) for a, b in zip(last, last[1:] + last[:1])]
    return facing_out(verts, faces)


def loft(path, sides):
    """Rings along a path of (forward, up, side, half width, half height)."""
    rings = []
    for i, (forward, up, side, width, height) in enumerate(path):
        before, after = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
        df, du = after[0] - before[0], after[1] - before[1]
        length = math.hypot(df, du)
        ring = []
        for k in range(sides):
            turn = (k + 0.5) / sides * math.tau
            h = math.cos(turn) * height / length
            ring.append(at(forward - du * h, up + df * h, side + math.sin(turn) * width))
        rings.append(ring)
    return rings


def box(centre, half):
    square = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    rings = [
        [centre + Vector((x * half.x, y * half.y, z * half.z)) for x, y in square]
        for z in (-1, 1)
    ]
    return tube(rings)


# ---------- the parts ----------


def body():
    path = [
        (-1.55, 0.1, 0, 0.14, 0.075),
        (-1.0, 0.17, 0, 0.34, 0.17),
        (-0.2, 0.25, 0, 0.53, 0.25),
        (0.55, 0.26, 0, 0.5, 0.26),
        (0.98, 0.52, 0, 0.42, 0.28),
        (1.12, 0.95, 0, 0.37, 0.31),
        (1.13, 1.3, 0, 0.27, 0.22),
    ]
    rings = loft(path, 6)
    # Both ends come to a blunt edge. Were they flat, their two quads could be
    # read as a slanted one with a triangle either side.
    for ring, push in (rings[0], at(-0.04, 0)), (rings[-1], at(0, 0.05)):
        for k in (1, 4):
            ring[k] += push
    return symmetrical(*tube(rings))


def shell():
    """A coil of eight flat sides a turn, stepping down from the middle.

    `top` runs along the raised edge of the coil from the middle outwards, and
    `foot` along the bottom of the step beside it, where the next turn starts.
    On the last turn the coil bends over to the `rim` instead.
    """
    last = 18
    start = last - 8  # where the last turn begins
    turn = [math.radians(-67.5 + 45 * (last - i)) for i in range(last + 1)]
    out = [(last - i) / 8 for i in range(last + 1)]  # turns from the outer end

    verts = []

    def add(radius, i, side):
        verts.append(
            at(
                SHELL_CENTRE[0] + radius * math.cos(turn[i]),
                SHELL_CENTRE[1] + radius * math.sin(turn[i]),
                side,
            )
        )
        verts.append(Vector((-verts[-1].x, verts[-1].y, verts[-1].z)))
        return len(verts) - 2

    top_radius = [0.76 - 0.255 * o for o in out]
    top_side = [0.37 + 0.1 * min(o, out[8]) for o in out]
    rim_radius = [0.94 - 0.17 * o for o in out]
    rim_side = 0.22
    step = 0.1

    top = [add(top_radius[i], i, top_side[i]) for i in range(last + 1)]
    rim = {i: add(rim_radius[i], i, rim_side) for i in range(start, last + 1)}
    # The step leans out more and more, until its foot lies on the slope from
    # the top to the rim.
    slope = (rim_radius[start] - top_radius[start]) / (top_side[start] - rim_side)
    lean = [step * (0.3 + (slope - 0.3) * i / start) for i in range(start + 1)]
    foot = [
        add(top_radius[i] + lean[i], i, top_side[i] - step) for i in range(start + 1)
    ]

    faces = [
        # The flat middle.
        (top[0], top[1], top[2], top[3]),
        (top[0], top[3], top[4], top[5]),
        (top[0], top[5], top[6], top[7]),
        (top[0], top[7], top[8]),
        # The step where the coil starts.
        (top[0], top[8], foot[0]),
        (top[start], foot[start], top[start + 1]),
        (foot[start], rim[start], rim[start + 1], top[start + 1]),
        # The opening, which sits on the body.
        (foot[start], top[last], rim[last], rim[start]),
    ]
    for i in range(start):
        faces.append((top[i], foot[i], foot[i + 1], top[i + 1]))
        faces.append((foot[i], top[i + 8], top[i + 9], foot[i + 1]))
    for i in range(start + 1, last):
        faces.append((top[i], rim[i], rim[i + 1], top[i + 1]))
    faces += [flipped([i + 1 for i in f]) for f in faces]
    for i in range(start, last):
        faces.append((rim[i], rim[i] + 1, rim[i + 1] + 1, rim[i + 1]))
    faces.append((rim[last], rim[last] + 1, rim[start] + 1, rim[start]))
    return facing_out(verts, faces)


def stalk():
    path = [(1.14, 1.2, 0.14, 0.065, 0.065), (1.24, 1.72, EYE_SIDE - 0.02, 0.065, 0.065)]
    return tube(loft(path, 4))


def eye():
    return box(at(1.26, 1.84, EYE_SIDE), Vector((0.18, 0.18, 0.18)))


def tank():
    return tube(
        loft(
            [
                (TANK_FORWARD, 0.88, TANK_SIDE, 0.14, 0.14),
                (TANK_FORWARD, 1.04, TANK_SIDE, 0.21, 0.21),
                (TANK_FORWARD, 1.58, TANK_SIDE, 0.21, 0.21),
                (TANK_FORWARD, 1.84, TANK_SIDE, 0.08, 0.08),
            ],
            6,
        )
    )


def flame():
    path = [
        (TANK_FORWARD, 0.92, TANK_SIDE, 0.1, 0.1),
        (TANK_FORWARD, 0.7, TANK_SIDE, 0.16, 0.16),
    ]
    return tube(loft(path, 4), at(TANK_FORWARD, 0.36, TANK_SIDE))


def pack():
    """The block between the tanks that rests on the shell."""
    return symmetrical(*box(at(-1.13, 1.27), Vector((0.12, 0.17, 0.2))))


def strap():
    """A belt pulled tight around the tanks and the shell.

    It lies in one tilted plane. `path` goes round half of it as
    (distance along the plane, side).
    """
    tilt = math.radians(15)
    along = Vector((0, -math.cos(tilt), math.sin(tilt)))
    across = Vector((0, math.sin(tilt), math.cos(tilt)))
    centre = at(TANK_FORWARD, 1.24)
    thick, half_width = 0.075, 0.08
    path = [(-0.22, 0.35), (0, 0.48), (1.55, 0.44), (1.775, 0.23)]
    path += [(s, -x) for s, x in reversed(path)]

    rings = []
    for i, here in enumerate(path):
        here = Vector(here)
        before = (here - Vector(path[i - 1])).normalized()
        after = (Vector(path[(i + 1) % len(path)]) - here).normalized()
        # Away from the shell, as far as keeps both neighbours the same thickness.
        outwards = Vector((-before.y - after.y, before.x + after.x)).normalized()
        outwards *= thick / outwards.dot(Vector((-before.y, before.x)))
        inner, outer = (
            centre + along * p.x + Vector((p.y, 0, 0)) for p in (here, here + outwards)
        )
        up = across * half_width
        rings.append([inner - up, outer - up, outer + up, inner + up])

    n = len(rings)
    verts = [v for ring in rings for v in ring]
    faces = [
        (4 * i + k, 4 * j + k, 4 * j + (k + 1) % 4, 4 * i + (k + 1) % 4)
        for i, j in zip(range(n), [*range(1, n), 0])
        for k in range(4)
    ]
    return symmetrical(*facing_out(verts, faces))


# ---------- Blender ----------


def linear(hex_colour):
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]


def make_materials():
    for name, colour in COLOURS.items():
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        material.use_backface_culling = True
        shader = material.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (*linear(colour), 1)
        shader.inputs["Metallic"].default_value = 0
        shader.inputs["Roughness"].default_value = 1


def make_rig():
    armature = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Snelly", armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, start in [
        ("Root", None, at(0, 0)),
        ("Head", "Root", at(1.05, 0.7)),
        ("Eye.L", "Head", at(1.24, 1.66, EYE_SIDE)),
        ("Eye.R", "Head", at(1.24, 1.66, -EYE_SIDE)),
        ("Jetpack", "Root", at(TANK_FORWARD, 1.28)),
    ]:
        bone = armature.edit_bones.new(name)
        bone.head = start
        bone.tail = start + Vector((0, 0, 0.3))  # upright, so its Y is up
        bone.parent = armature.edit_bones[parent] if parent else None
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def add_part(rig, name, material, shape, bone):
    """`bone` is a bone's name, or gives one for a point."""
    verts, faces = shape
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.shade_flat()
    mesh.materials.append(bpy.data.materials[material])
    part = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(part)
    part.parent = rig
    part.modifiers.new("Rig", "ARMATURE").object = rig
    for i, v in enumerate(verts):
        group = bone if isinstance(bone, str) else bone(v)
        weights = part.vertex_groups.get(group) or part.vertex_groups.new(name=group)
        weights.add([i], 1, "REPLACE")


def make_parts(rig):
    add_part(rig, "Body", "Body", body(), lambda v: "Head" if v.z > 0.7 else "Root")
    add_part(rig, "Shell", "Shell", shell(), "Root")
    add_part(rig, "Pack", "Jetpack", pack(), "Jetpack")
    add_part(
        rig, "Strap", "Strap", strap(), lambda v: "Jetpack" if -v.y < -1 else "Root"
    )
    for side, place in ("L", lambda *shape: shape), ("R", other_side):
        eye_bone = f"Eye.{side}"
        add_part(
            rig,
            f"Stalk.{side}",
            "Body",
            place(*stalk()),
            lambda v, eye_bone=eye_bone: eye_bone if v.z > 1.5 else "Head",
        )
        add_part(rig, f"Eyeball.{side}", "Eye", place(*eye()), eye_bone)
        add_part(rig, f"Tank.{side}", "Jetpack", place(*tank()), "Jetpack")
        add_part(rig, f"Flame.{side}", "Flame", place(*flame()), "Jetpack")


def animate(rig):
    """A gentle hover, with the eyes and jetpack a little behind the rest."""
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 0, FRAMES
    rig.animation_data_create().action = bpy.data.actions.new("Bob")

    def height(frame):
        return 0.04 * math.sin(frame % FRAMES / FRAMES * math.tau)

    for name, late in ("Root", 0), ("Eye.L", 3), ("Eye.R", 3), ("Jetpack", 2):
        bone = rig.pose.bones[name]
        for frame in range(FRAMES + 1):
            # A child moves with Root, so it only needs the difference.
            up = height(frame - late) - height(frame) if late else height(frame)
            bone.location = (0, up, 0)
            bone.keyframe_insert("location", frame=frame)


def main(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make_materials()
    rig = make_rig()
    make_parts(rig)
    animate(rig)
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        export_texcoords=False,
        export_animations=True,
        export_skins=True,
        export_draco_mesh_compression_enable=False,
        export_meshopt_compression_enable=False,
    )


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
