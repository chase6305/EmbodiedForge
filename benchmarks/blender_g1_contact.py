"""Render the recorded fingertip poses with Blender Cycles on the CPU.

Run with Blender in background mode after capture_g1_hand_camera.py. A
take such as --take detail 180-275 names an inclusive range of physics
ticks. Repeating a command validates and skips its completed frames.
"""

import argparse
import hashlib
import json
import sys
from math import radians
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def assign(tree, slot, value):
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, slot)
    else:
        slot.default_value = value


def paint(name, color, rough, metal=0.0, glow=0.0):
    material = bpy.data.materials.new(name)
    if material.node_tree is None:
        material.use_nodes = True
    bs = material.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if glow:
        bs.inputs["Emission Color"].default_value = (*color, 1)
        bs.inputs["Emission Strength"].default_value = glow
    return material


def leather(radius):
    mat = paint("Channelled rubber", (0.73, 0.135, 0.026), 0.54)
    tree = mat.node_tree
    nodes = tree.nodes
    bs = nodes.get("Principled BSDF")

    def op(name, a, b=None):
        n = nodes.new("ShaderNodeMath")
        n.operation = name
        assign(tree, n.inputs[0], a)
        if b is not None:
            assign(tree, n.inputs[1], b)
        return n.outputs[0]

    coord = nodes.new("ShaderNodeTexCoord").outputs["Object"]
    unit = nodes.new("ShaderNodeVectorMath")
    unit.operation = "NORMALIZE"
    assign(tree, unit.inputs[0], coord)
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    assign(tree, xyz.inputs[0], unit.outputs[0])
    x, y, z = [op("ABSOLUTE", h) for h in xyz.outputs]
    # Same three channels as the procedural court texture, in local ball axes.
    inner = op(
        "SUBTRACT", op("SUBTRACT", y, 0.46), op("MULTIPLY", 0.31, op("MULTIPLY", x, x))
    )
    gap = op("MINIMUM", op("MINIMUM", x, z), op("ABSOLUTE", inner))
    shade = op(
        "MINIMUM",
        1.0,
        op("MAXIMUM", 0.0, op("MULTIPLY", 1 / 0.013, op("SUBTRACT", gap, 0.021))),
    )
    cells = nodes.new("ShaderNodeTexVoronoi")
    cells.voronoi_dimensions = "3D"
    cells.feature = "F1"
    cells.inputs["Randomness"].default_value = 0.83
    cells.inputs["Scale"].default_value = radius / 0.0022
    assign(tree, cells.inputs["Vector"], unit.outputs[0])
    d = op("MINIMUM", 1.0, op("MULTIPLY", cells.outputs["Distance"], 1.76))
    height = op("SUBTRACT", 1.0, op("MULTIPLY", d, d))
    tint = nodes.new("ShaderNodeMixRGB")
    tint.inputs[1].default_value = (0.008, 0.006, 0.004, 1)
    tint.inputs[2].default_value = (0.61, 0.087, 0.012, 1)
    assign(
        tree,
        tint.inputs[0],
        op("MULTIPLY", shade, op("ADD", 0.75, op("MULTIPLY", 0.25, height))),
    )
    assign(tree, bs.inputs["Base Color"], tint.outputs[0])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.75
    bump.inputs["Distance"].default_value = 0.00055
    assign(
        tree,
        bump.inputs["Height"],
        op("MULTIPLY", shade, op("ADD", 0.76, op("MULTIPLY", 0.24, height))),
    )
    assign(tree, bs.inputs["Normal"], bump.outputs[0])
    return mat


def place(scene, obj):
    scene.collection.objects.link(obj)
    return obj


def sphere(scene, radius, n=512):
    # Use rings with equal angular spacing. No displacement of the surface.
    phi = np.arange(n) * 2 * np.pi / n
    theta = np.arange(1, n // 2)[:, None] * 2 * np.pi / n
    v = np.stack(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.broadcast_to(np.cos(theta), (len(theta), n)),
        ],
        axis=-1,
    )
    xyz = radius * np.vstack(([0, 0, 1], v.reshape(-1, 3), [0, 0, -1]))
    a = 1 + np.arange(n * len(theta)).reshape(-1, n)
    b = np.roll(a, -1, axis=1)
    quad = np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=-1)
    faces = quad.reshape(-1, 4).tolist()
    faces.extend((0, int(i), int(j)) for i, j in zip(a[0], b[0], strict=True))
    faces.extend(
        (len(xyz) - 1, int(j), int(i)) for i, j in zip(a[-1], b[-1], strict=True)
    )
    mesh = bpy.data.meshes.new("Ball surface")
    mesh.from_pydata(xyz.tolist(), [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), np.bool_))
    return place(scene, bpy.data.objects.new("Ball", mesh))


def meshes(scene, meta, data):
    common = dict(
        black=paint("Graphite", (0.011, 0.017, 0.027), 0.36, 0.13),
        silver=paint("Enamel", (0.69, 0.753, 0.79), 0.31, 0.24),
    )
    rubber = paint("Rubber", (0.014, 0.019, 0.024), 0.46, 0.04)
    items = []
    for i, (part, material) in enumerate(
        zip(meta["bodies"], meta["materials"], strict=True)
    ):
        src = data[f"vertices_{i}"]
        tri = data[f"faces_{i}"]
        mesh = bpy.data.meshes.new(part)
        mesh.from_pydata(src.tolist(), [], tri.tolist())
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", np.ones(len(tri), np.bool_))
        mesh.set_sharp_from_angle(angle=radians(40))
        link = place(scene, bpy.data.objects.new(part, mesh))
        link.data.materials.append(
            rubber if "wrist_yaw" in part and material == "black" else common[material]
        )
        items.append(link)
    ball = sphere(scene, meta["radius"])
    ball.data.materials.append(leather(meta["radius"]))
    return [*items, ball]


def stage(scene):
    scene.world = bpy.data.worlds.new("Court atmosphere")
    scene.world.color = (0.026, 0.043, 0.072)

    def box(name, center, size, material):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
        obj = bpy.context.object
        obj.name = name
        obj.dimensions = size
        obj.data.materials.append(material)

    ink = paint("Arena walls", (0.022, 0.043, 0.065), 0.8)
    pad = paint("Padding", (0.035, 0.081, 0.107), 0.49)
    pale = paint("Court marks", (0.62, 0.69, 0.61), 0.38)
    glow = paint("Aisle light", (0.12, 0.48, 0.57), 0.44, glow=0.55)
    oak = paint("Maple", (0.45, 0.264, 0.12), 0.36)
    box("Floor", (0, 0, -0.052), (20, 20, 0.10), oak)
    box("Lane", (-1, 0, -0.005), (5.8, 4.6, 0.01), pad)
    for s in (-1, 1):
        box("Stripe", (-1, 2.325 * s, -0.003), (5.8, 0.05, 0.006), pale)
        for axis in range(2):

            def wall(name, dist, h, w, t, height, mat, s=s, axis=axis):
                center = [dist * s, 0, h]
                size = [t, w, height]
                if axis:
                    center[:2] = center[1::-1]
                    size[:2] = size[1::-1]
                box(name, center, size, mat)

            wall("Backdrop", 8, 3.0, 16, 0.12, 6.0, ink)
            wall("Wall pads", 7.91, 0.61, 16, 0.1, 1.22, pad)
            wall("Trim", 7.84, 1.29, 16, 0.04, 0.026, glow)
            for k in (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0):
                pos = [s * 7.9, k, 3.29]
                if axis:
                    pos[0], pos[1] = pos[1], pos[0]
                box("Uprights", pos, (0.14, 0.14, 3.9), pad)

    def area(name, origin, power, size, width, tint):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = power
        light.shape = "RECTANGLE"
        light.size = size
        light.size_y = width
        light.color = tint
        obj = place(scene, bpy.data.objects.new(name, light))
        obj.location = origin
        obj.rotation_euler = (
            (Vector((-2, 0.45, 1.18)) - Vector(origin))
            .to_track_quat("-Z", "Y")
            .to_euler()
        )

    area("Overhead", (-0.5, -1, 3.9), 184.0, 1.8, 2.7, (1.0, 0.89, 0.77))
    area("Rim", (-2.3, 2.2, 2.75), 137.0, 2.3, 0.34, (0.56, 0.77, 1.0))
    area("Strip", (-3.95, -0.75, 1.65), 83.0, 0.36, 2.0, (0.78, 0.9, 1.0))
    area("Backboard", (0.8, 2.15, 1.69), 117.0, 1.35, 1.45, (1.0, 0.87, 0.72))
    area("Return", (-1, -1, 0.4), 21.0, 1.9, 0.74, (0.76, 0.88, 1.0))


def camera_pose(key, center, pads):
    if key == "full":
        both = pads.mean(axis=(0, 1))
        return (
            0.60 * center + 0.40 * both + np.array([-0.072, 0.005, -0.074]),
            (0.084, -1.15, 0.065),
            45,
        )
    if key == "left":
        left = pads[0].mean(axis=0)
        return 0.20 * center + 0.80 * left, (0.43, -0.15, 0.059), 51
    if key not in ("detail", "track"):
        raise ValueError("Invalid camera")

    # Camera roll follows the hand so index, middle and ring stay in order.
    hand = pads[1, :2].mean(axis=0)
    out = hand - center
    out /= np.linalg.norm(out)
    spread = pads[1, 2] - pads[1, 0]
    spread /= np.linalg.norm(spread)
    front = np.cross(out, spread)
    front /= np.linalg.norm(front)
    mid = 0.88 * hand + 0.12 * center
    if key == "detail":
        return mid, front * 0.29 + out * 0.055, 64
    return mid, front * 0.33 + out * 0.19 + spread * 0.18, 49


def setup(width, samples, threads):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = False
    render.threads_mode = "FIXED"
    render.threads = threads
    render.resolution_percentage = 100
    render.resolution_x = width
    render.resolution_y = width * 9 // 16
    render.use_persistent_data = True
    render.use_motion_blur = False
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.compression = 16
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.07
    stage(scene)
    camera = place(
        scene, bpy.data.objects.new("Hand camera", bpy.data.cameras.new("Hand camera"))
    )
    camera.data.sensor_width = 36.0
    camera.data.clip_start = 0.009
    camera.data.clip_end = 28
    camera.data.dof.use_dof = True
    camera.data.dof.aperture_fstop = 23
    scene.camera = camera
    return scene, camera


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ticks(seq, count):
    for item in seq.split(","):
        span, _, stride = item.partition(":")
        ends = list(map(int, span.split("-")))
        step = int(stride or "1")
        if len(ends) > 2 or step < 1 or not 0 <= ends[0] <= ends[-1] < count:
            raise ValueError("Invalid tick range")
        yield from range(ends[0], ends[-1] + 1, step)


def render(capture, output, shots, width, samples, threads):
    if min(width, samples, threads) < 1 or width % 16:
        raise ValueError("Use a width divisible by 16 and positive samples and threads")
    meta = json.loads((capture / "run.json").read_bytes())
    src = capture / "scene.npz"
    if meta["kind"] != "g1-hand-camera" or digest(src) != meta["scene_sha256"]:
        raise ValueError("Changed hand camera geometry")
    spec = dict(
        kind="g1-hand-camera-frames",
        width=width,
        height=width * 9 // 16,
        samples=samples,
        scene_sha256=meta["scene_sha256"],
        blender=bpy.app.version_string,
        script_sha256=digest(Path(__file__)),
    )
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != spec:
            raise ValueError("Use a new folder for different rendering settings")
    else:
        with manifest.open("x") as out:
            json.dump(spec, out, indent=2)
    scene, camera = setup(width, samples, threads)
    with np.load(src, allow_pickle=False) as data:
        models = meshes(scene, meta, data)
        poses = data["transforms"]
        pads = data["pads"]
    for view, seq in shots:
        if view not in ("full", "left", "track", "detail"):
            raise ValueError("Unknown hand camera")
        for k in ticks(seq, meta["count"]):
            path = output / f"{view}-{k:04d}.png"
            check = path.with_suffix(".sha256")
            if check.exists():
                if digest(path) != check.read_text():
                    raise ValueError(f"Hand camera frame changed at {path}")
                continue
            if path.exists():
                raise FileExistsError(path)
            for obj, transform in zip(models, poses[k], strict=True):
                obj.matrix_world = Matrix(transform)
            point, offset, lens = camera_pose(view, poses[k, -1, :3, 3], pads[k])
            camera.location = Vector(point) + Vector(offset)
            if view in ("detail", "track"):
                z = Vector(offset).normalized()
                lateral = Vector(pads[k, 1, 2] - pads[k, 1, 0])
                x = (lateral - z * lateral.dot(z)).normalized()
                y = z.cross(x)
                camera.rotation_euler = Matrix((x, y, z)).transposed().to_euler()
            else:
                camera.rotation_euler = (
                    (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()
                )
            camera.data.lens = lens
            camera.data.dof.focus_distance = Vector(offset).length - 0.008
            temp = path.with_suffix(".partial.png")
            scene.render.filepath = str(temp)
            bpy.ops.render.render(write_still=True)
            temp.replace(path)
            with check.open("x") as out:
                out.write(digest(path))
            print(view, k, path.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--take", nargs=2, action="append", dest="shots", required=True)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    render(**vars(p.parse_args(sys.argv[sys.argv.index("--") + 1 :])))
