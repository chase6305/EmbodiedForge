"""Decorative geometry and procedural textures, loaded for replay only.

Use the stored physics states to pose the model. Static additions have no
collision masks and the resulting scene never supplies training gradients.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .scene import BALL_RADIUS, MULTI_FINGER, scene_xml


def _values(a):
    return " ".join(map(str, a))


def _shape(world, kind, mat, **attrs):
    return ET.SubElement(
        world, "geom", material=mat, type=kind, contype="0", conaffinity="0", **attrs
    )


def _court(world):
    def box(mat, pos, size):
        _shape(world, "box", mat, pos=_values(pos), size=_values(size))

    def beam(mat, p, q, width):
        _shape(world, "capsule", mat, size=str(width), fromto=_values([*p, *q]))

    def arc(mat, r, cx, a1, a2, width=0.022, n=48):
        for a in np.linspace(a1, a2, n, endpoint=False):
            mid = a + (a2 - a1) / (2 * n)
            length = r * np.tan((a2 - a1) / (2 * n))
            _shape(
                world,
                "box",
                mat,
                pos=_values([cx + r * np.cos(mid), r * np.sin(mid), 0.0025]),
                size=_values([width, length + 0.001, 0.00068]),
                euler=_values([0, 0, mid]),
            )

    g = world.find("geom[@name='floor']")
    g.attrib.update(material="wood", size="14 14 .1")
    # Lines and lacquered wood.
    box("lane", [-1.33, 0, 0], [2.89, 2.43, 0.001])
    for side in [-1, 1]:
        box("stripe", [-1.33, side * 2.445, 0.002], [2.89, 0.022, 0.00065])
        box("stripe", [-3.0, side * 7.5, 0.002], [4.56, 0.022, 0.00065])
        for x in (-0.7, -1.55, -2.4, -3.4):
            box("stripe", [x, side * 2.51, 0.002], [0.025, 0.065, 0.00065])
    box("stripe", [1.56, 0, 0.002], [0.025, 7.5, 0.00065])
    box("stripe", [-4.22, 0, 0.002], [0.022, 2.45, 0.00065])
    arc("stripe", 1.8, -4.22, -np.pi, np.pi)
    arc("stripe", 1.25, 0, 0.5 * np.pi, 1.5 * np.pi, n=32)
    arc("stripe", 6.75, 0, 0.48 * np.pi, 1.52 * np.pi, n=66)
    # Backboard trim and support.
    box("pad", [2.15, 0, 0.89], [0.23, 0.37, 0.89])
    box("dark", [2.15, 0, 2.05], [0.118, 0.118, 1.52])
    box("dark", [1.32, 0, 3.41], [0.854, 0.094, 0.11])
    for sign in (-1, 1):
        beam("steel", [1.95, 0.08 * sign, 2.65], [0.47, 0.57 * sign, 3.4], 0.042)
        box("edge", [0.399, sign * 0.902, 3.425], [0.022, 0.016, 0.545])
        box("edge", [0.376, sign * 0.294, 3.28], [0.002, 0.016, 0.236])
    for z in (2.9, 3.95):
        box("edge", [0.399, 0, z], [0.022, 0.912, 0.016])
    for z in (3.055, 3.505):
        box("edge", [0.376, 0, z], [0.002, 0.306, 0.016])
    box("orange", [0.303, 0, 3.034], [0.073, 0.052, 0.013])
    box("orange", [0.372, 0, 3.05], [0.007, 0.085, 0.065])
    world.find("geom[@name='board']").attrib.update(rgba=".48 .8 .89 .19")
    for g in world.findall("geom"):
        if g.get("name", "").startswith("rim_"):
            g.set("material", "orange")
            g.attrib.pop("rgba")
    # Padded walls.
    for s in (-1, 1):
        box("wall", [-2.25, s * 9.31, 3.5], [12, 0.12, 5.6])
        box("wall", [-2.25 + s * 12, 0, 3.5], [0.12, 9.4, 5.6])
        for h in (2.6, 5.53):
            box("led", [-2.25, 9.155 * s, h], [12, 0.009, 0.015])
            box("led", [-2.25 + 11.85 * s, 0, h], [0.009, 9.15, 0.015])
        for j in range(-9, 10):
            box("pad", [-2.25 + 11.83 * s, j, 0.97], [0.035, 0.477, 0.94])
            box("rib", [-2.25 + 11.82 * s, j, 4.21], [0.04, 0.052, 1.6])
        for j in range(-12, 12):
            box("pad", [-1.7 + j, 9.12 * s, 0.97], [0.477, 0.035, 0.94])
            box("rib", [-1.7 + j, 9.13 * s, 4.21], [0.052, 0.04, 1.6])


def visual_model(
    source,
    width,
    height,
    *,
    form="two-hand",
    broadcast=False,
    inscribed=False,
    middle_capsule=False,
    distal_capsules=False,
    ball_radius=BALL_RADIUS,
):
    inscribed = inscribed or middle_capsule or distal_capsules
    root = scene_xml(
        source,
        visuals=True,
        form=form,
        inscribed=inscribed,
        radius=ball_radius,
        middle_capsule=middle_capsule,
        distal_capsules=distal_capsules,
    )
    world = root.find("worldbody")
    assets = root.find("asset")
    # Keep the moving hand out of the final mesh slot. With MuJoCo 3.11
    # updating that slot via mjr_uploadMesh also hides the rendered sphere.
    hand = assets.find("mesh[@name='right_rubber_hand']")
    if hand is not None:
        assets.remove(hand)
        assets.insert(0, hand)
    ET.SubElement(root, "statistic", extent="10", center="-1 0 1.65")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth=str(width), offheight=str(height), fovy="36")
    ET.SubElement(
        vis,
        "quality",
        shadowsize="4096",
        offsamples="4",
        # Coarse polygons can leave a visible slit at a real fingertip contact.
        numslices="240" if inscribed else "48",
        numstacks="120" if inscribed else "24",
    )
    ET.SubElement(
        vis,
        "map",
        znear=".004",
        zfar="8",
        fogstart=".9",
        fogend="2.4",
        shadowscale="1.0",
        shadowclip="1.45",
    )
    ET.SubElement(vis, "rgba", fog=".025 .052 .08 1")
    ET.SubElement(
        vis,
        "headlight",
        diffuse=".32 .33 .36",
        ambient=".36 .36 .4",
        specular=".18 .18 .2",
    )
    ET.SubElement(
        world,
        "light",
        type="spot",
        pos="-3 -3 7.6",
        dir="2.0 3.0 -6.5",
        cutoff="54",
        exponent="5",
        attenuation="1 0 0",
        diffuse=".80 .73 .63",
        specular=".47 .45 .39",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        type="directional",
        pos="3 5 4",
        dir="-.35 -.52 -.7",
        diffuse=".28 .39 .5",
        specular=".62 .78 .86",
        castshadow="false",
    )

    def material(name, colors, **attrs):
        return ET.SubElement(assets, "material", name=name, rgba=colors + " 1", **attrs)

    for name, color in [("silver", ".64 .71 .77 1"), ("black", ".055 .08 .115 1")]:
        assets.find(f"material[@name='{name}']").attrib.update(
            rgba=color, specular=".61", shininess=".53"
        )
    # Keep the black rigid hands visible against the wall during the release.
    light = form in ("overhead", *MULTI_FINGER)
    material("wall", ".20 .297 .41" if light else ".052 .094 .147", specular=".08")
    material("rib", ".215 .32 .44" if light else ".06 .106 .16", specular=".18")
    material("pad", ".235 .348 .462" if light else ".07 .16 .22", specular=".12")
    material("dark", ".09 .135 .174")
    material("steel", ".24 .27 .32", specular=".7")
    material("stripe", ".79 .76 .60", specular=".08")
    material("edge", ".9 .94 .98")
    material("led", ".06 .38 .51", emission=".58")
    material("orange", ".98 .20 .025", emission=".24", specular=".26")
    ET.SubElement(
        assets,
        "texture",
        name="oak",
        type="2d",
        builtin="flat",
        width="1024",
        height="1024",
    )
    ET.SubElement(
        assets,
        "texture",
        name="seams",
        type="cube",
        builtin="flat",
        width="384",
        height="384",
    )
    material(
        "wood",
        ".59 .52 .44",
        texture="oak",
        texuniform="true",
        texrepeat=".16 .16",
        reflectance=".11",
        specular=".21",
        shininess=".16",
    )
    material(
        "lane",
        ".117 .26 .34",
        texture="oak",
        texuniform="true",
        texrepeat=".16 .16",
        specular=".32",
        shininess=".20",
    )
    material("leather", "1 1 1", texture="seams", specular=".21", shininess=".18")
    g = world.find(".//geom[@name='ball']")
    del g.attrib["rgba"]
    g.set("material", "leather")
    _court(world)
    textures = [("seams", _leather), ("oak", _parquet)]
    if broadcast:
        _lighting(root, world, assets)
        _panels(world, assets, material)
        textures.append(("panel", _wordmark))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for name, maker in textures:
        i = m.texture(name).id
        x = m.tex_adr[i]
        w, h = m.tex_width[i], m.tex_height[i]
        data = maker(int(w))
        m.tex_data[x : x + w * h * 3] = data.ravel()
    return m


def _lighting(root, world, assets):
    """A warm wooden floor with a cooler light separating the hands from the wall."""

    def color(name, rgb, **options):
        assets.find(f"material[@name='{name}']").attrib.update(
            rgba=f"{rgb} 1", **options
        )

    color("wall", ".065 .098 .156", specular=".03")
    color("pad", ".086 .135 .187")
    color("rib", ".11 .17 .23")
    color("wood", ".793 .641 .484", reflectance=".12", specular=".31", shininess=".28")
    color("lane", ".044 .205 .252", specular=".43", shininess=".25")
    color("led", ".055 .553 .56", emission=".7")
    color("stripe", ".96 .887 .714", emission=".12")
    color("black", ".075 .108 .137")
    color("silver", ".63 .684 .728", specular=".67")
    color("orange", ".95 .16 .028")
    color("leather", "1 .95 .93")
    root.find("visual/map").attrib.update(fogstart="1.24", fogend="3.12")
    root.find("visual/headlight").attrib.update(
        diffuse=".29 .32 .35", ambient=".34 .34 .37"
    )
    for x, y in ((-0.55, -0.65), (-0.55, 1.85), (-4.2, 1.4)):
        ET.SubElement(
            world,
            "light",
            type="spot",
            pos=f"{x} {y} 6.1",
            dir=".05 -.1 -1",
            cutoff="31",
            exponent="13",
            attenuation="1 0 0",
            diffuse=".169 .135 .122",
            specular=".14 .154 .19",
            castshadow="false",
        )
    ET.SubElement(
        world,
        "light",
        type="directional",
        pos="3 1 2",
        dir="-1 -0.6 -.32",
        diffuse=".137 .183 .268",
        specular=".58 .81 .98",
        castshadow="false",
    )


def _panels(world, assets, material):
    """Add non-colliding rails to the four walls of the rendering model."""
    material("rail", ".023 .052 .086", specular=".07")
    material("gold", ".981 .523 .176", emission=".45")
    material("trim", ".099 .156 .207", specular=".04")
    material("white", ".64 .84 .86", emission=".86")
    ET.SubElement(
        assets,
        "texture",
        name="panel",
        type="2d",
        builtin="flat",
        width="1024",
        height="128",
    )
    material(
        "wordmark",
        "1 1 1",
        texture="panel",
        emission=".45",
        specular="0",
        texrepeat="1 1",
    )
    for s in (-1, 1):
        _rail(world, s, end=False)
        _rail(world, s, end=True)


def _rail(world, sign, *, end):
    def bar(mat, x, z, width, height, inset=0.0, depth=0.013):
        xy = (-2.25 + (11.73 - inset) * sign, x) if end else (x, (9.04 - inset) * sign)
        axes = f"0 {-sign} 0" if end else f"{sign} 0 0"
        _shape(
            world,
            "box",
            mat,
            pos=_values([*xy, z]),
            size=_values([width, height, depth]),
            xyaxes=axes + " 0 0 1",
        )

    center, width = (0, 9.05) if end else (-2.25, 11.75)
    bar("rail", center, 0.72, width, 0.707)
    for z in (0.09, 1.37):
        bar("led", center, z, width, 0.0115, 0.018)
    bar("trim", center, 1.98, width, 0.064, 0.027)
    for j in range(-2, 3):
        x = center + (3.56 if end else 4.54) * j
        if j % 2 == 0:
            bar("wordmark", x, 0.814, 1.725, 0.216, 0.02, 0.002)
        else:
            for n in range(6):
                bar(
                    "led" if n == 1 else "trim",
                    x + 0.265 * (n - 2.5),
                    0.814,
                    0.075,
                    0.061,
                    0.021,
                )
        if not end:
            bar("trim", x + 2.255, 0.86, 0.009, 0.277, 0.02)
    for z in (2.9, 3.62, 4.34, 5.06, 5.78, 6.5, 7.22):
        bar("rail", center, z, width, 0.274, 0.02)
        bar("trim", center, z - 0.276, width, 0.044, 0.028)
    for j in range(-3, 4):
        for z in (4.0, 6.87):
            bar(
                "white",
                center + j * width * 0.28,
                z,
                0.68 if z > 6 else 0.42,
                0.014,
                0.044,
            )
    bar("gold", center, 2.54, width, 0.01, 0.028)


def _wordmark(width):
    from PIL import Image, ImageDraw

    from .fonts import _font

    image = Image.new("RGB", (width, width // 8), (6, 17, 27))
    draw = ImageDraw.Draw(image)
    for n, color in enumerate(((254, 155, 68), (79, 216, 196), (231, 248, 252))):
        x = 41 + n * 23
        draw.polygon([(x, 90), (x + 17, 90), (x + 41, 36), (x + 24, 36)], fill=color)
    draw.text(
        (170, 64),
        "EmbodiedForge",
        font=_font(70, "bold"),
        fill=(213, 235, 247),
        anchor="lm",
    )
    draw.line((750, 28, 750, 100), fill=(45, 95, 105), width=3)
    draw.text((866, 64), "G1", font=_font(77, "bold"), fill=(80, 218, 198), anchor="mm")
    return np.asarray(image)


def _parquet(w):
    rng = np.random.default_rng(112)
    y, x = np.mgrid[:w, :w]
    grain = rng.normal(0, 1.0, (w, w)).astype("f")
    shades = rng.normal(0.84, 0.045, (64, 8)).astype("f")
    off = (x + (y // 16 % 3) * 43) % w
    a = shades[y // 16, off // 128]
    a += (
        grain * 0.014
        + np.sin(2.3 * y + np.sin(0.025 * x) + 0.12 * np.sin(0.15 * x)) * 0.020
    )
    a[(y % 16 == 0) | (off % 128 == 0)] -= 0.055
    return np.clip(a[:, :, None] * [255, 235, 213], 0, 255).astype("uint8")


def _leather(w):
    """Cubemap of a pebbled ball with channels continuous across all six faces."""
    v, u = np.mgrid[:w, :w].astype("f") * (2 / w) + (1 / w - 1)
    o = np.ones_like(v)
    length = np.sqrt(1 + v * v + u * u)
    rng = np.random.default_rng(225)
    data = []
    for i, j, k in (
        (o, -v, -u),
        (-o, -v, u),
        (u, o, v),
        (u, -o, -v),
        (u, -v, o),
        (-u, -v, -o),
    ):
        x = i / length
        y = j / length
        z = k / length
        gap = np.minimum(np.minimum(abs(x), abs(z)), abs(abs(y) - 0.46 - 0.31 * x * x))
        shade = np.clip((gap - 0.021) / 0.013, 0, 1)
        grain = rng.normal(1, 0.055, (w, w))
        data.append(
            np.clip(
                (shade[:, :, None] * [216.0, 52.0, 5.0] + [25, 15, 11])
                * grain[:, :, None],
                0,
                255,
            ).astype("uint8")
        )
    return np.stack(data)
