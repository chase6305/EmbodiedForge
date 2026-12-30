"""Optional MuJoCo net and ball-floor compliance for deployment tests.

The first 43 positions and 41 velocities always belong to the robot and
ball. The net has no sensors or actuators. It is integrated by the same
solver, in the same world, from reset. All parameters are simulation
choices, not measured properties of the court in the reference footage.
"""

import math
import xml.etree.ElementTree as ET
from fractions import Fraction

import mujoco as mj
import numpy as np

from . import COURTS

RIM_HEIGHT = 3.05
TUBE_RADIUS = 0.009
RIM_RADIUS = 0.225 + TUBE_RADIUS


def _values(items):
    return " ".join(str(value) for value in items)


NQ, NV = 43, 41
PINS = 12
CORD_RADIUS = 0.0032
NET_MASS = 0.125


def _pattern(*, tight):
    radii = np.array(
        [RIM_RADIUS, 0.207, 0.184, 0.161, 0.144, 0.133, 0.133]
        if tight
        else [RIM_RADIUS, 0.220, 0.206, 0.188, 0.171, 0.155, 0.140]
    )
    rows, cols = np.indices((len(radii), PINS))
    theta = (cols + (rows % 2) / 2) * (2 * np.pi / PINS)
    points = np.dstack(
        (
            radii[rows] * np.cos(theta),
            radii[rows] * np.sin(theta),
            RIM_HEIGHT - 0.008 - 0.071 * rows,
        )
    ).reshape(-1, 3)
    ids = rows * PINS + cols
    a = ids[:-1]
    b = a + PINS
    c = rows[1:] * PINS + (cols[:-1] + 2 * (rows[:-1] % 2) - 1) % PINS
    # Two circumferential cords keep the diamond weave open at rest.
    hems = ids[[3, 6]]
    edges = np.column_stack(
        (np.r_[a, a, hems].ravel(), np.r_[b, c, np.roll(hems, 1, axis=1)].ravel())
    )
    return points, edges


KNOTS, CORDS = _pattern(tight=False)
TIGHT_KNOTS, _ = _pattern(tight=True)
NET_DOF = KNOTS[PINS:].size


def rest_shape(court):
    if court in ("tight-net", "tight"):
        return TIGHT_KNOTS
    if court in ("net", "arena"):
        return KNOTS
    return None


def _cord_length(delta):
    # Released policies bind to the exact XML. Reproduce the original x,y,z
    # fused dot product with one binary64 rounding per term on every BLAS.
    squared = 0.0
    for value in delta:
        squared = float(Fraction(squared) + Fraction(float(value)) ** 2)
    return math.sqrt(squared)


def _attach_net(root, points):
    tight = points is TIGHT_KNOTS
    root.find("option").set("jacobian", "sparse")
    world = root.find("worldbody")
    bodies = ["world"] * PINS
    local = points.copy()
    local[PINS:] = 0
    mass = (0.165 if tight else NET_MASS) / (len(points) - PINS)
    for i, point in enumerate(points):
        body = world
        if i >= PINS:
            bodies.append(f"knot_{i}")
            body = ET.SubElement(world, "body", name=bodies[-1], pos=_values(point))
            # Translational particles only. Rotation is not a degree of freedom.
            ET.SubElement(
                body,
                "inertial",
                mass=str(mass),
                diaginertia="3e-8 3e-8 3e-8",
                pos="0 0 0",
            )
            for axis in ("1 0 0", "0 1 0", "0 0 1"):
                ET.SubElement(
                    body,
                    "joint",
                    type="slide",
                    axis=axis,
                    damping=str(mass * (9 if tight else 14)),
                )
        ET.SubElement(
            body,
            "site",
            name=f"loop_{i}",
            pos=_values(local[i]),
            size=".001",
            group="4",
        )

    flex = ET.SubElement(
        ET.SubElement(root, "deformable"),
        "flex",
        name="basket_net",
        dim="1",
        body=" ".join(bodies),
        radius=str(0.0026 if tight else CORD_RADIUS),
        vertex=_values(local.ravel()),
        element=_values(CORDS.ravel()),
    )
    # The flex supplies continuous surfaces along each strand. Only the ball
    # (bit 1) can touch them. No constraints or contacts connect to the robot.
    ET.SubElement(
        flex,
        "contact",
        contype="8",
        conaffinity="1",
        condim="3",
        selfcollide="none",
        internal="false",
        priority="1",
        friction=".15 .001 .0001" if tight else ".075 .001 .0001",
        solref=".004 1",
        solimp=".9 .98 .002" if tight else ".93 .991 .003",
    )
    ET.SubElement(flex, "edge", stiffness="25", damping=".105" if tight else ".095")
    # A weak shape spring in the weave plus unilateral length limits. An
    # equality on every edge can turn the net into a trampoline on entry.
    tendons = ET.SubElement(root, "tendon")
    for a, b in CORDS:
        length = _cord_length(points[a] - points[b])
        reinforced = a // PINS == b // PINS or (not tight and a < 2 * PINS)
        strand = ET.SubElement(
            tendons,
            "spatial",
            limited="true",
            range=f"0 {length}",
            solreflimit=".005 1" if tight else ".0045 1",
            solimplimit=".88 .96 .003",
            stiffness="42" if reinforced else "0",
            springlength=str(length),
            width=".001",
        )
        for i in (a, b):
            ET.SubElement(strand, "site", site=f"loop_{i}")


def configure(root, court):
    """Apply the selected ablation before compiling a fresh deployment model."""
    if court not in COURTS:
        raise ValueError(f"Unknown basketball court {court!r}")
    if court in ("bounce", "arena", "tight"):
        # Pair-specific compliance leaves soles, rim and hands untouched.
        ET.SubElement(
            ET.SubElement(root, "contact"),
            "pair",
            name="ball_parquet",
            geom1="ball",
            geom2="floor",
            condim="3",
            friction=".65 .65 .001 .0001 .0001",
            solref="-120000 -93",
            solimp=".08 .99 .03",
        )
    points = rest_shape(court)
    if points is not None:
        _attach_net(root, points)


def has_net(model):
    """Recognize only the supported append-only flex layout."""
    return (
        model.nq == NQ + NET_DOF
        and model.nv == NV + NET_DOF
        and model.nflex == 1
        and mj.mj_id2name(model, mj.mjtObj.mjOBJ_FLEX, 0) == "basket_net"
        and model.nflexvert == len(KNOTS)
        and model.nflexedge == len(CORDS)
        and model.joint("ball_free").qposadr[0] == 36
    )


def model_knots(model):
    """Read the fixed anchors and the neutral slide origins from the MJCF."""
    return np.vstack(
        (model.flex_vert[:PINS], model.body_pos[model.flex_vertbodyid[PINS:]])
    )


def knots(qpos, rest=KNOTS):
    """World positions at exactly the recorded qpos, including the final tick."""
    points = np.broadcast_to(rest, (*qpos.shape[:-1], *rest.shape)).copy()
    points[..., PINS:, :] += qpos[..., NQ:].reshape(*qpos.shape[:-1], -1, 3)
    return points


class NetTrace:
    """Measure solver contacts separately from rim, board and body contacts."""

    def __init__(self, model, horizon, record):
        # One trace entry is one native physics step, including in refined runs.
        self.dt = float(model.opt.timestep)
        self.ball_radius = float(model.geom("ball").size[0])
        self.lengths = model.flexedge_length0
        self.rest = model_knots(model)
        self.positions = (
            np.empty((horizon + 1, *KNOTS.shape), dtype=np.float32) if record else None
        )
        self.first = self.last = None
        self.impulse = self.overlap = self.stretch = 0.0

    def step(self, data, tick):
        # Euler step leaves force-evaluation positions at the beginning of
        # this interval, while qpos has already advanced to tick + 1.
        if self.positions is not None:
            self.positions[tick] = data.flexvert_xpos
        self.stretch = max(self.stretch, (data.flexedge_length / self.lengths).max())

    def touch(self, tick, normal, distance):
        if normal <= 1e-6:
            return
        if self.first is None:
            self.first = tick
        self.last = tick
        self.impulse += normal * self.dt
        self.overlap = max(self.overlap, -distance)

    def finish(self, data, states):
        if self.positions is not None:
            self.positions[-1] = knots(data.qpos, self.rest)
        after = None
        if self.last is not None:
            after = states[self.last + 1, NQ + 35 : NQ + 38]
        return {
            "first_contact_s": None if self.first is None else self.first * self.dt,
            "last_contact_s": None if self.last is None else self.last * self.dt,
            "normal_impulse_ns": float(self.impulse),
            "max_overlap_mm": float(1000 * self.overlap),
            "max_extension_ratio": float(self.stretch - 1),
            "outgoing_velocity_m_s": None if after is None else after.tolist(),
            "cleared_below_net": bool(
                self.last is not None
                and states[self.last + 1 :, 38].min() < KNOTS[-1, 2] - self.ball_radius
            ),
        }
