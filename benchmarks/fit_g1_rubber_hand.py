"""Fit the supporting phalanges and palm in the shared wrist frame (mm).

Called by fit_g1_distal_capsules with --rubber-hand. The initial fit
keeps the pad near its nominal centreline and favours coverage towards
the ball. A joint solve then connects the palm across the internal holes
in the two OEM meshes. Neither step can change the wrist guard or inertia.
"""

from functools import lru_cache

import numpy as np
from calibrate_g1_fingertips import winding
from g1_rubber_geometry import axis_clearance, closest
from scipy.optimize import minimize

from embodiedforge.basketball.hand_geometry import (
    GEOMETRY,
    INSCRIBED_MM,
    PALM,
    PHALANGES,
    RUBBER_MM,
)

# The thumb and the four distal shafts retain their nominal axes.
# The thin bridge between the palm and thumb needs a different initial
# location from the thicker palm muscles due to the internal channels.
SEEDS = {
    "base": ([6.2, 5.4], [-9.0, 9.0]),
    "palm": ([2.8, 2.4], [0.0, 0.0]),
    "thenar": ([-1.7, -1.2], [18.0, 19.0]),
    "hypothenar": ([-2.0, -1.8], [-19.0, -18.5]),
}
JOINT = (
    "palm",
    "base",
    "middle_base",
    "thumb_base",
    "thenar",
    "hypothenar",
    "ring_base",
)
LINKS = (
    ("palm", "base"),
    ("thumb_base", "thenar"),
    ("palm", "middle_base"),
    ("middle_base", "thenar"),
    ("hypothenar", "ring_base"),
    ("hypothenar", "little_base"),
    ("index_base", "thenar"),
    ("base", "hypothenar"),
)


def radius_limit(hands, shape, reserve):
    """Round down the smallest full-mesh clearance of either hand."""
    ends = shape[:-1].reshape(-1, 3)
    limits = []
    for hand in hands:
        triangles = (hand.mesh.triangles @ hand.rot.T + hand.pos) * hand.sign * 1000
        turns = winding(hand.mesh.triangles, hand.to_mesh(ends)[0])
        if not abs(turns - 1) < 1e-5:
            raise ValueError("Support axis is outside the rubber")
        limits.append(axis_clearance(triangles, ends).min())
    return np.floor((min(limits) - reserve) * 1000) / 1000


def solve(cost, constraints, start, bounds, tolerance, iterations):
    fit = minimize(
        cost,
        start,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=dict(
            type="ineq",
            fun=lambda z: constraints(tuple(z))[0],
            jac=lambda z: constraints(tuple(z))[1],
        ),
        options=dict(ftol=tolerance, maxiter=iterations),
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ArithmeticError(f"Rubber support fit failed: {fit.message}")
    return fit.x


def local_pad(hands, name):
    prior = np.array(GEOMETRY[name], dtype=float)
    rate, tilt = 6.0, 0.55
    window = np.array([4.75 if name.endswith("_base") else 2.4, 2.8, 2.2])
    if name in PALM:
        center = prior[:6].reshape(2, 3)
        center[:, 1], center[:, 2] = SEEDS[name]
        bridge = name in ("base", "palm")
        rate = 5.1 if bridge else 9.6
        window = np.array([4.6, 2.6 if bridge else 4.75, 3.2])
    t = np.linspace(0, 1, 21)[:, None]
    guide = np.array([0, 0.5, 0, 0, 0.5, 0])

    def cost(z):
        error = z[:-1] - prior[:-1]
        return (
            0.5 * error @ error - rate * (z[-1] + tilt * guide @ error),
            np.r_[error - tilt * rate * guide, -rate],
        )

    @lru_cache(maxsize=3)
    def constraints(q):
        z = np.asarray(q)
        pt = (1 - t) * z[:3] + t * z[3:6]
        entries = []
        for h in hands:
            v, der = h.gap(pt)
            entries.append(
                (v - z[-1] - 0.02, np.c_[(1 - t) * der, t * der, -np.ones(len(t))])
            )
        return tuple(np.concatenate(cols) for cols in zip(*entries, strict=True))

    x = prior.copy()
    bounds = [
        (p - w, p + w) for p, w in zip(x[:6], np.tile(window, 2), strict=True)
    ] + [(1.2, prior[-1] + 0.1)]
    x[-1] = max(1.3, x[-1] + constraints(tuple(x))[0].min() - 0.01)
    shape = solve(cost, constraints, x, bounds, 5e-10, 160).round(3)
    shape[-1] = radius_limit(hands, shape, 0.015)
    if shape[-1] < 1.2:
        raise ValueError(f"Too little room for {name}")
    return shape


def link_palm(hands, data):
    """Constrain the seven coupled pads using centreline separation."""
    ref = np.vstack([data[k] for k in JOINT])
    locations = {k: slice(7 * i, 7 * i + 7) for i, k in enumerate(JOINT)}
    start = ref.copy()
    delta = np.tile([3, 3, 3, 3, 3, 3, 1.6], (len(JOINT), 1))
    # Swing the short transverse bridge around the central cavity.
    start[1] = [54.0, 5.0, -17.0, 54.0, 6.0, 8.0, 2.1]
    delta[1] = [9.0, 4.0, 16.0, 8.0, 4.0, 5.0, 2.1]
    weights = np.tile([1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 9.0], (len(JOINT), 1))
    weights[1, :6] = 0.25
    weights[0, 1::3] = 3.5

    def cost(q):
        v = q - ref.ravel()
        return (
            float(0.5 * v @ (v * weights.ravel()) - 2.4 * v[6::7].sum()),
            v * weights.ravel() - np.tile([0.0] * 6 + [2.4], len(JOINT)),
        )

    ticks = np.linspace(0.0, 1.0, 25)
    grid = np.tile(ticks, len(JOINT))

    @lru_cache(maxsize=1)
    def constraints(q0):
        q = np.array(q0)
        blocks = []
        slope = []
        xx = q.reshape(-1, 7)
        centers = (
            xx[:, None, :3] * (1 - ticks[:, None]) + xx[:, None, 3:6] * ticks[:, None]
        ).reshape(-1, 3)
        for h in hands:
            d, grad = h.gap(centers)
            jac = np.zeros((len(d), len(q)))
            dv = np.c_[
                grad * (1 - grid[:, None]), grad * grid[:, None], -np.ones(len(d))
            ]
            for i, key in enumerate(JOINT):
                loc = slice(i * len(ticks), (i + 1) * len(ticks))
                jac[loc, locations[key]] = dv[loc]
            blocks.append(d - np.repeat(xx[:, 6], len(ticks)) - 0.016)
            slope.append(jac)
        for x, y in LINKS:
            a, b = (q[locations[k]] if k in locations else data[k] for k in (x, y))
            g, u, v, d = closest(a, b)
            r = d / max(np.linalg.norm(d), 1e-12)
            jac = np.zeros(len(q))
            if x in locations:
                jac[locations[x]] = np.r_[-r * (1 - u), -r * u, 1]
            if y in locations:
                jac[locations[y]] = np.r_[r * (1 - v), r * v, 1]
            blocks.append(np.array([-0.36 - g]))
            slope.append(jac[None])
        return np.concatenate(blocks), np.vstack(slope)

    bounds = list(zip((ref - delta).ravel(), (ref + delta).ravel(), strict=True))
    fit = solve(cost, constraints, start.ravel(), bounds, 1e-8, 188)
    result = data.copy()
    for k, values in zip(JOINT, fit.reshape(-1, 7), strict=True):
        rounded = values.round(3)
        rounded[-1] = min(rounded[-1], radius_limit(hands, rounded, 0.01))
        result[k] = rounded
    return result


def fit_support(hands):
    """Reproduce all pads outside the four separately trained fingertips."""
    data = {}
    for name in (*PALM, *PHALANGES, "thumb"):
        if name in INSCRIBED_MM:
            shape = np.array(GEOMETRY[name], dtype=float)
            shape[-1] = min(INSCRIBED_MM[name], radius_limit(hands, shape, 0.003))
            data[name] = shape
        else:
            data[name] = local_pad(hands, name)
    result = link_palm(hands, data)
    for name, shape in result.items():
        if tuple(shape) != RUBBER_MM[name]:
            raise ValueError(f"Cannot reproduce {name} support, estimated {shape}")
    return result
