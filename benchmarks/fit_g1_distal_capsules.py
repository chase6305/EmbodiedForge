"""Rebuild the distal G1 contact shapes and transfer a policy for refitting.

Fit symmetric inscribed shapes to ball-centre directions on a previous
recording. The least-squares fit samples the centreline cheaply. Only a
separate adaptive distance bound and winding test can certify the entire
rounded shape. No forces or launches transfer to the new physics model.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from audit_g1_hands import Surface
from calibrate_g1_fingertips import bounds, winding
from scipy.optimize import minimize

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import (
    DISTAL_MM,
    INSCRIBED_MM,
    MIDDLE_END_MM,
    TIPS,
    HandFit,
    distal_shape,
    fitted_patches,
)
from embodiedforge.basketball.motion import contract, reference
from embodiedforge.basketball.policy import checkpoint, prefix, read_policy
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    DISTAL_CAPSULES_SHA256,
    MIDDLE_CAPSULE_SHA256,
    RUBBER_CAPSULES_SHA256,
    SIDES,
    build_scene,
    scene_xml,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

MM = 1000


def readings(path, tip):
    info = json.loads((path / "run.json").read_text())
    if (
        info["kind"] != "g1-distal-surfaces"
        or info["court_sha256"] != MIDDLE_CAPSULE_SHA256
        or info["hands"] != list(SIDES)
        or not info["middle_capsule"]
        or info["data_sha256"] != file_sha256(path / "distal.npz")
    ):
        raise ValueError(
            "Expected matching distal samples from the middle-capsule court"
        )
    with np.load(path / "distal.npz", allow_pickle=False) as arr:
        h = info["digits"].index(tip)
        sign = np.array([[1.0, -1.0, 1.0], [1, 1, 1]])
        centers = arr["ball_wrist_m"] * sign * MM
        fields = tuple(
            arr[k][..., h].ravel() for k in ("mesh_gap_mm", "force_n", "capsule_gap_mm")
        )
    if (
        not np.isfinite(centers).all()
        or any(not np.isfinite(x).all() for x in fields)
        or (fields[1] < 0).any()
        or not (fields[1] > 1e-6).any()
    ):
        raise ValueError("Missing or invalid fingertip poses")
    return centers.reshape(-1, 3), *fields


class Hand:
    """Use the two original meshes independently, reflecting the left wrist."""

    def __init__(self, m, s, *, precise=False):
        self.mesh = Surface(m, s, precise=precise)
        pos = m.geom_pos[self.mesh.geom]
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[self.mesh.geom])
        self.rot = rot.reshape(3, 3)
        self.pos = pos
        self.sign = np.array([1.0, (-1 if s == "left" else 1.0), 1.0])

    def to_mesh(self, pt):
        return (pt * 0.001 * self.sign - self.pos) @ self.rot

    def gap(self, pt):
        loc = self.to_mesh(pt)
        dist, y = self.mesh.distance(loc, return_closest=True)
        return dist * 1000, (loc - y) @ self.rot.T * self.sign / dist[:, None]

    def verify(self, ends):
        p = self.to_mesh(ends)
        lo, hi = bounds(self.mesh, p)
        if not all(abs(winding(self.mesh.triangles, pt) - 1) < 1e-5 for pt in p):
            raise ValueError("Fingertip centreline outside rubber hand")
        return lo * 1000


def endpoints(x):
    if len(x) == 4:
        return x[:3], x[:3]
    return x[:3], x[3:6]


def distance(x, ball):
    a, b = endpoints(x)
    axis = b - a
    alpha = np.clip((ball - a) @ axis / max(axis @ axis, 1e-16), 0, 1)[:, None]
    y = a + alpha * axis - ball
    norm = np.linalg.norm(y, axis=1)
    n = y / norm[:, None]
    jac = (
        np.c_[n, -np.ones(len(ball))]
        if len(x) == 4
        else np.c_[(1 - alpha) * n, alpha * n, -np.ones(len(ball))]
    )
    return norm - x[-1] - MM * BALL_RADIUS, jac


def estimate(hands, tip, training, cap, *, rubber_hand=False):
    center = np.array(TIPS[tip][:3])
    radius = INSCRIBED_MM[tip]
    ball, g, f, _ = training
    keep = (f > 1e-6) | (np.abs(g) < 0.35)
    ball = ball[keep]
    g = g[keep]
    f = f[keep]
    # Balance frequent poses of the cradle with the range of observed normals.
    n = (ball - center) / np.linalg.norm(ball - center, axis=1)[:, None]
    _, u, counts = np.unique(
        (n / 0.015).round(), axis=0, return_inverse=True, return_counts=True
    )
    w = (0.65 / counts[u.ravel()] + 0.35 * len(counts) / len(g)) * (
        1 + 0.25 * (f > 1e-6)
    )
    w = w / w.sum()
    if cap:
        x = np.r_[center, center, radius - 0.02]
        end = (
            np.array(MIDDLE_END_MM)
            if tip == "middle"
            else center + np.linalg.svd(n - n.mean(0), full_matrices=False)[2][0] * 0.16
        )
        x[3:6] = end
    else:
        x = np.r_[center, radius - 0.01]
    margin = 0.00215 if rubber_hand else 0.004
    t = (
        np.linspace(0, 1, 17 if rubber_hand else 9)[:, None]
        if cap
        else np.array([[0.0]])
    )

    @lru_cache(maxsize=2)
    def constrain(q):
        xx = np.asarray(q)
        a, b = endpoints(xx)
        pt = (1 - t) * a + t * b
        entries = []
        for hand in hands:
            dist, normal = hand.gap(pt)
            grad = (
                np.c_[normal * (1 - t), normal * t, -np.ones(len(t))]
                if cap
                else np.c_[normal, -1.0]
            )
            entries.append((dist - xx[-1] - margin, grad))
        return np.concatenate([z[0] for z in entries]), np.vstack(
            [z[1] for z in entries]
        )

    def objective(q):
        actual, jac = distance(q, ball)
        # RMS clearance mismatch and a weak prior for the original centre.
        loss = actual - g
        prior = q - x
        if rubber_hand:
            # Penalize large uncovered gaps and loss of shallow index
            # contact as the ball leaves the middle of the hand.
            reg, boost, frac = (
                (0.000022, 1.0, 1.0) if tip == "index" else (0.000024, 0.0, 0.5)
            )
            deficit = np.maximum(0.0, loss - 0.020)
            shallow = (g < -0.006) & (g > -0.10)
            spill = np.maximum(0.0, actual + 0.0015) * shallow
            w2 = boost / max(1, shallow.sum())
            return (
                np.dot(w, loss**2 + frac * deficit**2)
                + w2 * spill @ spill
                + reg * prior @ prior,
                2 * ((w * (loss + frac * deficit) + w2 * spill) @ jac + reg * prior),
            )
        reg = 0.0008
        return np.dot(w, loss**2) + reg * prior @ prior, 2 * (
            (w * loss) @ jac + reg * prior
        )

    move, inward, outward = (0.88, 0.82, 0.10) if rubber_hand else (0.58, 0.36, 0.08)
    bounds0 = [(p - move, p + move) for p in x[:-1]] + [
        (radius - inward, radius + outward)
    ]
    result = minimize(
        objective,
        np.array(DISTAL_MM[tip]) if rubber_hand else x,
        jac=True,
        constraints=[
            dict(
                type="ineq",
                fun=lambda a: constrain(tuple(a))[0],
                jac=lambda a: constrain(tuple(a))[1],
            )
        ],
        bounds=bounds0,
        method="SLSQP",
        options=dict(maxiter=340, ftol=5e-12 if rubber_hand else 2e-9),
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(f"Failed to fit {tip}: {result.message}")
    digits = 4 if rubber_hand else 3
    rounded = result.x.round(digits)
    ends = np.asarray(endpoints(rounded))[: 2 if cap else 1]
    lo = np.array([h.verify(ends) for h in hands])
    rounded[-1] = min(
        rounded[-1], np.floor((lo.min() - 0.002) * 10**digits) / 10**digits
    )
    if rounded[-1] <= 0:
        raise ValueError("No inscribed distal radius")
    return rounded, lo, result


def metrics(x, data):
    """Evaluate geometric error on the original poses, without assigning new forces."""
    ball, g, f, prior = data
    active = f > 1e-6
    if x is None:
        actual = prior
    else:
        actual = distance(x, ball)[0]
    unc = (actual > 0) & (g < -0.01)
    extra = (actual <= 0) & (f <= 1e-6)
    diff = actual[active] - g[active]
    return dict(
        count=active.sum().item(),
        min=diff.min(),
        mean=diff.mean(),
        p95=np.percentile(diff, 95),
        max=diff.max(),
        uncovered=unc.sum().item(),
        deepest=(-g[unc]).max(initial=0),
        would_be_nonpositive_on_idle=extra.sum().item(),
    )


def calibrate(samples, validation, g1=None, *, rubber_hand=False):
    profile = HandFit.RUBBER if rubber_hand else HandFit.TIPS
    model = visual_model(g1, 64, 64, form="adaptive", middle_capsule=True)
    hands = [Hand(model, s, precise=rubber_hand) for s in SIDES]
    result = {}
    for tip in DISTAL_MM:
        training = readings(samples, tip)
        x, lower, fit = estimate(
            hands, tip, training, tip != "little", rubber_hand=rubber_hand
        )
        if x.tolist() != list(fitted_patches(profile)[tip]):
            raise ValueError(
                f"{tip} did not reproduce the supported court, measured {x}"
            )
        for i, side in enumerate(SIDES):
            points, radius = distal_shape(side, tip, profile=profile)
            if 1000 * radius >= lower[i] or (points.shape[0] == 1) != (tip == "little"):
                raise ValueError("Invalid rounded distal shape")
        result[tip] = dict(
            shape_mm=x.tolist(),
            lower_bound_mm=lower.tolist(),
            iterations=int(fit.nit),
            training=dict(before=metrics(None, training), after=metrics(x, training)),
        )
    if rubber_hand:
        from fit_g1_rubber_hand import fit_support

        fit_support(hands)
    if validation:
        if validation.resolve() == samples.resolve():
            raise ValueError("Keep the comparison separate from the fit")
        for tip, r in result.items():
            test = readings(validation, tip)
            r["comparison"] = dict(
                before=metrics(None, test),
                after=metrics(np.asarray(r["shape_mm"]), test),
            )
    return result


def prepare(initial, samples, output, *, validation=None, g1=None, rubber_hand=False):
    torch.set_num_threads(1)
    parent = Deployment(initial / "deploy")
    if parent.manifest["court_sha256"] != MIDDLE_CAPSULE_SHA256:
        raise ValueError("Expected the original middle-capsule deployment")
    old = parent.model()
    actor = read_policy(old, initial / "train").eval()
    if actor.source_sha256 != parent.manifest["checkpoint_sha256"]:
        raise ValueError("Policy weights differ from the original deployment")
    fit = calibrate(samples, validation, g1, rubber_hand=rubber_hand)
    profile = HandFit.RUBBER if rubber_hand else HandFit.TIPS
    digest = RUBBER_CAPSULES_SHA256 if rubber_hand else DISTAL_CAPSULES_SHA256
    root = scene_xml(g1, form="adaptive", distal_capsules=profile)
    raw = ET.tostring(root, encoding="utf-8")
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected distal court")
    new = build_scene(g1, form="adaptive", distal_capsules=profile)
    if rubber_hand:
        from g1_rubber_geometry import certify

        geometry = certify(
            new, visual_model(g1, 64, 64, form="adaptive", distal_capsules=profile)
        )
    for a, b in zip(reference(old), reference(new), strict=True):
        np.testing.assert_array_equal(a, b)
    for key in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "jnt_range",
        "actuator_gainprm",
        "geom_solimp",
        "geom_solref",
        "geom_friction",
    ):
        np.testing.assert_array_equal(getattr(old, key), getattr(new, key))
    before, after = contract(old), contract(new)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    expected = {"middle_capsule_end_mm", "inscribed_radii_mm", "distal_tips_mm"}
    if rubber_hand:
        expected.add("rubber_patches_mm")
    if changed != expected:
        raise ValueError("Only the fitted hand geometry may differ")
    output.mkdir(parents=True, exist_ok=False)
    (output / "court.xml").write_bytes(raw)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, new))
    check = read_policy(new, path)
    # The zero-offset encoder trace is a model-derived buffer. Reproduce
    # it on the new contacts, while keeping every learned tensor unchanged.
    _, center = prefix(new, np.zeros((1, 3)))
    expected = dict(actor.state_dict(), center=center)
    torch.testing.assert_close(check.state_dict(), expected, atol=0, rtol=0)
    write_json(
        output / "run.json",
        dict(
            kind="g1-distal-capsule-transfer",
            initial_sha256=actor.source_sha256,
            max_center_change_rad=float((center - actor.center).abs().max()),
            policy_sha256=parent.manifest["policy_sha256"],
            court_sha256=digest,
            **(dict(geometry=geometry) if rubber_hand else {}),
            checkpoint_sha256=file_sha256(path),
            samples_sha256=file_sha256(samples / "run.json"),
            comparison_sha256=file_sha256(validation / "run.json")
            if validation
            else None,
            fits=fit,
        ),
    )
    print({k: round(v["training"]["after"]["mean"], 5) for k, v in fit.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "samples", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--rubber-hand", action="store_true")
    prepare(**vars(parser.parse_args()))
