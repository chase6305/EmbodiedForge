"""Measure how individual G1 fingertips actually support a basketball.

Resolve the signed vertical force from both the normal and the two tangential
axes of each contact. Validate against the full court force, ball motion and
original friction and normal impulses. Restrict this audit to the standard
zero-delay court, where all hand loads come from the ten distal pads.
"""

import argparse
from pathlib import Path

import audit_g1_fine_detach as detach
import audit_g1_fine_distance as survey
import numpy as np
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import RISE, THRESHOLD_N
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

COLUMNS = ("normal_z_n", "friction_z_n", "friction_n", "speed_m_s")
DT = survey.CLOCK_MS / 1000
EPS = survey.arena.court.EPS_N


def resolve(contact, force, velocity, ball_second, mu):
    """Orient both vectors on the ball, regardless of contact order."""
    if (
        contact.dim != 3
        or not np.isfinite(mu)
        or mu <= 0
        or any(v != mu for v in contact.friction[:2])
    ):
        raise ValueError("Expected two isotropic sliding friction constraints")
    axes = contact.frame.reshape(3, 3)
    sign = 1.0 if ball_second else -1.0
    normal = sign * force[0] * axes[0]
    shear = sign * (force[1:3] @ axes[1:])
    slip = sign * (velocity @ axes[1:])
    return normal, shear, slip


def measure(actor, trial, poses, hand, i):
    mu = trial["friction"]
    data = np.zeros((len(poses), 2, 5, len(COLUMNS)))
    total = np.zeros((len(poses), 2, 3))
    motion = np.zeros((len(poses), 2, 3))

    def collect(t, key, c, force, velocity, ball_second):
        side, digit = key
        normal, shear, slip = resolve(c, force, velocity, ball_second, mu)
        total[t, side] += normal + shear
        if side == SIDES.index("right") and digit < 2 and force[0] > EPS:
            motion[t, digit] = slip
        data[t, side, digit] = (
            normal[2],
            shear[2],
            np.linalg.norm(shear),
            np.linalg.norm(slip),
        )

    trace = detach.replay(actor, trial, poses, on_tip=collect)
    np.testing.assert_array_equal(
        trace["normal_n"], hand["distal"][i][..., survey.INDEX]
    )
    np.testing.assert_allclose(total, hand["force"][i, :, :2], atol=1e-10, rtol=0)
    np.testing.assert_allclose(motion, hand["tangent"][i], atol=1e-12, rtol=0)
    return data


def validate(data, hand, mu):
    load = hand["distal"][..., survey.INDEX]
    if (
        not np.isfinite(load).all()
        or (load < 0).any()
        or data.shape != (*load.shape, len(COLUMNS))
        or not np.isfinite(data).all()
        or not np.isfinite(mu)
        or mu <= 0
    ):
        raise ValueError("Invalid shear samples or friction")
    normal, friction, shear, speed = np.moveaxis(data, -1, 0)
    if (
        (shear < 0).any()
        or (speed < 0).any()
        or (np.abs(normal) > load + 1e-10).any()
        or (np.abs(friction) > shear + 1e-10).any()
        or (shear > mu * load + 1e-9).any()
    ):
        raise ValueError("Inconsistent force or friction cone")
    np.testing.assert_allclose(load.sum(-1), hand["hands"], atol=1e-10, rtol=0)
    vertical = (normal + friction).sum(axis=-1)
    np.testing.assert_allclose(vertical, hand["force"][:, :, :2, 2], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        vertical.sum(-1), hand["inferred"][:, :, 2], atol=1e-9, rtol=0
    )
    active = load > EPS
    right = SIDES.index("right")
    np.testing.assert_allclose(
        np.where(active[:, :, right, :2], speed[:, :, right, :2], 0.0),
        np.linalg.norm(hand["tangent"], axis=-1),
        atol=1e-12,
        rtol=0,
    )
    return np.divide(shear, mu * load, where=active, out=np.zeros_like(shear))


def summarize(data, hand, records, mu):
    ratio = validate(data, hand, mu)
    load = hand["distal"][..., survey.INDEX]
    loaded = load > THRESHOLD_N
    normal, friction, _, speed = np.moveaxis(data, -1, 0)
    impulse = data[..., :2].sum(axis=1) * DT
    rows = []
    for i, row in enumerate(records):
        shot = row["shot"]
        for j, side in enumerate(SIDES):
            expected = shot["momentum"]["to_release"][side]
            np.testing.assert_allclose(
                impulse[i, j].sum(0),
                [expected["normal_z_ns"], expected["friction_z_ns"]],
                atol=1e-10,
                rtol=0,
            )
        use = (i, slice(4 * RISE.start, 4 * CUP_END), SIDES.index("right"), slice(2))
        path = np.where(loaded[use], speed[use] * survey.CLOCK_MS, 0.0)
        edge = ratio[use] >= 0.99
        length = path.sum(0)
        np.testing.assert_allclose(
            length.max(), shot["slip"]["through_release_mm"], atol=1e-9, rtol=0
        )
        rows.append(
            dict(
                impulse_ns=impulse[i].tolist(),
                path_mm=length.tolist(),
                near_limit_mm=np.where(edge, path, 0.0).sum(0).tolist(),
                near_limit_ms=((edge & loaded[use]).sum(0) * survey.CLOCK_MS).tolist(),
                loaded_ms=(loaded[use].sum(0) * survey.CLOCK_MS).tolist(),
            )
        )
    return dict(
        loaded=int(loaded.sum()),
        near_limit=int((loaded & (ratio >= 0.99)).sum()),
        normal_z_ns=float(normal.sum() * DT),
        friction_z_ns=float(friction.sum() * DT),
        shots=rows,
    )


def report(folder, file, doc, hand, data):
    group = doc["records"]["q0_s4"]
    (mu,) = {row["trial"]["friction"] for row in group["shots"]}
    return dict(
        kind="g1-fingertip-shear",
        simulation_only=True,
        frozen=doc["frozen"],
        recording=file_sha256(folder / "run.json"),
        values=file_sha256(file),
        step_ms=survey.CLOCK_MS,
        delay_ticks=0,
        sides=list(SIDES),
        digits=list(survey.DIGITS),
        columns=list(COLUMNS),
        friction=mu,
        threshold_n=THRESHOLD_N,
        summary=summarize(data, hand, group["shots"], mu),
    )


def checked(folder, output):
    doc, hand = survey.inputs(folder)
    file = output / "shear.npz"
    with np.load(file, allow_pickle=False) as archive:
        values = archive["values"]
    metadata = report(folder, file, doc, hand, values)
    if metadata != survey.read(output / "run.json"):
        raise ValueError("Changed fingertip force replay")
    return values, hand["distal"][..., survey.INDEX], metadata


def run(model, folder, output):
    doc, hand = survey.inputs(folder)
    if doc["frozen"] != file_sha256(model / "frozen.json") or doc[
        "source"
    ] != bundle_identity(model / "deploy"):
        raise ValueError("Different replay model")
    actor = Deployment(model / "deploy")
    rows = doc["records"]["q0_s4"]["shots"]
    values = np.stack(
        [
            measure(actor, row["trial"], pose, hand, i)
            for i, (row, pose) in enumerate(zip(rows, hand["qpos"], strict=True))
        ]
    )
    output.mkdir(parents=True, exist_ok=False)
    file = output / "shear.npz"
    np.savez_compressed(file, values=values)
    metadata = report(folder, file, doc, hand, values)
    write_json(output / "run.json", metadata)
    return metadata["summary"]["loaded"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "folder", "output"):
        p.add_argument(key, type=Path)
    print(run(**vars(p.parse_args())))
