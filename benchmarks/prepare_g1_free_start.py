"""Transfer a fitted G1 policy to a free ball and slightly separated hands.

The launch feedback is an affine function of centred encoder features.
Rebase both intercepts so a fixed joint history produces the same throw.
An independent evaluation then measures how the new physical lead-in
changes those histories before retraining.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.scene import (
    FREE_START_COURT_SHA256,
    build_scene,
    scene_xml,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def rebase(policy, model):
    """Preserve both projections under a change of encoder origin."""
    import torch

    from embodiedforge.basketball.policy import prefix

    with torch.no_grad():
        _, center = prefix(model, np.zeros((1, 3)))
        probes = torch.as_tensor(np.array(policy.probes(model)), dtype=center.dtype)
        before = policy(probes)
        shift = center - policy.center
        policy.origin.sub_(shift @ policy.projection)
        if policy.stance_sensor is not None:
            policy.stance_sensor[:1].add_(shift @ policy.stance_sensor[1:])
        policy.center.copy_(center)
        after = policy(probes)
        torch.testing.assert_close(before, after, rtol=0, atol=1e-11)
        return (before - after).abs().max().item()


def check_start(model, source=None):
    """Conservative per-hand bound over the entire placement box."""
    from audit_g1_hands import LoadedMesh

    from embodiedforge.basketball.scene import BALL_RADIUS, SIDES

    visual = LoadedMesh(source)
    v, d = visual.model, visual.data
    d.qpos[:] = reference(model)[0]
    mj.mj_fwdPosition(v, d)
    center = d.geom_xpos[visual.ball]
    # Distance to a closed triangle surface is 1-Lipschitz. Measuring only
    # corner poses would not exclude intermediate intersections.
    checks = {}
    for hand, mesh in zip(SIDES, visual.meshes, strict=True):
        pt = mesh.local(d, center)[None]
        gap = float((mesh.distance(pt)[0] - BALL_RADIUS) * 1000)
        checks[hand] = {
            "nominal_gap_mm": gap,
            "lower_bound_mm": gap - float(np.linalg.norm([3, 2, 2])),
            "wide_lower_bound_mm": gap - float(np.linalg.norm([6, 2, 2])),
        }
        if checks[hand]["wide_lower_bound_mm"] <= 0:
            raise ValueError(f"Insufficient clearance at the {hand} hand")
    return checks


def prepare(initial, output, g1=None, opening=None):
    from embodiedforge.basketball import pickup
    from embodiedforge.basketball.policy import checkpoint, read_policy

    held = build_scene(g1, form="adaptive", inscribed=True)
    policy = read_policy(held, initial)
    xml = ET.tostring(scene_xml(g1, form="adaptive", free_start=True), encoding="utf-8")
    digest = sha256(xml).hexdigest()
    if digest != FREE_START_COURT_SHA256:
        raise ValueError("Unexpected free-start court")
    model = mj.MjModel.from_xml_string(xml.decode())
    if opening is not None:
        report = json.loads(opening.read_bytes())
        if not (
            report.get("kind") == "g1-free-start-apg"
            and report.get("gradient", {}).get("passed")
            and report.get("matches_preset")
            and report.get("motion") == pickup.program(model)
        ):
            raise ValueError("Opening fit does not match the approved free-start court")
    difference = rebase(policy, model)
    checks = check_start(model, g1)
    data = checkpoint(policy, model)
    output.mkdir(parents=True, exist_ok=False)
    (output / "court.xml").write_bytes(xml)
    path = output / "checkpoint.json"
    write_json(path, data)
    info = {
        "kind": "g1-free-start",
        **({"opening_sha256": file_sha256(opening)} if opening is not None else {}),
        "court_sha256": digest,
        "initial_sha256": policy.source_sha256,
        "checkpoint_sha256": file_sha256(path),
        "fixed_encoder_max_delta_rad": difference,
        "clearance": checks,
        "motion": data["contract"]["free_start"],
    }
    write_json(output / "run.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--initial",
        required=True,
        type=Path,
        help="Adaptive checkpoint from the fitted court",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--g1", type=Path, help="Original G1 with visual assets")
    parser.add_argument(
        "--opening", type=Path, help="Check the APG fit against the approved trajectory"
    )
    print(prepare(**vars(parser.parse_args()))["clearance"])
