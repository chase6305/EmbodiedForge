"""Transfer a fixed-hand nominal shot to the inscribed middle fingertips.

The old two-decision aim is an initializer. No launches or encoder readings
cross courts. Remeasure the matched rollers with g1_ball_trials.py and the
original lift weights before refitting the pressure controller.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from calibrate_g1_fingertips import measure
from g1_ball_trials import transferred_lift

from embodiedforge.basketball.hand_geometry import (
    INSCRIBED_MM,
    MIDDLE_END_MM,
    middle_endpoints,
)
from embodiedforge.basketball.motion import contract, reference
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import (
    CRADLE_COURT_SHA256,
    MIDDLE_CAPSULE_SHA256,
    build_scene,
    scene_xml,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def prepare(source, initial, lift, output, g1=None):
    torch.set_num_threads(1)
    info = json.loads((initial / "run.json").read_bytes())
    old = build_scene(source, form="adaptive")
    actor = read_policy(old, initial).eval().requires_grad_(False)
    if (
        file_sha256(source) != CRADLE_COURT_SHA256
        or info["kind"] != "g1-nominal-inverse"
        or info["court_sha256"] != CRADLE_COURT_SHA256
        or info["checkpoint_sha256"] != actor.source_sha256
        or info.get("lift_sha256") != file_sha256(lift / "lift.npz")
        or not actor.calibrated_rubber
        or actor.ball_response is not None
    ):
        raise ValueError("Expected a nominal inverse fitted on the same cradle pickup")
    raw = ET.tostring(scene_xml(source, form="adaptive", middle_capsule=True))
    if sha256(raw).hexdigest() != MIDDLE_CAPSULE_SHA256:
        raise ValueError("Unexpected middle capsule court")
    new = build_scene(source, form="adaptive", middle_capsule=True)
    desc = contract(new)
    if desc.pop("middle_capsule_end_mm") != list(MIDDLE_END_MM) or desc != contract(
        old
    ):
        raise ValueError("Only the middle fingertip geometry may differ")
    for a, b in zip(reference(old), reference(new), strict=True):
        np.testing.assert_array_equal(a, b)
    for key in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        np.testing.assert_array_equal(getattr(old, key), getattr(new, key))
    fit = measure(g1, middle_capsule=True)
    if {k: v["radius_mm"] for k, v in fit.items()} != INSCRIBED_MM:
        raise ValueError("The new pad does not fit both original meshes")
    output.mkdir(parents=True, exist_ok=False)
    xml = output / "court.xml"
    xml.write_bytes(raw)
    _, lineage = transferred_lift(xml, lift)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, new))
    check = read_policy(new, path)
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(check.state_dict()[name], value, atol=0, rtol=0)
    calibration = dict(
        kind="g1-middle-capsule",
        court_sha256=file_sha256(xml),
        checkpoint_sha256=file_sha256(path),
        initial_sha256=actor.source_sha256,
        initial_run_sha256=file_sha256(initial / "run.json"),
        endpoints_mm=(1000 * middle_endpoints("right")).tolist(),
        inscribed=fit,
        **lineage,
    )
    write_json(output / "run.json", calibration)
    print("Middle finger", fit["middle"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "initial", "lift", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    prepare(**vars(parser.parse_args()))
