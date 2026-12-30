"""Replay actual G1 inverse checkpoints on a shared set of perturbed courts.

Every epoch sees identical initial states, motor queues and encoder noise.
The recorded case is chosen by the largest unobstructed error at epoch one.
The aggregate and landing scatter always include every trial.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
from evaluate_g1_drive_transfer import cases
from fit_g1_ball_inverse import restore_inverse

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import Spot, rotation
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import RIM_HEIGHT, ArmDynamics
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SEED = 855723014
EPOCHS = (1, 4, 10, 20, 40, 80, 160, 240)


def inverse_policy(model, trained, final, data):
    """Recover the original stance at inverse fitting time, including the last epoch."""
    if "foot_load" not in data:
        return final

    import torch
    from g1_foot_load import FIELDS, START
    from g1_foot_load import summarize as foot_summary
    from g1_foot_loss import apply

    info = data["foot_load"]
    path = trained / "foot-load.npz"
    base = (
        read_policy(model, trained / "before-stance.json").eval().requires_grad_(False)
    )
    if (
        info["initial_sha256"] != base.source_sha256
        or info["measurements_sha256"] != file_sha256(path)
        or info["start_tick"] != START
        or info["fields"] != list(FIELDS)
    ):
        raise ValueError("Mismatched recovery inputs")
    with np.load(path, allow_pickle=False) as archive:
        weights = archive["weights"]
        if (
            len(weights) != len(info["history"])
            or weights[0].any()
            or not np.isfinite(weights).all()
            or any(info[k] != foot_summary(archive[k]) for k in ("before", "after"))
        ):
            raise ValueError("Invalid recovery history")
    deployed = deepcopy(base)
    apply(deployed, weights[-1])
    for name, value in final.state_dict().items():
        if not torch.equal(value, deployed.state_dict()[name]):
            raise ValueError("Changed policy outside the recorded pitch correction")
    return base


def policies(root):
    import torch

    trained = root / "train"
    data = json.loads((trained / "run.json").read_bytes())
    deploy = Deployment(root / "deploy")
    if (
        data.get("kind") != "g1-ball-response-inverse"
        or deploy.form != "adaptive"
        or deploy.manifest["checkpoint_sha256"] != data["checkpoint_sha256"]
        or deploy.manifest["court_sha256"] != data["court_sha256"]
        or file_sha256(trained / "checkpoint.json") != data["checkpoint_sha256"]
    ):
        raise ValueError("Expected matching calibrated ONNX and inverse checkpoints")
    final = read_policy(deploy.model(), trained).eval().requires_grad_(False)
    if final.ball_response is None or bool(final.lift_feedback is not None) != bool(
        data.get("lift_sha256")
    ):
        raise ValueError("Missing calibrated encoder policy")
    final = inverse_policy(deploy.model(), trained, final, data)
    if "drive_reserve" in data:
        from fit_g1_drive_reserve import verify_reserve

        final = verify_reserve(deploy.model(), trained, final, data["drive_reserve"])
    trim = data.get("encoder_trim")
    if bool(trim) != (final.ball_response.trim is not None) or (
        trim and trim["first_stage_epochs"] + trim["epochs"] != data["epochs"]
    ):
        raise ValueError("Missing or inconsistent encoder trim history")
    models = {}
    for record in data["history"]:
        epoch = record["epoch"]
        if trim:
            local = epoch - trim["first_stage_epochs"]
            if record.get("trim_epoch") != (local if local > 0 else None):
                raise ValueError("Mismatched encoder trim epoch")
        if (
            epoch in EPOCHS
            or epoch == data["epochs"]
            or (trim and epoch == trim["first_stage_epochs"])
        ):
            actor = deepcopy(final)
            restore_inverse(actor, trained, record)
            models[epoch] = actor
    if (
        not models
        or list(models) != sorted(models)
        or list(models)[0] != 1
        or max(models) != data["epochs"]
    ):
        raise ValueError("Invalid inverse snapshot order")
    for name, value in final.state_dict().items():
        if not torch.equal(value, models[data["epochs"]].state_dict()[name]):
            raise ValueError("Final training snapshot differs from its checkpoint")
    return deploy, models


def launch(deployed, actor, trial, *, net=False):
    args = dict(trial)
    spot = Spot(**args.pop("spot"))
    model = deployed.model(
        court="arena", **{k: args.pop(k) for k in ("mass", "friction", "radius")}
    )
    RubberDynamics(**args.pop("rubber")).apply(model)
    ArmDynamics(**args.pop("dynamics")).apply(model)
    return replay(model, spot, actor, record_net=net, **args)


def landing(path, radial_cm, spot):
    """Use the same measured descending crossing as native shot scoring."""
    if radial_cm is None:
        return None
    height = path[:, 2] - RIM_HEIGHT
    down = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0))
    for i in down:
        t = height[i] / (height[i] - height[i + 1])
        point = path[i, :2] + t * (path[i + 1, :2] - path[i, :2])
        if abs(100 * np.linalg.norm(point) - radial_cm) < 1e-8:
            return (1000 * point @ rotation(np.deg2rad(spot.angle))).tolist()
    raise ArithmeticError("Scored centre does not match the recorded trajectory")


def metrics(shot, trial):
    d = shot.metrics
    return dict(
        made=d["made"],
        swish=d["swish"],
        valid=d["motion_valid"],
        radial_cm=d["radial_cm"],
        free_radial_cm=d["free_radial_cm"],
        release_s=d["release_s"],
        rim_contact=d["rim_contact"],
        landing_mm=landing(
            shot.states[:, 36:39], d["radial_cm"], Spot(**trial["spot"])
        ),
        peak_digit_n=float(shot.hand_region_loads_n[:, 1, :-1].max()),
        contact_breaks=sum(
            x["contact_breaks"]
            for x in d["hands"].values()
            if isinstance(x, dict) and "contact_breaks" in x
        ),
    )


def summarize(results):
    distances = [10 * r["radial_cm"] for r in results if r["radial_cm"] is not None]
    return dict(
        valid_swishes=sum(r["valid"] and r["swish"] for r in results),
        made=sum(r["made"] for r in results),
        crossings=len(distances),
        mean_mm=float(np.mean(distances)) if distances else None,
        p95_mm=float(np.percentile(distances, 95)) if distances else None,
        max_mm=max(distances, default=None),
        peak_digit_n=max(x["peak_digit_n"] for x in results),
        breaks=sum(x["contact_breaks"] for x in results),
    )


def record(root, output, workers=1, count=96, seed=SEED):
    import torch

    if workers < 1 or count < 1:
        raise ValueError("Expected a positive number of workers and trials")
    torch.set_num_threads(1)
    deployed, actors = policies(root)
    schedule = list(
        cases(
            seed, count, response="boundary", radius_jitter_mm=1.5, rubber_jitter=0.04
        )
    )
    output.mkdir(parents=True, exist_ok=False)

    def sequence(trial):
        result = []
        prefix = None
        for actor in actors.values():
            shot = launch(deployed, actor.act, trial)
            through = grip_history.START + trial["delay"]
            if prefix is None:
                prefix = shot.states[: through + 1].copy()
            # All inverse epochs use their original stance. The ONNX shot
            # may include a separate correction after release.
            np.testing.assert_array_equal(prefix, shot.states[: through + 1])
            result.append(metrics(shot, trial))
        result.append(metrics(launch(deployed, deployed, trial), trial))
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        shots = []
        for data in pool.map(sequence, schedule):
            shots.append(data)
            if len(shots) % 16 == 0:
                print(f"recorded {len(shots)}/{count}", flush=True)
    chosen = max(range(count), key=lambda i: shots[i][0]["free_radial_cm"] or 0.0)
    history = []
    for epoch, rows in zip([*actors, None], zip(*shots, strict=True), strict=True):
        summary = summarize(rows)
        print(epoch, summary, flush=True)
        history.append(dict(epoch=epoch, summary=summary, shots=rows))
    write_json(
        output / "run.json",
        dict(
            kind="g1-encoder-snapshots",
            seed=seed,
            trials=schedule,
            history=history,
            selected=chosen,
            selection="largest free-flight offset at epoch one",
            training_sha256=file_sha256(root / "train/run.json"),
            policy_sha256=deployed.manifest["policy_sha256"],
            court_sha256=deployed.manifest["court_sha256"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--seed", type=int, default=SEED)
    record(**vars(parser.parse_args()))
