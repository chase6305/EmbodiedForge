"""Calibrate the launch after an encoder-triggered change of the wrist path.

Run the pickup ONNX controller again from rest on training profiles only.
Neither future ball state nor randomization metadata is a policy input.
Keep the gate, arm pulse and both history alignments frozen throughout.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fit_g1_wrist as pickup
import g1_wrist_audit as paired
import numpy as np
import torch
from g1_lift_storage import verify_samples, write_array
from g1_pressure_loss import centered_clearance

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.wrist_feedback import aim_head, bounded_aim_cm
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

KIND = "g1-wrist-launch"
HEADS = (("compact", 93, 876529), ("full", 12, 876530))
SLOT = np.dtype([("group", "U12"), ("profile", "i4"), ("slot", "i4")])


def read(path):
    return json.loads(path.read_bytes())


def starting_point(initial, root):
    teacher, actor, info = pickup.teacher_and_actor(initial, root / "estimate")
    pulse = pickup.install_pulse(actor, info, root / "staged")
    folder = root / "pickup"
    policy = Deployment(folder / "deploy")
    run = read(folder / "train/run.json")
    graph = policy.manifest
    verify_samples(folder / "train/checkpoint.json", graph["checkpoint_sha256"])
    if (
        run["kind"] != pickup.KIND
        or run["checkpoint_sha256"] != graph["checkpoint_sha256"]
        or run["policy_sha256"] != teacher.manifest["policy_sha256"]
        or run["court_sha256"] != teacher.manifest["court_sha256"]
        or graph["court_sha256"] != run["court_sha256"]
        or run["wave_sha256"] != pulse["wave_sha256"]
        or run["predictor_sha256"] != info["predictor_sha256"]
        or policy.wrist_feedback is None
        or not graph["simulation_only"]
        or any(run["data"][key] != info["data"][key] for key in ("normal", "extra"))
    ):
        raise ValueError("Different wrist calibration, parent or court")
    model = read_policy(teacher.model(), folder / "train").eval().requires_grad_(False)
    if model.wrist_feedback is None or model.wrist_feedback.compact is not None:
        raise ValueError("Expected an unadjusted wrist policy")
    verify_frozen(actor, model, skip={"wrist_feedback.early", "wrist_feedback.launch"})
    return teacher, policy, model, run


def verify_frozen(previous, current, *, skip=()):
    """Require every inherited weight to be identical, including the predictor."""
    new = dict(current.named_parameters())
    for key, p in previous.named_parameters():
        if key not in skip and (key not in new or not torch.equal(p, new[key])):
            raise ValueError(f"Unexpected change to frozen parameter {key}")


def collect(source, actors, jobs, *, workers, meshes=None):
    """Preserve original noise slot numbers and deterministic profile order."""

    def simulate(job):
        name, i, slots, prefix = job
        trial = pickup.trials.reset(name, i)
        scores, launches = paired.batch(
            source, actors, trial, expected=prefix, slots=slots, meshes=meshes
        )
        ids = np.array([(name, i, j) for j in slots], dtype=SLOT)
        return scores, launches[1], ids

    batches = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j in range(0, len(jobs), 48):
            batches.extend(pool.map(simulate, jobs[j : j + 48]))
            if j % 384 == 0:
                print(j, len(jobs), flush=True)
    return tuple(map(np.concatenate, zip(*batches, strict=True)))


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def materialize(initial, root, data, *, workers=1, record=None):
    teacher, policy, model, run = starting_point(initial, root)
    jobs, digests, counts = pickup.selected(data, teacher, model)
    if run["data"] != digests or run["screen"] != counts or not jobs:
        raise ValueError("Unexpected training split or pulse activations")
    # Keep the complete surface audit out of the input features and labels.
    meshes = None
    motion = read(root / "staged/run.json")
    if "origin" in motion:
        import g1_shell_loss as shell

        meshes = shell.visible()
        if shell.identity(meshes) != motion["mesh_sha256"]:
            raise ValueError("Different wrist meshes in launch replay")
    scores, rows, ids = collect(
        initial / "deploy/court.xml",
        (teacher, policy),
        jobs,
        workers=workers,
        meshes=meshes,
    )
    if len(rows) != run["shots"] or int(scores["active"].sum()) != sum(
        v["active"] for v in counts.values()
    ):
        raise ValueError("Unexpected number of wrist calibration trials")
    if not np.all(scores["active"]):
        raise ValueError(
            "Inactive near misses cannot train a wrist-conditional correction"
        )
    for k, h in digests.items():
        verify_samples(data / (k + ".npy"), h)
    sources = {
        k: digest(v) for k, v in (("slots", ids), ("scores", scores), ("release", rows))
    }
    if record is not None:
        record.mkdir(parents=True, exist_ok=False)
        samples = {
            k: write_array(record / (k + ".npy"), v)
            for k, v in (("slots", ids), ("scores", scores), ("release", rows))
        }
        write_json(
            record / "run.json",
            dict(
                samples=samples,
                arrays=sources,
                policy_sha256=policy.manifest["policy_sha256"],
            ),
        )
    return teacher, policy, model, run, rows, scores, sources


@torch.no_grad()
def describe(model, rows):
    obs = torch.from_numpy(np.column_stack((rows["target"], rows["angles"])))
    aligned = model.launch_observation(obs)
    aim = model.corrected_aim(aligned)
    features = model.wrist_feedback.aim_features(
        model, obs[:, 2:] - model.center, aligned, aim
    )
    return *features, aim, model.applied_aim(aim)


def training_data(model, rows, scores):
    batches = (describe(model, rows[i : i + 512]) for i in range(0, len(rows), 512))
    common, pressure, raw, strength, aim, applied = [
        torch.cat(items) for items in zip(*batches, strict=True)
    ]
    # Labels only. A shallow arc still needs forward lead after recentering.
    error = (rows["target"] - rows["crossing"]) * 100.0
    center = centered_clearance(rows["apex_m"], rows["horizontal_velocity"])[0]
    clearance = center * 1000.0 - rows["shift"][:, 0]
    error[:, 0] += np.clip(9.5 - clearance, 0, 14) * 0.12
    desired = torch.from_numpy(error) + 0.7 * (applied - aim) * 100.0
    weight = 1.0 + np.clip((12.0 - scores["swept_mm"][:, 1]) / 6.0, 0, 4.0) ** 1.25
    return (
        (common, pressure, raw),
        strength,
        desired.clamp(-7.5, 7.5),
        torch.tensor(weight.copy())[:, None],
    )


def normalize(inputs):
    # Keep the analytic features and the raw encoders in separate blocks.
    # Only whiten the many correlated channels of encoder history.
    means, transforms = [], []
    for k, part in enumerate(inputs):
        mean = part.mean(0)
        means.append(mean)
        p = part - mean
        floor = (0.007, 0.046, 0.000040)[k]
        if k == 2:
            e, v = torch.linalg.eigh(p.T @ p / len(p))
            scale = (v / (e.clamp_min(0) + floor**2).sqrt()) @ v.T
        else:
            scale = torch.diag(1 / p.square().mean(0).sqrt().clamp(min=floor))
        transforms.append(scale)
    return torch.cat(means), torch.block_diag(*transforms)


def train_head(samples, name, epochs, seed):
    if name not in {"compact", "full"} or epochs < 1:
        raise ValueError("Invalid wrist aim schedule")
    inputs, strength, target, weight = samples
    blocks = inputs[:2] if name == "compact" else inputs
    center, scale = normalize(blocks)
    raw = torch.cat(blocks, dim=1)
    x = ((raw - center) @ scale).float()
    y, g, w = target.float(), strength.float(), weight.float()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = aim_head(x.shape[1])
    rng = torch.Generator().manual_seed(148274)
    opt = torch.optim.AdamW(
        head.parameters(), lr=0.00145, weight_decay=0.024, fused=True
    )
    history = []
    for k in range(epochs):
        opt.param_groups[0]["lr"] = 0.000057 + 0.00089 * (
            1 + np.cos(np.pi * k / epochs)
        )
        for ix in torch.randperm(len(x), generator=rng).split(256):
            opt.zero_grad(set_to_none=True)
            pred = bounded_aim_cm(head(x[ix]), g[ix])
            sq = (pred - y[ix]).square().sum(1, keepdim=True)
            # Robust weighting attenuates the influence of occasional large misses.
            loss = (
                w[ix]
                * (
                    sq * (1 + sq.detach() / 0.65**2).rsqrt()
                    + 0.005 * pred.square().sum(1, keepdim=True)
                )
            ).mean()
            loss.backward()
            opt.step()
        if k + 1 in (4, 12, 24, 50, epochs):
            with torch.no_grad():
                fitted = bounded_aim_cm(head(x), g).double()
                err = (target - fitted).square().sum(1).sqrt() * 10
                row = dict(
                    epoch=k + 1,
                    mean_error_mm=float(err.mean()),
                    max_error_mm=float(err.max()),
                )
                history.append(row)
                print(name, row, flush=True)
    # Fold the learned change of coordinates into the double precision actor.
    with torch.no_grad():
        head = head.double()
        matrix = head[0].weight @ scale.T
        head[0].weight.copy_(matrix)
        head[0].bias.sub_(matrix @ center)
        torch.testing.assert_close(
            bounded_aim_cm(head(raw), strength), fitted, rtol=1.0e-7, atol=4.0e-5
        )
    return head, history


def fit(initial, root, data, output, *, workers=1, record=None):
    source = materialize(initial, root, data, workers=workers, record=record)
    teacher, policy, model, run, rows, scores, arrays = source
    samples = training_data(model, rows, scores)
    model.wrist_feedback.enable_aim(model)
    history = {}
    for name, epochs, seed in HEADS:
        head, stats = train_head(samples, name, epochs, seed)
        getattr(model.wrist_feedback, name).load_state_dict(head.state_dict())
        history[name] = stats
    arena = teacher.model()
    verify_frozen(read_policy(arena, root / "pickup/train"), model)
    if model.command_margin(arena) != run["command_bounds"]:
        raise ArithmeticError("Wrist aim changed the command envelope")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(model, arena))
    report = dict(
        kind=KIND,
        policy_sha256=policy.manifest["policy_sha256"],
        checkpoint_sha256=run["checkpoint_sha256"],
        schedule=HEADS,
        history=history,
        training=arrays,
        baseline=paired.summary(scores),
    )
    write_json(
        output / "run.json", dict(run, aim=report, checkpoint_sha256=file_sha256(path))
    )
    print(file_sha256(path), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "root", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    fit(**vars(parser.parse_args()))
