"""Learn the residual aim after fitting the optional G1 ball-response pulses.

Evaluate a nominal and a varied ball at the same queued lift and record the
actual free-flight crossing Z for each command A. The input for the inverse
is Z and the causal measured lift. The target is the remaining part of A-Z.
Independent arena rollouts check the rim, net, actuator and contact limits.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from fit_g1_ball_response import load_actor
from g1_ball_trials import SHOTS, load_trials, unpack, verify_samples
from g1_contact_trials import trial_model
from g1_launch_cache import labels as cached_labels
from g1_lift_storage import write_array
from g1_pressure_inverse import ORDER, SEED, report
from g1_pressure_inverse import train as train_pressure
from mujoco import rollout

from embodiedforge.basketball.ball_response import (
    AUX,
    material_features,
    material_model,
    radius_gate,
)
from embodiedforge.basketball.launch import crossing, release_state
from embodiedforge.basketball.motion import contract
from embodiedforge.basketball.policy import checkpoint
from embodiedforge.basketball.scene import RIM_HEIGHT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

BATCH = 512
MATERIAL_SEED = 6570109
MATERIAL_ORDER = 71672
MATERIAL_EPOCHS = 104


def fit_material(actor, labels, shifts, split, epochs=MATERIAL_EPOCHS):
    """Learn a soft material-change indicator from the measured history.

    In each pair only the first member was perturbed. Simulator changes
    supply supervision only. The gate sees the same projected encoder
    windows as the inverse, without the requested or realized target.
    """
    if (
        not 0 < split < len(labels)
        or epochs < 1
        or shifts.shape != (len(labels), labels.shape[2], 5)
    ):
        raise ValueError("Expected train and held-out pairs with five perturbations")
    response = actor.ball_response
    if response.material is not None:
        raise ValueError("Start with a radius-only response")
    k = actor.residual[0].in_features
    inputs = labels[..., :-2]
    raw = inputs[..., k + 1 : k + 2]
    x = material_features(raw, inputs[..., -AUX:])
    y = torch.zeros_like(raw)
    change = torch.from_numpy(shifts[..., 1:].copy()).abs().amax(-1)
    y[:, 0, :, 0] = ((change - 0.0003) / 0.004).clamp(0, 1)
    # The radius response already takes over away from the noise floor.
    select = radius_gate(raw)[..., 0] < 0.995
    features = x[:split][select[:split]]
    targets = y[:split][select[:split]]
    if not len(targets) or not targets.any() or not (targets < 1).any():
        raise ValueError("Insufficient near-nominal material examples")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(MATERIAL_SEED)
        model = material_model()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.012, fused=True
    )
    order = torch.Generator().manual_seed(MATERIAL_ORDER)
    for epoch in range(epochs):
        optimizer.param_groups[0]["lr"] = (
            0.0035 * 0.5 * (1 + np.cos(np.pi * epoch / epochs)) + 0.00011
        )
        for i in torch.randperm(len(features), generator=order).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(features[i]), targets[i]
            )
            loss.backward()
            optimizer.step()
    response.enable_material()
    response.material.load_state_dict(model.state_dict())
    response.material.requires_grad_(False)
    with torch.no_grad():
        p = model(x[split:]).sigmoid()
        mask = select[split:]
        valid = y[split:][mask]
        error = (p[mask] - valid).square()
        return dict(
            model_seed=MATERIAL_SEED,
            shuffle_seed=MATERIAL_ORDER,
            epochs=epochs,
            training_examples=len(features),
            validation_examples=len(valid),
            validation_mse=float(error.mean()) if len(valid) else None,
            nominal_mean_activity=float(p[:, 1].mean()),
        )


@torch.no_grad()
def _blends(actor, validation):
    """Cache the deployment blend and nominal prediction for each member."""
    k = actor.residual[0].in_features
    response, residual = (
        deepcopy(actor.ball_response).float(),
        deepcopy(actor.residual).float(),
    )
    for block in validation:
        x = block[:, :-2]
        yield response.blend(x[:, k + 1 : k + 2], x), residual(x[:, :k])


@torch.no_grad()
def examples(source, base, actor, rows, *, clearance=False):
    """Label each actual crossing. Only paired trials contain a nominal twin."""
    profile = unpack(rows["dynamic"][0])
    output = []
    target = torch.from_numpy(rows["target"].copy())
    conditions = [("", rows["shift"][0])]
    if "nominal_angles" in rows.dtype.names:
        conditions.append(("nominal_", np.zeros(5)))
    for prefix, change in conditions:
        world = trial_model(source, profile, change)
        angles = torch.from_numpy(rows[prefix + "angles"].copy())
        start = rows[prefix + "state"].copy()
        offsets = angles - actor.center
        raw, mm, shift = actor.ball_response.observe(offsets)
        aligned = angles - shift
        # Start near the target using only the original policy on aligned input.
        aim = base.corrected_aim(torch.cat((target, aligned), dim=1))
        # A forecast is conditioned on the requested shot. Feed back the
        # first realised crossing once so its pressure features match those
        # of the inverse label. Both rollouts use the same measured lift,
        # initial state and arm aim. No future state enters the policy.
        actual = target
        sim = mj.MjData(world)
        passes = 2 if actor.ball_response.forecast is not None else 1
        for _ in range(passes):
            commands = actor.commands_for_aim(torch.cat((actual, angles), dim=1), aim)
            path = rollout.rollout(world, sim, start, commands.numpy())[0]
            final = release_state(torch.from_numpy(path[:, :, 1:]))
            actual, apex = crossing(final)
            if (apex <= RIM_HEIGHT).any() or not torch.isfinite(actual).all():
                raise ValueError("Incomplete shot in the paired training set")
        inputs, estimate, _ = actor.ball_response.inverse_features(
            actor, actual, offsets, aligned, raw, mm
        )
        residual = 100 * (actor.applied_aim(aim) - actual - estimate)
        fields = [inputs, residual]
        if clearance:
            from g1_front_clearance import margin_mm

            fields.append(margin_mm(apex, final, change[0]))
        output.append(torch.cat(fields, dim=1).float())
    return torch.stack(output)


def paired_launches(source, base, actor, rows, workers, *, clearance=False):
    width = actor.ball_response.inverse[0].in_features
    paired = "nominal_angles" in rows.dtype.names
    members = 2 if paired else 1
    label = "paired" if paired else "supplementary"
    data = torch.empty(
        (len(rows), members, SHOTS, width + 2 + int(clearance)), dtype=torch.float32
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for first in range(0, len(rows), 128):
            stop = min(first + 128, len(rows))
            for i, items in enumerate(
                pool.map(
                    lambda x: examples(source, base, actor, x, clearance=clearance),
                    rows[first:stop],
                ),
                first,
            ):
                data[i].copy_(items)
            if not first or stop % 512 == 0 or stop == len(rows):
                print(f"{label} launches {stop}/{len(rows)}", flush=True)
    return data


def train(actor, data, split, epochs, *, supplement=None):
    """Calibrate in float32. Report each held-out half separately."""
    if not 0 < split < len(data) or epochs <= 0:
        raise ValueError("Training and validation must both be nonempty")
    width = data.shape[-1]
    combined = data[:split].transpose(0, 1).reshape(-1, width)
    if supplement is not None:
        if supplement.shape[1:] != (1, SHOTS, width) or not len(supplement):
            raise ValueError("Expected unpaired supplementary launches")
        combined = torch.cat((combined, supplement.reshape(-1, width)), dim=0)
    inputs = combined[:, :-2].contiguous()
    targets = combined[:, -2:].contiguous()
    validation = data[split:].transpose(0, 1).reshape(2, -1, width)
    blends = list(_blends(actor, validation))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = deepcopy(actor.ball_response.inverse).float().requires_grad_(True)
        for layer in model:
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0028, weight_decay=0.016, fused=True
    )
    order = torch.Generator().manual_seed(ORDER)
    for epoch in range(1, epochs + 1):
        optimizer.param_groups[0]["lr"] = (
            0.0038 * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs)) + 0.000105
        )
        for i in torch.randperm(len(inputs), generator=order).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            err = model(inputs[i]) - targets[i]
            err.square().mean().backward()
            optimizer.step()
        if epoch in (1, 4, 10, epochs) or epoch % 20 == 0:
            with torch.no_grad():
                actor.ball_response.inverse.load_state_dict(model.state_dict())
                metrics = dict(
                    epoch=epoch, training=report(model(inputs[:8192]) - targets[:8192])
                )
                for name, block, (amount, base) in zip(
                    ("varied", "nominal"), validation, blends, strict=True
                ):
                    extra = model(block[:, :-2])
                    blended = base + amount * (extra - base)
                    metrics[name] = report(extra - block[:, -2:])
                    metrics[name + "_blended"] = report(blended - block[:, -2:])
            yield metrics


def save_inverse(actor, folder, epoch):
    """Keep just the part that changes in this stage for exact training replays."""
    path = folder / f"inverse-{epoch:04d}.npz"
    response = actor.ball_response
    state = response.inverse.state_dict()
    if response.trim is not None:
        state.update(response.trim.state_dict(prefix="trim."))
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in state.items()})
    return file_sha256(path)


def restore_inverse(actor, folder, entry):
    """The actor must already contain the calibrated lift, readout and arm pulses."""
    path = folder / f"inverse-{entry['epoch']:04d}.npz"
    if file_sha256(path) != entry["inverse_sha256"]:
        raise ValueError("Mismatched inverse snapshot")
    with np.load(path, allow_pickle=False) as f:
        weights = {key: torch.from_numpy(f[key]) for key in f.files}
    response = actor.ball_response
    extra = {
        k.removeprefix("trim."): weights.pop(k)
        for k in tuple(weights)
        if k.startswith("trim.")
    }
    if bool(extra) != ("trim_epoch" in entry):
        raise ValueError("Mismatched encoder trim snapshot")
    if extra:
        response.enable_encoder_trim()
        response.trim.load_state_dict(extra, strict=True)
    else:
        # The final policy may include a later fit. Earlier epochs must
        # replay without any contribution from that fit.
        response.trim = None
    response.inverse.load_state_dict(weights, strict=True)


def pressure_path(directory):
    """Accept exactly one linear or nonlinear pressure calibration."""
    files = [directory / f"pressure.{suffix}" for suffix in ("npy", "npz")]
    present = [path for path in files if path.is_file()]
    if len(present) != 1:
        raise ValueError("Expected one pressure calibration")
    return present[0]


def install_pressure(response, directory, digest):
    """Bind fitted arm vectors to the encoder projection that generated them."""
    path = pressure_path(directory)
    if file_sha256(path) != digest:
        raise ValueError("The pressure projection has changed")
    response.enable_pressure()
    if path.suffix == ".npz":
        response.enable_forecast()
        with np.load(path, allow_pickle=False) as data:
            bank = data["projection"]
            state = {
                k: torch.from_numpy(data[k]) for k in data.files if k != "projection"
            }
        if set(state) != set(response.forecast.state_dict()) or any(
            v.shape != state[k].shape or not torch.isfinite(state[k]).all()
            for k, v in response.forecast.state_dict().items()
        ):
            raise ValueError("Malformed pressure forecast")
        response.forecast.load_state_dict(state)
    else:
        bank = np.load(path, allow_pickle=False)
    if (
        bank.shape != tuple(response.pressure.shape)
        or bank.dtype != np.float64
        or not np.isfinite(bank).all()
    ):
        raise ValueError("Malformed pressure calibration")
    with torch.no_grad():
        response.pressure.copy_(torch.from_numpy(bank))


def fit(
    source,
    initial,
    readout,
    trials,
    pulses,
    output,
    workers,
    epochs,
    material=False,
    save_examples=None,
    supplement=None,
    reserve_mm=0.0,
    save_supplement=None,
    clearance=False,
    specialize=False,
    launch_cache=None,
):
    if workers < 1 or epochs < 1:
        raise ValueError("Expected a positive worker and epoch count")
    torch.set_num_threads(1)
    if supplement is None and save_supplement is not None:
        raise ValueError("No supplementary launches to save")
    model, base, actor, info = load_actor(
        source, initial, readout, reserve_mm=reserve_mm
    )
    data, meta = load_trials(trials, source)
    if info.get("lift_sha256") != meta.get("lift_sha256"):
        raise ValueError("Inconsistent early lift across calibration stages")
    if info["pairs_sha256"] != meta["pairs_sha256"]:
        raise ValueError("Hold out the same matched lifts for both fits")
    pulse_hash = pressure_hash = None
    if pulses is not None:
        motion = json.loads((pulses / "run.json").read_bytes())
        for k in ("readout_sha256", "pairs_sha256", "court_sha256"):
            if motion[k] != info[k]:
                raise ValueError(f"Mismatched arm fit for {k}")
        if motion.get("lift_sha256") != info.get("lift_sha256"):
            raise ValueError("The arm pulses use a different lift")
        if (
            motion["initial_sha256"] != base.source_sha256
            or motion["contract"] != contract(model)
            or not motion["stages"]
        ):
            raise ValueError("The arm pulses were fitted for a different base shot")
        path = pulses / f"arm-{len(motion['stages']) - 1}.npy"
        pulse_hash = file_sha256(path)
        if pulse_hash != motion["stages"][-1]["sha256"]:
            raise ValueError("The final arm pulses have changed")
        weights = np.load(path, allow_pickle=False)
        if (
            weights.shape != tuple(actor.ball_response.arm.shape)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Malformed arm calibration")
        pressure_hash = motion.get("pressure_sha256")
        if motion.get("kind") == "g1-pad-pressure" and not pressure_hash:
            raise ValueError("Missing pressure projection for the arm pulses")
        if pressure_hash:
            install_pressure(actor.ball_response, pulses, pressure_hash)
        actor.ball_response.arm.copy_(torch.from_numpy(weights))
    elif actor.ball_response.arm.count_nonzero():
        raise ValueError("The comparison requires a fixed nominal arm")
    if specialize and (material or actor.ball_response.forecast is None):
        raise ValueError(
            "Specialization requires a forecast and fits its own material gate"
        )
    if actor.ball_response.forecast is not None and material:
        raise ValueError(
            "Fit the inverse on all forecast launches, including nominal ones"
        )
    if (reserve_mm or clearance) and pressure_hash is None:
        raise ValueError(
            "Extra range and clearance require aim-independent pressure pulses"
        )
    margin = actor.command_margin(model)
    if margin["min_margin_rad"] <= 0.0:
        raise ValueError("Uncertified command range")
    extra = extra_info = None
    if supplement is not None:
        from g1_pad_trials import load

        extra, extra_info = load(source, info, supplement)
    output.mkdir(exist_ok=False, parents=True)
    split = meta["training_profiles"]

    def collect(rows, name, digest, members):
        def generate():
            result = paired_launches(
                source, base, actor, rows, workers, clearance=clearance
            )
            verify_samples(rows.filename, digest)
            return result

        provenance = dict(
            version=1,
            mujoco=mj.__version__,
            torch=str(torch.__version__),
            court=info["court_sha256"],
            initial=base.source_sha256,
            readout=info["readout_sha256"],
            lift=info.get("lift_sha256"),
            pulses=pulse_hash,
            pressure=pressure_hash,
            reserve_mm=reserve_mm,
            clearance=clearance,
            material=material,
            specialize=specialize,
            samples=digest,
        )
        width = actor.ball_response.inverse[0].in_features + 2 + int(clearance)
        return cached_labels(
            launch_cache,
            name,
            provenance,
            (len(rows), members, SHOTS, width),
            generate,
        )

    raw = collect(data, "paired", meta["pairs_sha256"], 2)
    labels = raw[..., :-1] if clearance else raw
    examples_hash = None
    if save_examples is not None:
        examples_hash = write_array(save_examples, labels.numpy())
    gate = (
        fit_material(actor, labels, data["shift"], split)
        if material or specialize
        else None
    )
    if gate:
        print(json.dumps({"material": gate}, allow_nan=False), flush=True)
    extra_labels = supplement_hash = None
    if extra is not None:
        raw_extra = collect(extra, "extra", extra_info["lift_data_sha256"], 1)
        extra_labels = raw_extra[..., :-1] if clearance else raw_extra
        if save_supplement is not None:
            supplement_hash = write_array(save_supplement, extra_labels.numpy())
    margin_info = None
    if clearance:
        from g1_front_clearance import fit as fit_clearance

        margin_info = fit_clearance(
            actor.ball_response, raw, split, raw_extra if extra is not None else None
        )
        print(json.dumps({"clearance": margin_info}, allow_nan=False), flush=True)
    history = []
    calibrate = train_pressure if specialize else train
    for row in calibrate(actor, labels, split, epochs, supplement=extra_labels):
        row["inverse_sha256"] = save_inverse(actor, output, row["epoch"])
        print(json.dumps(row, allow_nan=False), flush=True)
        history.append(row)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    write_json(
        output / "run.json",
        dict(
            kind="g1-ball-response-inverse",
            initial_sha256=base.source_sha256,
            checkpoint_sha256=file_sha256(path),
            command_bounds=margin,
            history=history,
            training_examples=(2 * split + (len(extra) if extra is not None else 0))
            * SHOTS,
            supplementary=extra_info,
            validation_examples=2 * (len(data) - split) * SHOTS,
            versions=dict(mujoco=mj.__version__, torch=torch.__version__),
            material=gate,
            specialized_inverse=specialize,
            clearance=margin_info,
            model_seed=SEED,
            shuffle_seed=ORDER,
            epochs=epochs,
            readout_sha256=info["readout_sha256"],
            lift_sha256=info.get("lift_sha256"),
            pairs_sha256=info["pairs_sha256"],
            pulses_sha256=pulse_hash,
            pressure_sha256=pressure_hash,
            pressure_forecast=actor.ball_response.forecast is not None,
            label_passes=2 if actor.ball_response.forecast is not None else 1,
            extra_reach_mm=reserve_mm,
            supplementary_examples_sha256=supplement_hash,
            examples_sha256=examples_hash,
            court_sha256=info["court_sha256"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "initial", "readout", "trials"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "pulses",
        type=Path,
        nargs="?",
        help="Calibrated arm pulses. Omit to keep the nominal arm dynamics.",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--launch-cache",
        type=Path,
        help="Save or verify and reuse the complete native labels, including rim clearance",
    )
    parser.add_argument(
        "--save-examples",
        type=Path,
        help="Optional new NumPy file containing the paired examples only",
    )
    parser.add_argument(
        "--save-supplement",
        type=Path,
        help="Optional new NumPy file containing only supplementary examples",
    )
    parser.add_argument(
        "--reserve-mm",
        type=float,
        default=0.0,
        help="Extend the forward aim before relabelling pressure-corrected shots",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument(
        "--supplement",
        type=Path,
        help="Additional training lifts from g1_pad_trials.py",
    )
    parser.add_argument(
        "--material",
        action="store_true",
        help="Infer rubber variation even at nominal radius",
    )
    parser.add_argument(
        "--clearance",
        action="store_true",
        help="Fit bounded forward lead from the centred arc of the training launches",
    )
    parser.add_argument(
        "--specialize",
        action="store_true",
        help="Calibrate nominal and varied balls with a bounded secondary correction",
    )
    fit(**vars(parser.parse_args()))
