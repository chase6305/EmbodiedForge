"""Compare a massless simulated palm insert with the original fixed G1 hand."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import audit_g1_substeps as court
import mujoco as mj
import numpy as np
from audit_g1_fine_arena import measured

from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot, mirror_joints
from embodiedforge.runtime.hashing import file_sha256

PAD_RADIUS = 0.007


# Distances are in milliradians, evaluated at 500 Hz in shooting-arm order.
JOINTS = (22, 23, 24, 25, 27, 28)
CENTERS = (147, 185, 222)
HALF_WIDTH = 32


def trim_wave(weights, *, left):
    """Three smooth pulses. Only the shooting arm can receive an offset."""
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (3, 6)
        or not np.isfinite(weights).all()
        or abs(weights).max() > 4
    ):
        raise ValueError("Expected three bounded six-joint pulses")
    end = CENTERS[-1] + HALF_WIDTH
    delta = np.arange(end)[:, None] - np.array(CENTERS)
    basis = np.where(
        abs(delta) < HALF_WIDTH, np.cos(np.pi * 0.5 * delta / HALF_WIDTH) ** 2, 0.0
    )
    wave = np.zeros((end, 29))
    wave[:, JOINTS] = basis @ weights * 0.001
    return mirror_joints(wave) if left else wave


class TrimController:
    def __init__(self, controller, wave, limits):
        self.controller = controller
        self.wave = wave
        self.limits = limits

    @property
    def finished(self):
        return self.controller.finished

    def step(self, tick, ball=None, joints=None):
        command = self.controller.step(tick, ball, joints)
        if CENTERS[0] - HALF_WIDTH < tick < len(self.wave):
            command = command + self.wave[tick]
            low, high = self.limits
            if (
                not np.isfinite(command).all()
                or (command < low).any()
                or (command > high).any()
            ):
                raise ValueError("Adjusted arm command outside joint limits")
        return command


class TrimmedShot(StyledShot):
    def __init__(self, actor, table, weights, *, left=False):
        super().__init__(actor, table, left=left)
        self.wave = trim_wave(weights, left=left)

    def controller(self, target, *, inference_executor=None):
        original = super().controller(target, inference_executor=inference_executor)
        return TrimController(original, self.wave, self.limits)


def endpoints(side):
    if side not in ("left", "right"):
        raise ValueError("Expected left or right")
    y = 0.0085 if side == "right" else -0.0085
    return (0.077, y, 0.004), (0.100, y, 0.004)


def attach(root, side, tau_ms):
    """Fit a longitudinal capsule in the shooting wrist frame. Keep the original palm."""
    if side not in ("left", "right") or tau_ms not in (22, 32):
        raise ValueError("Expected a shooting side and a tested pad time constant")
    name = f"{side}_palm_contact"
    body = root.find(f".//geom[@name='{name}']/..")
    pad = f"{side}_palm_pad"
    if body is None or root.find(f".//geom[@name='{pad}']") is not None:
        raise ValueError("Expected an unmodified G1 palm")
    source = body.find(f"geom[@name='{name}']")
    attrs = dict(source.attrib)
    attrs.update(
        solimp=".0002 .1 .001 .3 2",
        name=pad,
        fromto=" ".join(str(v) for point in endpoints(side) for v in point),
        size=str(PAD_RADIUS),
        mass="0",
        solref=f"{tau_ms * 0.001} 1",
        rgba=".12 .53 .57 1",
    )
    return ET.SubElement(body, "geom", attrs)


def replay(actor, trial, f, tau_ms, *, net=True):
    scene = "arena" if net else "original"
    if isinstance(actor, TrimmedShot) and tau_ms != 32:
        raise ValueError("Arm trim is calibrated for the 32 ms pad")
    side = "left" if actor.left else "right"

    def plant(original):
        # Recompile the collision hierarchy after adding geometry. The original
        # validated model has already provided the controller reference pose.
        _, cfg = court.parameters(trial)
        root = ET.fromstring(
            actor.base.court_xml(
                mass=cfg["mass"],
                radius=cfg["radius"],
                friction=cfg["friction"],
                court=scene,
            )
        )
        attach(root, side, tau_ms)
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        for name in ("rubber", "dynamics"):
            if name in cfg:
                cfg[name].apply(model)
        np.testing.assert_array_equal(model.body_mass, original.body_mass)
        np.testing.assert_array_equal(model.body_inertia, original.body_inertia)
        return model

    if f not in (2, 4):
        raise ValueError("Use 1 or 0.5 ms integration")
    result, trace = court.shoot(
        actor,
        trial,
        f,
        record=True,
        court=scene,
        perturb_plant=plant if tau_ms is not None else None,
    )
    pad = trace.pad_n[:, 1] if tau_ms is not None else np.zeros(len(trace.regions))
    result.update(
        pad_peak_n=float(pad.max()),
        pad_ms=float((pad >= 1).sum() * 2 / f),
        slip=measured(trace, trial["delay"], f),
    )
    return result, trace


def cases(count, seed):
    if count < 0:
        raise ValueError("Expected nonnegative trial count")
    for i, trial in enumerate(court.sample(count, seed, bool(count))):
        for f in (2, 4) if not count else (2 if i % 2 == 0 else 4,):
            yield i, trial, f


def load_trim(path, bundle):
    with np.load(path, allow_pickle=False) as data:
        if data["parent"].item() != file_sha256(bundle / "manifest.json"):
            raise ValueError("Arm trim fitted for a different deployment")
        return data["weights"]


def audit(bundle, output, grid, left, count, seed, trim=None):
    table = ReleaseTable.load(grid, bundle) if grid else None
    actor = StyledShot(court.Deployment(bundle), table, left=left)
    variants = [("base", actor, None), ("pad22", actor, 22), ("pad32", actor, 32)]
    if trim is not None:
        adjusted = TrimmedShot(actor.base, table, load_trim(trim, bundle), left=left)
        variants = [("pad32", actor, 32), ("tuned", adjusted, 32)]
    output.mkdir()
    path = output / "pairs.jsonl"
    with path.open("x") as stream:
        for i, trial, f in cases(count, seed):
            row = dict(slot=i, trial=trial, substeps=f)
            for key, pilot, tau in variants:
                row[key], trace = replay(pilot, trial, f, tau)
                if not count and i == 0 and f == 4:
                    np.savez_compressed(
                        output / f"{key}.npz",
                        pose=trace.states[:1280, :43],
                        load=trace.distal_n[:1280, 1],
                        pad=trace.pad_n[:1280, 1] if tau else np.zeros(1280),
                    )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    meta = dict(
        parent=file_sha256(bundle / "manifest.json"),
        grid=file_sha256(grid) if grid else None,
        hand="left" if left else "right",
        boundary=bool(count),
        seed=seed if count else None,
        shots=file_sha256(path),
    )
    if trim is not None:
        meta["trim"] = file_sha256(trim)
    (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--grid", type=Path)
    cli.add_argument("--left", action="store_true")
    cli.add_argument(
        "--trim",
        type=Path,
        help="Compare calibrated and unmodified commands on the same 32 ms pad",
    )
    cli.add_argument(
        "--count",
        type=int,
        default=0,
        help="Number of boundary trials, or zero for both clocks at all standard spots",
    )
    cli.add_argument("--seed", type=int, default=912056)
    audit(**vars(cli.parse_args()))
