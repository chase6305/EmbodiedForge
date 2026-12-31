"""Fit the transfer of support from the first pickup pulse to the second.

The eight-window estimate is unchanged. Fade in its command while the
six tips are still carrying the ball, then learn a compensating pulse so
that the launch sees the intended ball and arm motion. All perturbations
share the measured closed prefix of the two trajectories. Only the same
eight-window features may drive the learned correction at deployment.
"""

import argparse
import json
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np
from fit_g1_lift_feedback import ensemble, minimize, system
from g1_ball_trials import delayed_lift
from g1_contact_trials import spec, trial_model
from g1_cradle_loss import Terms
from g1_lift_loss import losses
from g1_lift_readout import (
    MODES,
    STEPS,
    UPPER,
    basis,
    encode,
    load_weights,
    support_delta,
    support_window,
)
from g1_support_cases import CORNERS, OFFSETS, perturb
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.motion import reference
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

NODES = 9
ON = 13
RAMP = 29
SHAPE = (MODES, NODES * UPPER)
REG = [2.1] * MODES
SEED = 190102
SIGMA = 0.000218
PROFILES = ((51, 111, 23, 75, 74, 79, 114), (99, 7, 114, 113, 51, 73, 82))


def directions():
    """Directions for the correction, in issued order, before motor delay."""
    out = np.zeros((STEPS, 29, NODES * UPPER))
    out[ON:, 12:] = np.einsum(
        "tk,ij->tikj", basis(STEPS - ON, NODES), np.eye(UPPER)
    ).reshape(STEPS - ON, UPPER, -1)
    return out


def gate():
    t = np.minimum(np.arange(STEPS) / RAMP, 1.0)
    return t * t * (3 - 2 * t)


def transition(waves, nodes):
    if (
        waves.shape != (MODES, STEPS, UPPER)
        or nodes.shape != SHAPE
        or not np.isfinite(waves).all()
        or not np.isfinite(nodes).all()
        or np.any(waves[:, -1])
    ):
        raise ValueError("Incompatible lift pulse")
    jac = directions()
    return waves * gate()[None, :, None] + np.stack(
        [(jac @ row)[:, 12:] for row in nodes]
    )


def groups():
    for j, pair in enumerate(zip(*PROFILES, strict=True)):
        for side, index in enumerate(pair):
            radius = 1.5 if side else -1.5
            # Cross both signs of the vertical reset with the high/low lag.
            resets = [
                (lag, slot)
                for lag in (0, 10)
                for slot in range(len(OFFSETS))
                if slot % 2 == (j + side + lag // 10) % 2
            ]
            resets.extend([(4, 3), (7, 7), (4, 5), (7, 1)])
            rubber = perturb(index, radius, stress=bool((j + side) % 2))[1:]
            yield (index, radius, resets), rubber


def starts(model, index, resets, weights):
    """Return states just before command 140 arrives, including the queue."""
    lag, slot = np.array(resets).T
    q, base = reference(model)
    init = np.tile(np.r_[0.0, q, np.zeros(model.nv)], (len(lag), 1))
    init[:, 37:40] += OFFSETS[slot]
    data = mj.MjData(model)

    def observe(commands, window):
        states = rollout.rollout(model, data, init, commands)[0]
        angles = grip.measure(
            states[:, :, 8:37],
            first_step=1,
            sigma=SIGMA,
            seed=[SEED, index],
            windows=window.windows,
        )
        return states, angles

    first = support_window(weights)
    raw = delayed_lift(base, lag, None)
    _, early = observe(raw[:, : first.readout], first)
    ctrl = delayed_lift(base, lag, None, support=support_delta(early, weights))
    entry = grip.LIFT.start + lag
    states, later = observe(ctrl[:, : entry.max()], grip.LIFT)
    np.testing.assert_array_equal(early, later[:, : first.width])
    idx = np.arange(len(lag))
    nominal = ctrl[idx[:, None], np.arange(STEPS) + entry[:, None]]
    return zip(states[idx, entry - 1, 1:], nominal, encode(later, weights), strict=True)


def objective(loss, st, ref, c, old, u, nom, dx, dc, du, model):
    stats = losses(loss, st, ref, c, old, u, nom, dx, dc, du, model, stage=4)
    loss.above("squeeze", 3.65 - c.hand_n, 0.11, -dc.hand_n)
    loss.above("plate", 0.00125 - c.housing_m, 0.000013, -dc.housing_m)
    z = slice(0, 16)
    force, df = c.region_n[:, :, :3], dc.region_n[:, :, :3]
    loss.above("continuous", 0.545 - force[z], 0.039, -df[z])
    loss.above("pad", c.tips_m[z, :, :3] + 0.000039, 0.000011, dc.tips_m[z, :, :3])
    loss.above("over", force - 18.5, 0.12, df)
    for name, cols, scale in [
        ("ball", slice(36, 39), 0.000028),
        ("speed2", slice(78, 81), 0.00055),
        ("spin2", slice(81, None), 0.026),
        ("q2", slice(7, 36), 0.00043),
        ("w2", slice(49, 78), 0.007),
    ]:
        loss.add(name, st[-1, cols] - ref[-1, cols], scale, dx[-1, cols])
    loss.add(
        "return",
        c.tips_m[-9:, :, :3] - old.tips_m[-9:, :, :3],
        0.000041,
        dc.tips_m[-9:, :, :3],
    )
    loss.loss = sum(loss.groups.values())
    return stats


class Transition:
    def __init__(
        self,
        source,
        index,
        radius,
        resets,
        weights,
        *,
        stage,
        rubber,
        teacher,
        programs=None,
    ):
        model = trial_model(source, spec(CORNERS[index]), (radius, *rubber))
        self.sim = LaunchAdjoint(model)
        self.contact = ContactTangent(self.sim, compact=True, programs=programs)
        self.shots = []
        waves = weights["waves"].reshape(MODES, -1)
        for state, base, features in starts(model, index, resets, weights):
            target = (features @ waves).reshape(STEPS, UPPER)
            nominal = base.copy()
            nominal[:, 12:] += target
            initial = base.copy()
            initial[:, 12:] += target * gate()[:, None]
            ref = self.sim.forward(state, nominal)
            self.shots.append(
                (
                    state,
                    initial,
                    nominal,
                    ref.states,
                    self.contact.measure(ref),
                    features,
                )
            )

    def evaluate(self, nodes, linearize):
        out = []
        jac = directions()
        du = jac if linearize else jac[:, :, :0]
        for x, init, nom, ref, old, features in self.shots:
            u = init + jac @ (features @ nodes)
            trace = self.sim.forward(x, u)
            c = self.contact.measure(trace)
            if linearize:
                dx, dc = self.contact.push(trace, du)
            else:
                dx = np.empty((*trace.states.shape, 0))
                dc = type(c)(*(np.empty((*s.shape, 0)) for s in vars(c).values()))
            term = Terms(du.shape[-1])
            stats = objective(
                term, trace.states, ref, c, old, u, nom, dx, dc, du, self.sim.model
            )
            out.append((term, features, stats))
        return out


def gradient(source, weights, nodes):
    """Differentiate through loaded contacts, checked against native replays."""
    rows = []
    rng = np.random.default_rng(701251)
    for (index, radius, resets), rubber in groups():
        problem = Transition(
            source,
            index,
            radius,
            [resets[i] for i in (0, 5, 8, 9)],
            weights,
            stage=4,
            rubber=rubber,
            teacher=None,
        )

        def cost(x, linearize=False, problem=problem):
            return system(
                x, problem.evaluate(x, linearize), linearize, regularization=REG
            )

        _, _, grad, _ = cost(nodes, True)
        for v in rng.standard_normal((2, *SHAPE)):
            v /= np.linalg.norm(v)
            step = 1e-7
            native = (cost(nodes + step * v)[0] - cost(nodes - step * v)[0]) / (
                2 * step
            )
            analytic = 2 * grad @ v.ravel()
            error = abs(analytic - native) / max(abs(analytic), abs(native), 1.0)
            rows.append(
                dict(
                    profile=index,
                    radius_mm=radius,
                    analytic=float(analytic),
                    native=float(native),
                    step=step,
                    scaled_error=float(error),
                )
            )
    worst = max(row["scaled_error"] for row in rows)
    return dict(probes=rows, max_scaled_error=worst, passed=worst <= 0.001)


def verify(folder, meta, weights):
    """Rebuild from the unchanged estimator and the compact correction."""
    info = meta["transition"]
    before, saved = folder / "original.npz", folder / "transition.npy"
    if (
        info["initial_lift_sha256"] != file_sha256(before)
        or info["nodes_sha256"] != file_sha256(saved)
        or info["ramp_steps"] != RAMP
        or info["correction_step"] != ON
        or not info["gradient"]["passed"]
    ):
        raise ValueError("Incompatible lift transition")
    original = load_weights(before)
    nodes = np.load(saved, allow_pickle=False)
    if set(original) != set(weights):
        raise ValueError("Changed lift features")
    for key, value in original.items():
        expected = transition(value, nodes) if key == "waves" else value
        np.testing.assert_array_equal(weights[key], expected)
    return original


def fit(source, calibrated, output, workers=1, updates=7, share_graphs=False):
    if workers < 1 or updates < 1:
        raise ValueError("Expected positive workers and updates")
    if output.exists():
        raise FileExistsError(output)
    path = calibrated / "lift.npz"
    weights = load_weights(path)
    meta = json.loads((calibrated / "run.json").read_bytes())
    if (
        meta["kind"] != "g1-support-pickup"
        or "transition" in meta
        or meta["lift_sha256"] != file_sha256(path)
        or meta["court_sha256"] != file_sha256(source)
        or meta["timing"] != grip.LIFT.contract()
        or meta["support_timing"] != support_window(weights).contract()
    ):
        raise ValueError("Expected an unmodified support calibration")
    cases = list(groups())
    count = sum(len(resets) for (_, _, resets), _ in cases)
    with ensemble(
        source,
        4,
        workers,
        weights,
        groups=cases,
        factory=Transition,
        shots=count,
        regularization=REG,
        share_graphs=share_graphs,
    ) as evaluate:
        nodes, history = minimize(evaluate, 4, np.zeros(SHAPE), updates, shape=SHAPE)
    checks = gradient(source, weights, nodes)
    if not checks["passed"]:
        raise ArithmeticError(
            f"Lift derivative failed, error {checks['max_scaled_error']}"
        )
    output.mkdir(parents=True)
    shutil.copyfile(path, output / "original.npz")
    np.save(output / "transition.npy", nodes, allow_pickle=False)
    new = dict(weights, waves=transition(weights["waves"], nodes))
    np.savez(output / "lift.npz", **new)
    meta["transition"] = dict(
        initial_lift_sha256=meta["lift_sha256"],
        nodes_sha256=file_sha256(output / "transition.npy"),
        ramp_steps=RAMP,
        share_graphs=share_graphs,
        correction_step=ON,
        shots=count,
        profiles=len(cases),
        updates=updates,
        history=history,
        gradient=checks,
    )
    meta["lift_sha256"] = file_sha256(output / "lift.npz")
    # All cached angles are closed before the new pulse can reach a motor.
    if "readings_sha256" in meta:
        cache = calibrated / "readings.npy"
        if cache.is_file():
            if file_sha256(cache) != meta["readings_sha256"]:
                raise ValueError("Changed pickup readings")
            shutil.copyfile(cache, output / cache.name)
        else:
            meta.pop("readings_sha256")
    verify(output, meta, load_weights(output / "lift.npz"))
    write_json(output / "run.json", meta)
    print("maximum scaled gradient error", checks["max_scaled_error"], flush=True)


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for name in ("source", "calibrated", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, default=7)
    fit(**vars(parser.parse_args()))
