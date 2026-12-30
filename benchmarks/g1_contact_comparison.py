"""Matched court replays of difficult shots with actual ONNX controllers.

Draw the same resets, latency, encoder noise and court for both versions.
Generate all control signals on each trajectory. The stored pre-launch
state is used only for an independent audit, never as an arena input.
"""

from dataclasses import dataclass

import audit_g1_hold_arena as arena
import evaluate_g1_hold as evaluation
import g1_wrist_mesh as wrist
import numpy as np
from g1_support_sensors import TIPS

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recovery import settling_metrics
from embodiedforge.basketball.replay import _ring_gap, actuator_demand
from embodiedforge.basketball.scene import SIDES

CASES = (
    ("middle", "train", "normal", 7226, 1),
    ("wrist", "train", "normal", 7574, 8),
    ("stance", "development", "loaded", 589, 11),
    ("basket", "train", "normal", 3102, 6),
)


@dataclass(frozen=True)
class Match:
    title: str
    trial: tuple
    radius: float
    origin: np.ndarray
    lag: int
    states: np.ndarray
    net: np.ndarray
    readings: dict
    results: list

    def motor(self, tick):
        return tick - self.lag


def simulate(actor, source, trial, slot, split, kind, profile, meshes):
    pre = evaluation.hr.simulate(source, actor, trial)
    row = pre.launch[slot]
    spot, params = arena.condition(kind, profile, split, slot, row)
    params["settle"] = True
    result = arena.distal.measure_trial(actor, profile, slot, row, spot, params)
    shot, detail = arena.paired.paired_pickup(source, actor, row, *result)
    radius = params["radius"]
    model = pre.model
    demand = (
        np.abs(actuator_demand(model, shot.states, shot.commands))
        / model.actuator_forcerange[:, 1]
    )
    np.testing.assert_allclose(
        demand.max(), shot.metrics["peak_demand_fraction"], rtol=1.0e-10, atol=1.0e-10
    )
    tips = shot.hand_patch_loads_n[:, :, TIPS]
    limit = 300 + params["delay"]
    centers = wrist.from_poses(model, shot.states[:limit])
    gaps = np.stack(
        [
            m.nearest(centers[None, :, j], radius, full=True)[0][0]
            for j, m in enumerate(meshes)
        ],
        axis=1,
    )
    ring = _ring_gap(shot.states[:-1, 36:39], radius) * 1000.0
    floor = np.flatnonzero(shot.states[:-1, 38] <= radius)
    if not len(floor):
        raise ArithmeticError("No recorded floor contact after release")
    pairs = arena.hold_signals(tips[params["delay"] :])
    detail["metrics"].update(
        foot_n=float(np.min(shot.foot_loads_n)),
        pair_n=float(pairs["pair_n"]),
        six_n=float(pairs["six_n"]),
        shell_mm=float(gaps.min()),
        wrist_side=SIDES[gaps.min(axis=0).argmin()],
        unloaded_steps=int(shot.metrics["unloaded_steps"]),
        landing_tick=int(floor[0]),
        tail_foot_n=float(shot.foot_loads_n[STEPS:].min()),
        **settling_metrics(shot, shot.commands[-1]),
    )
    if shot.net is None or not np.isfinite(shot.net).all():
        raise ValueError("Expected a complete arena recording")
    readings = dict(
        tips=tips, feet=shot.foot_loads_n, demand=demand.max(1), wrist=gaps, ring=ring
    )
    return shot, detail, readings, spot, radius


def capture(bundles, cases=CASES):
    actors = [Deployment(x) for x in bundles]
    if (
        len(actors) != 2
        or actors[0].manifest["court_sha256"] != actors[1].manifest["court_sha256"]
    ):
        raise ValueError("Use two compatible G1 deployments")
    meshes = evaluation.shell.visible()
    for title, split, kind, profile, slot in cases:
        if split not in ("train", "development"):
            raise ValueError("This film compares training and development cases")
        trial = evaluation.draw(kind, profile, split)
        rows = [
            simulate(
                actor, folder / "court.xml", trial, slot, split, kind, profile, meshes
            )
            for actor, folder in zip(actors, bundles, strict=True)
        ]
        shots, details, measurements, spots, radii = zip(*rows, strict=True)
        if spots[0] != spots[1] or radii[0] != radii[1]:
            raise ValueError("Court or ball changed between takes")
        for actor, detail in zip(actors, details, strict=True):
            detail["policy"] = actor.manifest["policy_sha256"]
            if actor.recovery_sha256 is not None:
                detail["recovery_sha256"] = actor.recovery_sha256
        yield Match(
            title,
            (split, kind, profile, slot),
            float(radii[0]),
            np.asarray(spots[0].origin),
            int(trial.delay[slot]),
            np.stack([shot.states for shot in shots]),
            np.stack([shot.net for shot in shots]),
            {k: np.stack([a[k] for a in measurements]) for k in measurements[0]},
            list(details),
        )
