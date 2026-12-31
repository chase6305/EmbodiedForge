"""Verified shot recordings, shared by deployment checks and visualization."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..runtime.hashing import file_sha256
from . import COURTS
from .court import KNOTS, PINS, rest_shape
from .hand_geometry import REGIONS, HandFit
from .motion import SPOTS, STEPS
from .scene import (
    CAPSULE_COURTS,
    CRADLE_COURTS,
    DISTAL_COURTS,
    DT,
    FITTED_COURTS,
    FREE_START_COURTS,
    MULTI_FINGER,
    RELAXED_COURTS,
    SMOOTH_COURTS,
)


@dataclass(frozen=True)
class Recording:
    run: dict
    shots: list[dict]
    states: np.ndarray
    commands: np.ndarray
    net: np.ndarray | None = None
    hand_region_loads_n: np.ndarray | None = None

    @property
    def inscribed(self):
        return self.run.get("court_sha256") in FITTED_COURTS

    @property
    def free_start(self):
        return self.run.get("court_sha256") in FREE_START_COURTS

    @property
    def relaxed(self):
        return self.run.get("court_sha256") in RELAXED_COURTS

    @property
    def smooth(self):
        return self.run.get("court_sha256") in SMOOTH_COURTS

    @property
    def cradle(self):
        return self.run.get("court_sha256") in CRADLE_COURTS

    @property
    def middle_capsule(self):
        return self.run.get("court_sha256") in CAPSULE_COURTS

    @property
    def distal_capsules(self):
        return DISTAL_COURTS.get(self.run.get("court_sha256"), HandFit.NONE).flag


def load_recording(directory, *, reference=False):
    root = Path(directory)
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    scenario = "reference" if reference else "policy"
    path = root / ("reference.npz" if reference else "replays.npz")
    log = root / "shots.jsonl"
    info = run.get("recordings", {}).get(scenario, {})
    if (
        run.get("kind") != "basketball-onnx-evaluation"
        or run.get("status") != "complete"
        or info.get("file") != path.name
    ):
        raise ValueError("Expected a completed basketball evaluation with --record")
    if file_sha256(path) != info.get("sha256") or file_sha256(log) != run.get(
        "shots_sha256"
    ):
        raise ValueError("Basketball recording changed since evaluation")
    with log.open(encoding="utf-8") as stream:
        shots = []
        for line in stream:
            row = json.loads(line)
            if row["scenario"] == scenario:
                shots.append(row)
                if len(shots) == len(SPOTS):
                    break
    names = [s.name for s in SPOTS]
    with np.load(path, allow_pickle=False) as data:
        states, commands = data["states"], data["commands"]
        if (
            data["dt"].item() != DT
            or data["names"].tolist() != names
            or [s["name"] for s in shots] != names
            or states.shape != (len(SPOTS), STEPS + 1, 84)
            or commands.shape != (len(SPOTS), STEPS, 29)
            or not np.isfinite(states).all()
            or not np.isfinite(commands).all()
        ):
            raise ValueError("Invalid basketball state or control recording")
        court = run.get("court", "original")
        rest = rest_shape(court)
        net = data["net"] if "net" in data else None
        loads = data["hand_region_loads_n"] if "hand_region_loads_n" in data else None
        if run.get("form") in MULTI_FINGER:
            if (
                loads is None
                or loads.shape != (len(SPOTS), STEPS, 2, len(REGIONS))
                or not np.isfinite(loads).all()
                or (loads < 0).any()
            ):
                raise ValueError("Invalid cupped hand force recording")
        if (
            court not in COURTS
            or (rest is not None) != (net is not None)
            or net is not None
            and (
                net.shape != (len(SPOTS), STEPS + 1, *KNOTS.shape)
                or not np.isfinite(net).all()
                or not np.allclose(net[:, 0], rest, rtol=0, atol=2e-7)
                or not np.allclose(net[:, :, :PINS], KNOTS[:PINS], rtol=0, atol=2e-7)
            )
        ):
            raise ValueError("Invalid basketball court or net recording")
    return Recording(run, shots, states, commands, net, loads)
