"""Physical-time checks for replaying the accepted guide-hand updates."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def movie(monkeypatch):
    for package in ("casadi", "mujoco", "torch", "scipy", "PIL"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import render_g1_entry_guide

    return render_g1_entry_guide


def test_gap_one_tick_long_is_not_merged_into_the_first_load(movie):
    f = [0.41, 0.2, movie.EPS_N, 0.135, 0.0]
    event = dict(contacts=movie.contacts(f))
    assert event["contacts"] == [[0, 2], [3, 4]]
    assert [movie.name_at(event, i)[0] for i in range(len(f))] == [
        "承力中",
        "承力中",
        "暂时无载",
        "再次接触",
        "已卸力",
    ]
    for invalid in ([0.0, 0.0], [0.2, np.nan], [[0.2]]):
        with pytest.raises(ValueError):
            movie.contacts(invalid)


def make_case(movie, regression=False):
    from record_g1_entry_guide import LAUNCH_FORMAT

    launch = np.zeros(1, dtype=LAUNCH_FORMAT)
    launch["lag"] = 2
    commands = np.zeros((4, 84, 29))
    states = np.zeros((4, 84, 84))
    forces = np.zeros((4, 84, len(movie.REGIONS)))
    forces[:, :20, movie.RING] = 1.3
    forces[2 if regression else 0, 21:23, movie.LITTLE] = [1.2, 1.51]
    history = []
    for name, load in zip(
        ("before", "right", "withdraw", "after"), forces, strict=True
    ):
        total = load.sum(1)
        history.append(
            dict(stage=name, contacts=movie.contacts(total), peak_return_n=total[22])
        )
    meta = dict(start_tick=movie.grip.START + 2, history=history)
    return dict(states=states, commands=commands, regions=forces, launch=launch), meta


def test_sync_states_loads_and_policy_updates(movie):
    cases = []
    for i in (0, 1):
        data, meta = make_case(movie, bool(i))
        cases.append(movie.sample(meta, movie.check(data, meta), i))
        assert cases[i] == dict(index=i, stage=2 * i, peak=22, leave=20)
        with pytest.raises(ValueError):
            movie.focus(meta["history"], regression=not i)
    plan = list(movie.schedule(cases, 4))
    assert [item["step"] for item in plan if item["kind"] == "update"] == list(range(4))
    for group in (0, 1):
        assert [item["tick"] for item in plan if item.get("sample") == group] == list(
            range(14, 31)
        )
    assert plan[0]["frame"] == 0 and plan[-1]["kind"] == "summary"
    assert all(a["frame"] + a["hold"] == b["frame"] for a, b in pairwise(plan))


def test_capture_cannot_substitute_a_different_pickup_or_change_loads(movie):
    for key, idx, value in (
        ("states", (1, 0, 1), 0.003),
        ("regions", (0, 22, movie.LITTLE), 0.0),
        ("regions", (0, 20, movie.LITTLE), 0.01),
        ("commands", (1, 22, 22), np.nan),
    ):
        data, meta = make_case(movie)
        data[key][idx] = value
        with pytest.raises(ValueError):
            movie.check(data, meta)
    data, meta = make_case(movie)
    meta["start_tick"] -= 1
    with pytest.raises(ValueError):
        movie.check(data, meta)


def test_cannot_swap_shots_or_slide_contact_readout_over_held_frames(movie):
    pairs, samples = [], []
    for i in range(2):
        data, meta = make_case(movie, bool(i))
        meta["row"] = 41 + i
        samples.append(movie.sample(meta, data, i))
        pairs.append((meta, data))
    plan = list(movie.schedule(samples, 4))
    chapters = [row.copy() for row in plan]
    for row in chapters[:-1]:
        tick = row.get("tick", 22)
        moving = row["kind"] == "motion"
        row["panes"] = []
        for pane in range(2):
            i = row.get("sample", pane)
            step = 3 if moving and pane else row["step"]
            meta, data = pairs[i]
            f = data["regions"][step, tick]
            row["panes"].append(
                dict(
                    row=41 + i,
                    update=step,
                    tick=tick,
                    time_ms=(meta["start_tick"] + tick) * movie.MS,
                    hand_n=float(f.sum()),
                    ring_n=float(f[movie.RING]),
                    little_n=float(f[movie.LITTLE]),
                    mesh_mm=-0.02,
                    collider_mm=-0.01,
                    peak_return_n=meta["history"][step]["peak_return_n"],
                )
            )
    info = dict(
        focus=samples, frames=plan[-1]["frame"] + plan[-1]["hold"], chapters=chapters
    )
    movie.verify_timing(info, pairs, samples, plan)
    first_step = next(c for c in chapters if c["kind"] == "update")
    first_step["panes"].reverse()
    with pytest.raises(ValueError, match="caption"):
        movie.verify_timing(info, pairs, samples, plan)
    first_step["panes"].reverse()
    first_step["hold"] += 1
    with pytest.raises(ValueError, match="frame"):
        movie.verify_timing(info, pairs, samples, plan)
    first_step["hold"] -= 1
    first_step["panes"][0]["little_n"] = 0.0
    with pytest.raises(ValueError, match="caption"):
        movie.verify_timing(info, pairs, samples, plan)
