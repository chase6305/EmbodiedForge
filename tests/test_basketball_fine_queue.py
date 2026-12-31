"""Causal loss handling on the G1 controller's fixed 2 ms motor clock."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def feed(method, values):
    from audit_g1_fine_queue import TargetQueue

    transport = TargetQueue(method)
    return np.array(
        [transport.push(None if x is None else np.full(29, x)) for x in values]
    )


@pytest.mark.parametrize("method", ("hold", "linear"))
def test_no_loss_matches_the_plain_three_tick_delay_without_aliases(method):
    from audit_g1_fine_queue import TargetQueue

    transport = TargetQueue(method)
    a = np.arange(29, dtype=float)
    output = transport.push(a)
    a[:] = -80
    output[:] = 12
    for _ in range(3):
        np.testing.assert_array_equal(transport.push(a), np.arange(29))
    np.testing.assert_array_equal(transport.push(a), a)
    np.testing.assert_array_equal(
        feed(method, list(range(8)))[:, 0], [0, 0, 0, 0, 1, 2, 3, 4]
    )


@pytest.mark.parametrize("gaps", ([2], [2, 3]))
def test_buffered_interpolation_recovers_linear_motion_but_holding_waits(gaps):
    values = [None if i in gaps else -2 * i + 1 for i in range(9)]
    truth = feed("hold", [-2 * i + 1 for i in range(9)])
    np.testing.assert_array_equal(feed("linear", values), truth)
    truth[np.array(gaps) + 3] = truth[4]
    np.testing.assert_array_equal(feed("hold", values), truth)


def test_buffered_interpolation_ignores_the_message_from_the_current_tick():
    # Three preceding losses. No anchor was in the queue *before* tick 5.
    for now in [73, -20]:
        step = feed("linear", [0, 4, None, None, None, now])
        assert step[-1, 0] == 4


def test_invalid_inputs_do_not_advance_the_motor_queue():
    from audit_g1_fine_queue import TargetQueue

    with pytest.raises(ValueError, match="Unknown"):
        TargetQueue("ahead")
    q = TargetQueue("linear")
    with pytest.raises(ValueError, match="first pose"):
        q.push(None)
    q.push(np.ones(29))
    for cmd in (np.full(29, np.nan), np.zeros((1, 29)), np.zeros(28)):
        with pytest.raises(ValueError, match="finite"):
            q.push(cmd)
    for _ in range(3):
        np.testing.assert_array_equal(q.push(np.zeros(29)), np.ones(29))


def test_loss_removes_targets_but_still_updates_the_encoder_controller():
    from audit_g1_fine_queue import QueuedControl

    ticks = []

    def step(k, camera, joints):
        ticks.append((k, camera, joints))
        return np.full(29, 123 if k in (2, 3) else k)

    control = QueuedControl(
        SimpleNamespace(step=step, finished=True), "linear", range(2, 4)
    )
    values = [control.step(i, None, -i)[0] for i in range(8)]
    assert control.finished
    assert ticks == [(i, None, -i) for i in range(8)]
    np.testing.assert_array_equal(values, [0, 0, 0, 0, 1, 2, 3, 4])


def test_pairing_requires_one_result_per_method_on_the_same_trial():
    from audit_g1_fine_queue import paired

    first = dict(spot="centre", factor=4, start=88, length=1, method="hold")
    second = dict(first, method="linear")
    for invalid in (
        dict(second, factor=2),
        dict(second, length=2),
        dict(second, start=87),
        first,
    ):
        with pytest.raises(ValueError, match="Unmatched"):
            paired([first, invalid])
    with pytest.raises(ValueError, match="unique"):
        paired([first, second, first, second])


def sample(**overrides):
    return {
        **dict(
            spot="L",
            factor=2,
            length=2,
            start=252,
            method="hold",
            radial_mm=1.8,
            demand=0.97,
            speed=0.81,
            slip_mm=11.2,
            foot_n=64.0,
            six_n=2.7,
            pair_n=0.99,
            guard_n=0,
            made=True,
            swish=True,
            cleared=True,
            rim=False,
            guide=False,
            collision=False,
        ),
        **overrides,
    }


def test_failed_free_flight_keeps_count_and_does_not_imply_zero_error():
    from audit_g1_fine_queue import summarize

    trial = sample(
        radial_mm=None, demand=1, swish=False, made=False, cleared=False, six_n=0.1
    )
    result = summarize([trial])
    assert result["free_crossings"] == 0
    assert result["mean_error_mm"] is result["max_error_mm"] is None
    both = summarize([trial, sample()])
    assert both["shots"] == 2
    assert both["made"] == both["free_crossings"] == 1
    assert both["saturated"] == both["weak_six"] == 1
    assert both["mean_error_mm"] == both["max_error_mm"] == 1.8


@pytest.mark.parametrize("factor", (2, 4))
def test_late_net_exit_uses_the_last_contact_and_preserves_original_result(factor):
    pytest.importorskip("PIL")
    import render_g1_fine_queue as film

    shot = dict(
        net=dict(first_contact_s=1.47, last_contact_s=1.881, cleared_below_net=False)
    )
    stop = film.STEPS * factor
    states = np.zeros(((film.STEPS + film.TAIL) * factor + 1, 43))
    threshold = film.KNOTS[-1, 2] - film.court.BALL_RADIUS
    states[:, 38] = threshold
    states[stop + factor, 38] -= 0.1
    states[stop + 3 * factor :, 38] -= 0.3
    # In the extension, the ball dips below the edge, touches the net once
    # more on that same step, then exits for good after 6 ms.
    trace = SimpleNamespace(states=states, first=factor, last=factor)
    result = film.beyond(shot, trace, factor)
    assert not result["initial_clear"]
    assert result["first_net_s"] == 1.47
    assert result["last_net_s"] == pytest.approx(1.902)
    assert result["exit_s"] == pytest.approx(1.906)
    assert shot["net"]["last_contact_s"] == 1.881
    trace.first = trace.last = None
    shot["net"].update(first_contact_s=None, last_contact_s=None)
    assert film.beyond(shot, trace, factor)["exit_s"] is None


def test_queue_film_replays_both_extrema_once_on_their_own_clocks():
    pytest.importorskip("PIL")
    import render_g1_fine_queue as film

    trials = [
        sample(factor=f, method=m, radial_mm=error)
        for f, values in [(2, (5, 2)), (4, (4, 3))]
        for m, error in zip(film.queue.METHODS, values, strict=True)
    ]
    trials.extend(dict(row, length=1, radial_mm=99) for row in trials[:2])
    groups = film.extremes(trials)
    assert list(groups.values()) == [["hold"], ["linear"]]
    chapters, count = film.chapters(
        [
            dict(case=k, source=names, pair=[q for q in trials if film.key(q) == k])
            for k, names in groups.items()
        ]
    )
    assert count == chapters[-1]["stop"]
    assert [c["clock"] for c in chapters] == [1] * 3 + [0.5] * 3
    for ch in chapters:
        times = [t for t, repeat in ch["frames"] for _ in range(repeat)]
        assert len(times) == ch["stop"] - ch["first"]
        if ch["mode"] == "release":
            assert ch["loss_ms"] == 2 * (252 + 3)
            assert times[ch["focus"] - ch["first"]] == ch["loss_ms"] + 2
    trials[1]["radial_mm"] = None
    assert list(film.extremes(trials).values()) == [["hold", "linear"]]
