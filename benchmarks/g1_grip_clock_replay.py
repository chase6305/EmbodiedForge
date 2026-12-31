"""Replay matched pickup intervals and verify the incoming fingertip geometry."""

import json
from types import SimpleNamespace

import g1_rise_cases as cases
import numpy as np
from audit_g1_grip_clock import FACTORS, SPAN
from g1_fixed_grip_replay import trial_for
from g1_grip_challenge import profile, reserved
from g1_pickup_slip import verify_contact, visible_gaps
from g1_prepared_support import load_prepared
from g1_support_sensors import TIPS, patch_forces, tip_motion
from mine_g1_grip_clock import read_clock
from render_g1_rise import NAMES

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256


def select(before, after, groups, blocked):
    """Show a recovery, a holdback, and an adverse result when present."""
    if len(groups) != len(before) or before.shape != after.shape:
        raise ValueError("Missing matched pickup cases")
    old, new = (x["fixed_n"] <= THRESHOLD_N for x in (before, after))
    lost, current = (x["interrupted_ms_4"] for x in (before, after))
    reserved = np.array([profile(g) in blocked for g in groups])[:, None]
    used = np.zeros_like(old)
    chosen = []

    def pick(mask, rank, title, stage):
        ok = mask & ~used
        if np.any(ok):
            i, j = map(
                int, np.unravel_index(np.where(ok, rank, -np.inf).argmax(), ok.shape)
            )
            chosen.append((i, j, title, stage))
            used[i, j] = True
            return True
        return False

    # The pictures resolve the finest physics samples. A failure that
    # only exists at 1 ms stays on the other clock's own row in the summary.
    pick(old & ~new & (lost > 0), lost, "同一时段恢复承力", 0)
    pick(~old & new & (current > 0), current, "新出现的低载", 1)
    pick(reserved & (current > 0), current, "保留组的低载", 1)
    if len(chosen) < 3:
        pick(~reserved & (current > 0), current, "仍有短暂低载", 1)
    if len(chosen) < 3:
        pick(reserved, -after["fixed_n_4"], "保留组的最弱指力", 1)
    if not chosen:
        pick(np.ones_like(old), -after["fixed_n_4"], "复查最弱指力", 1)
    return chosen


def match(data, i, j, factor, forces):
    """Require the same six pads and the same 150 ms at the native physics rate."""
    dt = 1000 * DT / factor
    if (
        factor not in FACTORS
        or forces.shape != (SPAN * factor, 2, len(SUPPORT))
        or not np.isfinite(forces).all()
        or np.any(forces < 0)
    ):
        raise ValueError("Missing an integration step from the comparison")
    row = data[i, j]
    weak = forces.min((1, 2))
    lost = np.count_nonzero(weak <= THRESHOLD_N) * dt
    np.testing.assert_allclose(
        weak.min(), row[f"fixed_n_{factor}"], rtol=1e-7, atol=2e-6
    )
    if lost != row[f"interrupted_ms_{factor}"]:
        raise ValueError("Different duration on the fixed clock")
    offset = (row[f"fixed_at_ms_{factor}"] - row["start_tick"] * DT * 1000) / dt
    tick = round(offset)
    if not np.isclose(tick, offset, rtol=0, atol=1e-8):
        raise ValueError("Off-grid limiting time")
    digit = int(row[f"fixed_tip_{factor}"])
    if not 0 <= tick < len(weak) or not 0 <= digit < len(SIDES) * len(SUPPORT):
        raise ValueError("Invalid limiting tick or finger")
    np.testing.assert_allclose(
        forces[tick].ravel()[digit], weak.min(), atol=2e-6, rtol=1e-7
    )
    return weak


def contact(source, weights, tables, groups, blocked, pick, *, g1=None):
    i, slot, title, stage = pick
    group = groups[i]
    trial, name = trial_for(source, weights[0], group)
    row = tables[stage][i, slot]
    hand, finger = divmod(int(row["fixed_tip_4"]), len(SUPPORT))
    lag = int(trial.delay[slot])
    dt = DT * 1000
    start = int(row["start_tick"]) + lag
    focus = round((float(row["fixed_at_ms_4"]) / dt + lag) * 4)
    # Keep 8 ms before the weak step and 22 ms after. The time origin
    # and the image refer to the pre-impulse pose.
    frame_ticks = np.arange(focus - 16, focus + 45)
    readings, records = [], []
    for f in FACTORS:
        ticks = np.arange(start * f, (start + SPAN) * f)
        floor = []
        for stage_index, (m, delays, u, path, raw) in enumerate(
            cases.replay_prepared(source, trial, [slot], weights, factor=f)
        ):
            if int(delays[0]) != lag:
                raise ValueError("Motor delay changed in matched replay")
            if not stage_index:
                continue
            n = patch_forces(raw[0, ticks])[..., TIPS]
            floor.append(match(tables[stage_index - 1], i, slot, f, n))
            if f == 4:
                s = raw[0, frame_ticks]
                v, gap = tip_motion(m, s)
                tips = patch_forces(s)[..., TIPS]
                x = path[0, frame_ticks - 1]
                speed = v[:, hand, finger]
                error = verify_contact(
                    m,
                    x,
                    u[0, frame_ticks // f],
                    hand,
                    finger,
                    tips[:, hand, finger],
                    speed,
                )
                readings.append(
                    (
                        x[:, 1 : m.nq + 1],
                        tips,
                        speed,
                        1000 * gap[:, hand, finger],
                        error,
                    )
                )
        records.append(np.stack(floor))
    poses, tips, velocity, gaps, errors = (
        np.stack(a) for a in zip(*readings, strict=True)
    )
    label = ("左" if hand == 0 else "右") + NAMES[finger]
    c = SimpleNamespace(
        title=title,
        index=i,
        slot=slot,
        name=f"{name} {group['profile']:04d} / {slot:02d}",
        held=profile(group) in blocked,
        side=hand,
        digit=finger,
        finger=label,
        radius=float(m.geom("ball").size[0]),
        lag_ms=lag * dt,
        poses=poses,
        tips=tips,
        velocity=velocity,
        gap_mm=gaps,
        force=tips[:, :, hand, finger],
        focus=int(focus - frame_ticks[0]),
        clock=frame_ticks * (dt / 4),
        start=start * dt,
        native=records,
        focus_stage=stage,
        error=float(errors.max()),
    )
    c.mesh_mm = visible_gaps(c, g1, include_first=True)
    if not np.isfinite(c.mesh_mm[:, c.focus]).all():
        raise ValueError("The contact section is occluded at the selected time")
    return c


def load(initial, anchor, before, after, reserve, *, g1=None):
    """Use each study's clock, with its tail or its unrefined pickup."""
    source = initial / "deploy/court.xml"
    manifest = json.loads((initial / "deploy/manifest.json").read_bytes())
    metadata = json.loads((initial / "train/run.json").read_bytes())
    identity = dict(
        court_sha256=manifest["court_sha256"], pairs_sha256=metadata["pairs_sha256"]
    )
    blocked, challenge = reserved(reserve, identity)
    tables, weights, hashes = [], [], []
    for folder in (before, after):
        run = json.loads((folder / "clock/run.json").read_bytes())
        options = [folder / f for f in ("tail", "updates")]
        choices = [
            p
            for p in options
            if (p / "run.json").is_file()
            and file_sha256(p / "run.json") == run["update_sha256"]
        ]
        if len(choices) != 1:
            raise ValueError("Need exactly the measured pickup weights")
        (original, current), fit = load_prepared(
            choices[0], source, metadata["lift_sha256"]
        )
        if (
            fit["teacher_policy_sha256"] != manifest["policy_sha256"]
            or fit["pairs_sha256"] != identity["pairs_sha256"]
        ):
            raise ValueError("Different teacher or training data")
        groups, data, tag, reference = read_clock(
            folder / "clock", anchor, dict(identity, update_sha256=run["update_sha256"])
        )
        if not tables:
            expected_groups = groups
            expected_tag = reference
            weights.append(original)
        elif groups != expected_groups or reference != expected_tag:
            raise ValueError("Different profiles, slots or reference timing")
        if tables:
            np.testing.assert_array_equal(data["start_tick"], tables[0]["start_tick"])
        tables.append(data)
        weights.append(current)
        hashes.append(tag)
    shots = [
        contact(source, weights, tables, groups, blocked, item, g1=g1)
        for item in select(*tables, groups, blocked)
    ]
    summary = []
    for f in FACTORS:
        a, b = (x[f"interrupted_ms_{f}"] for x in tables)
        summary.append(
            dict(
                step_ms=1000 * DT / f,
                failed=[int((v > 0).sum()) for v in (a, b)],
                maximum_ms=[float(v.max()) for v in (a, b)],
                recovered=int(((a > 0) & (b == 0)).sum()),
                added=int(((a == 0) & (b > 0)).sum()),
            )
        )
    return dict(
        clock_sha256=hashes,
        teacher_policy_sha256=manifest["policy_sha256"],
        reference_sha256=expected_tag,
        reserve_sha256=challenge,
        shots=tables[0].size,
        summary=summary,
    ), shots
