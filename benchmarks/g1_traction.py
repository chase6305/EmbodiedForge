"""Select and measure nominal launches from paired, delayed G1 lifts.

Only the physical simulation reads the seven drive parameters and the
pre-release state. The policy sees the target and measured encoder history.
"""

from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
from g1_contact_trials import NOMINAL, merge_slots
from g1_finger_loads import HANDOFF_FIELDS, guide_signals
from g1_support_cases import CORNERS
from g1_support_sensors import (
    TIPS,
    effort_ratio,
    housing_gap_mm,
    instrumented_profile,
    patch_forces,
    tip_motion,
)
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import PUSH, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES, region
from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT

WINDOW = slice(*(tick - grip.START for tick in PUSH))
FIELDS = (
    "index_n",
    "middle_n",
    "peak_n",
    "effort",
    "entry_mm_s",
    "push_mm",
    "entry_deg",
    "error_mm",
    "guard_mm",
)
RELEASE_FIELDS = (
    *FIELDS,
    "max_push_depth_mm",
    "max_middle_depth_mm",
    *HANDOFF_FIELDS,
    "window_peak_n",
)


def guide_loads(forces):
    """Sum all patches of each guide digit, preserving the whole-hand load."""

    def digit(key):
        parts = [i for i, part in enumerate(PATCHES) if region(part) == region(key)]
        return forces[..., 0, parts].sum(-1)

    return forces[..., 0, :].sum(-1), digit("ring"), digit("little")


def transfer_values(forces, gaps):
    """Inspect the index and middle tip gaps and the last guide load.

    Both inputs are incoming samples. A partial unload is counted as a
    break only if the whole guide hand leaves and then touches again.
    """

    guide = guide_signals(*guide_loads(forces))
    return np.column_stack(
        (
            -1000 * gaps[:, :, 1, :2].min((1, 2)),
            -1000 * gaps[:, :, 1, 1].min(1),
            *(guide[k] for k in HANDOFF_FIELDS),
            forces[:, WINDOW, 1][:, :, TIPS[:2]].max((1, 2)),
        )
    )


def observe(rows):
    import torch

    return torch.from_numpy(np.column_stack((rows["target"], rows["nominal_angles"])))


def measure(model, start, commands, targets, *, release=False):
    """Re-simulate every command, including all 29 ticks of the push."""
    import torch

    from embodiedforge.basketball.launch import crossing, release_state

    states, sensor = rollout.rollout(model, mj.MjData(model), start, commands)
    final = release_state(torch.from_numpy(states[:, :, 1:]))
    actual, apex = crossing(final)

    if not torch.all(apex > RIM_HEIGHT):
        raise ValueError("Missed basket height while calibrating traction")
    down = (2 * GRAVITY * (apex - RIM_HEIGHT)).sqrt().numpy()
    entry = np.rad2deg(np.arctan2(down, np.linalg.norm(final[:, 78:80], axis=1)))
    error = 1000 * np.linalg.norm(actual.numpy() - targets, axis=-1)
    # Force and velocity sensors are both in index, middle order.
    loads = patch_forces(sensor)
    force = loads[:, :, 1, TIPS[:2]]
    velocity, gap = tip_motion(model, sensor)
    speed = 1000 * np.linalg.norm(velocity[:, :, 1, :2], axis=-1)
    push = force[:, WINDOW]
    travel = DT * (speed[:, WINDOW] * (push > THRESHOLD_N)).sum((1, 2))
    approach = (speed[:, :11] * (force[:, :11] > THRESHOLD_N)).max((1, 2))
    before = np.concatenate((start[:, None], states[:, :-1]), axis=1)
    peak = effort_ratio(model, before, commands).max((1, 2))
    guard = housing_gap_mm(model, before, sensor).min((1, 2))
    out = np.column_stack(
        (push.min(1), force.max((1, 2)), peak, approach, travel, entry, error, guard)
    )
    if release:
        out = np.column_stack((out, transfer_values(loads, gap)))
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite launch sensor measurements")
    return out


def probe(source, actors, data, ids, workers, *, release=False):
    """Measure matched policies on exactly the same pre-launch states."""
    import torch

    def job(index):
        rows = data[index]
        model = instrumented_profile(
            source, rows["dynamic"][0], 0.0, np.zeros(4), motion=True
        )
        inputs = observe(rows)
        with torch.inference_mode():
            cmds = np.concatenate([actor(inputs).numpy() for actor in actors])
        x = np.tile(rows["nominal_state"], (len(actors), 1))
        targets = np.tile(rows["target"], (len(actors), 1))
        result = measure(model, x, cmds, targets, release=release)
        return result.reshape(len(actors), len(rows), result.shape[-1])

    if not len(ids) or workers < 1 or not actors:
        raise ValueError("Expected at least one trial, worker and policy")
    # Bound queued models and native thread-local rollout workspaces on
    # full scans. The result order is always the supplied profile order.
    fields = RELEASE_FIELDS if release else FIELDS
    results = np.empty((len(actors), len(ids), data.shape[1], len(fields)))
    block = 128
    for start in range(0, len(ids), block):
        chunk = ids[start : start + block]
        with ThreadPoolExecutor(max_workers=min(len(chunk), workers)) as pool:
            for pos, measurements in enumerate(pool.map(job, chunk), start):
                results[:, pos] = measurements
    return results


def summarize(values):
    fields = RELEASE_FIELDS if values.shape[-1] == len(RELEASE_FIELDS) else FIELDS
    if values.shape[-1] != len(fields):
        raise ValueError("Unexpected launch sensor columns")
    flat = values.reshape(-1, len(fields))
    weak = flat[:, :2].min(axis=1)
    return dict(
        launches=len(flat),
        weak_count=int((weak <= THRESHOLD_N).sum()),
        under_half_n=int((weak <= 0.5).sum()),
        **(
            dict(
                guide_recontacts=int(
                    flat[:, RELEASE_FIELDS.index("guide_recontacts")].sum()
                ),
                under_one_n=int((weak <= 1.0).sum()),
            )
            if fields is RELEASE_FIELDS
            else {}
        ),
        values={
            name: dict(
                mean=float(col.mean()), min=float(col.min()), max=float(col.max())
            )
            for name, col in zip(fields, flat.T, strict=True)
        },
    )


def sample(training, count=512):
    """Reserve six representative anchors and sample only training profiles."""
    if not 6 <= count <= len(training):
        raise ValueError("Invalid training sample size")
    profiles = training[:, 0]["dynamic"]
    chosen = []
    for target in (NOMINAL, *(CORNERS[i] for i in (42, 0, 114, 75, 20))):
        distance = np.square((profiles - target) / np.ptp(CORNERS, axis=0)).sum(1)
        candidate = next(
            i for i in np.argsort(distance, kind="stable") if i not in chosen
        )
        chosen.append(int(candidate))
    order = np.random.default_rng(280194).permutation(len(training))
    return np.array([*chosen, *(i for i in order if i not in chosen)][:count])


def select(ids, readings, profiles, shots):
    """Keep anchor, pressure, joint effort, approach and trajectory examples.

    Rank each metric separately to avoid a scale trade-off between newtons,
    millimetres and radians. Include any newly weak fingertips discovered
    by the preceding pass.
    """
    if (
        readings.ndim != 4
        or readings.shape[1] != len(ids)
        or readings.shape[3] != len(FIELDS)
        or len(np.unique(ids)) != len(ids)
        or not 6 <= profiles <= len(ids)
        or not 1 <= shots <= readings.shape[2]
        or not np.isfinite(readings).all()
    ):
        raise ValueError("Invalid training sample or pulse batch")
    low, high = readings.min(0), readings.max(0)
    last = readings[-1]
    risk = np.stack(
        (
            -last[..., 0],
            -last[..., 1],
            high[..., 3],
            high[..., 2],
            high[..., 4],
            high[..., 5],
            -low[..., 6],
            high[..., 7],
            -low[..., :2].min(2),
        )
    )
    priority = risk.max(2)
    for j in (0, 1, 8):
        priority[j] += 0.025 * np.maximum(0.0, 3.0 + risk[j]).sum(1)
    order = np.argsort(-priority, axis=1, kind="stable")
    selected = list(range(6))
    for j in range(profiles - len(selected)):
        axis = (0, 1, 2, 0, 1, 3, 8, 4, 0, 2, 1, 5, 6, 8, 7, 2)[j % 16]
        selected.append(next(int(i) for i in order[axis] if i not in selected))
    slots = {}
    for i in selected:
        worst = np.argsort(-risk[:, i], axis=1, kind="stable")
        ranked = dict.fromkeys([*worst[:, 0], *worst[:4, 1:].T.ravel()])
        slots[int(ids[i])] = list(map(int, list(ranked)[:shots]))
    return slots


def select_preload(training, readings, profiles=46, shots=8):
    """Mine both fingertips across all training lifts after aim calibration.

    Most first-tick misses occur at the index. Reserve slots for weak
    middle fingers too, then include repeated misses and high effort,
    pressure, velocity and free-flight errors. All indices are local to
    the supplied training partition.
    """
    if (
        readings.shape != (*training.shape, len(FIELDS))
        or training.ndim != 2
        or not 6 <= profiles <= len(training)
        or not 1 <= shots <= training.shape[1]
        or not np.isfinite(readings).all()
    ):
        raise ValueError("Invalid preload measurements or batch size")
    weak = readings[..., :2].min(2)
    chosen = list(map(int, sample(training, 6)))
    for i in np.argsort(readings[:, :, 1].min(1), kind="stable")[:7]:
        if len(chosen) == profiles:
            break
        if i not in chosen:
            chosen.append(int(i))
    by_deficit = np.lexsort((weak.min(1), -(weak < 1.0).sum(1), -(weak < 0.5).sum(1)))
    for i in by_deficit:
        if len(chosen) >= profiles - min(13, profiles // 3):
            break
        if i not in chosen:
            chosen.append(int(i))
    # Maximize each cost separately to retain extreme cases even if the
    # joint distribution of force and motion changes after calibration.
    risk = readings[..., (0, 1, 2, 3, 4, 5, 7, 6)]
    risk[..., (0, 1, 7)] *= -1
    worst = np.argsort(-risk.max(1), axis=0, kind="stable")
    schedule = (3, 2, 4, 3, 2, 0, 1, 6, 7, 5, 2, 3)
    for k in range(profiles - len(chosen)):
        axis = schedule[k % len(schedule)]
        chosen.append(next(int(i) for i in worst[:, axis] if i not in chosen))
    selected = {}
    for i in chosen:
        order = np.argsort(-risk[i], axis=0, kind="stable")
        lowest = np.argsort(weak[i], kind="stable")[: min(3, shots // 2)]
        special = [j for j in lowest if weak[i, j] < 1.15]
        ranked = dict.fromkeys([*special, *order.ravel()])
        selected[i] = list(map(int, list(ranked)[:shots]))
    return selected


def extend_preload(previous, current, readings, limit):
    """Retain prior hard cases and include newly marginal resets.

    Bound the number of additional profiles and slots before building any
    tangent models. Select in force order, reduce in training index order.
    """
    if (
        readings.ndim != 3
        or readings.shape[-1] != len(FIELDS)
        or not np.isfinite(readings).all()
        or limit < 1
    ):
        raise ValueError("Invalid pressure measurements or profile limit")
    selected = merge_slots(previous, current)
    minimum = readings[..., :2].min(-1)
    profiles, slots = np.nonzero(minimum <= 0.85)
    rank = np.argsort(minimum[profiles, slots], kind="stable")
    extra = []
    additions = set()
    for k in rank:
        i, j = int(profiles[k]), int(slots[k])
        if i in selected:
            if j in selected[i]:
                continue
        elif i not in additions:
            if len(additions) == limit:
                continue
            additions.add(i)
        extra.append((i, j))
        if len(extra) >= 2 * limit:
            break
    for i, j in sorted(extra):
        selected.setdefault(i, []).append(j)
    return selected


def improves_preload(before, after):
    """Gate an APG proposal on the whole training partition.

    Compare the weakest pair first, then the sub-newton tail. Once both
    thresholds are clear, allow lower sliding without sacrificing contact.
    The data partition and the number of rollouts must stay unchanged.
    """
    if before["launches"] != after["launches"] or after["launches"] < 1:
        raise ValueError("Compare the same preload training launches")
    observed = after["values"]
    if observed["guard_mm"]["min"] <= 0 or observed["effort"]["max"] >= 1:
        return False

    def rank(x):
        v = x["values"]
        floor = min(v[k]["min"] for k in ("middle_n", "index_n"))
        return (
            x["weak_count"],
            x["under_half_n"],
            -min(floor, 0.5),
            v["push_mm"]["mean"],
            v["peak_n"]["max"],
        )

    return rank(after) < rank(before)


def improves_soft_release(before, after, *, balanced=False):
    """Reject improved compression at the cost of interrupted guide or push."""
    if not before["launches"] or before["launches"] != after["launches"]:
        raise ValueError("Compare the same capsule training launches")
    a, b = before["values"], after["values"]
    if balanced and (
        after["guide_recontacts"] or b["push_mm"]["mean"] >= a["push_mm"]["mean"]
    ):
        return False
    return (
        b["guard_mm"]["min"] > 0
        and b["effort"]["max"] < 1
        and not after["weak_count"]
        and all(
            after[k] <= before[k]
            for k in ("under_half_n", "under_one_n", "guide_recontacts")
        )
        and all(
            b[k]["max"] < a[k]["max"]
            for k in ("max_push_depth_mm", "peak_guide_little_n")
        )
        and all(
            b[k]["mean"] < a[k]["mean"]
            for k in ("guide_little_impulse_mns", "guide_little_only_ms")
        )
    )


def select_soft_release(ids, readings, profiles=24, shots=8):
    """Balance the six anchor profiles with the extremes in training only."""
    if (
        readings.ndim != 3
        or readings.shape[0] != len(ids)
        or readings.shape[2] != len(RELEASE_FIELDS)
        or len(np.unique(ids)) != len(ids)
        or not 6 <= profiles <= len(ids)
        or not 1 <= shots <= readings.shape[1]
        or not np.isfinite(readings).all()
    ):
        raise ValueError("Invalid soft release readings or training sample")
    z = dict(zip(RELEASE_FIELDS, np.moveaxis(readings, -1, 0), strict=True))
    risk = np.stack(
        (
            -np.minimum(z["index_n"], z["middle_n"]),
            z["max_push_depth_mm"],
            z["peak_guide_little_n"],
            z["window_peak_n"],
            z["guide_little_impulse_mns"],
            z["effort"],
            z["push_mm"],
            z["max_middle_depth_mm"],
            z["peak_guide_ring_n"],
            z["guide_little_only_ms"],
            z["error_mm"],
            -z["entry_deg"],
            -z["early_guide_min_n"],
        )
    )
    order = np.argsort(-risk.max(2), axis=1, kind="stable")
    picked = list(range(6))
    priorities = (0, 1, 2, 0, 1, 3, 5, 4, 6, 8, 0, 1, 11, 7, 12, 9, 10)
    for j in range(profiles - 6):
        ranking = order[priorities[j % len(priorities)]]
        picked.append(next(int(i) for i in ranking if i not in picked))
    result = {}
    for i in picked:
        ranking = np.argsort(-risk[:, i], axis=1, kind="stable")
        result[int(ids[i])] = list(dict.fromkeys(map(int, ranking.T.ravel())))[:shots]
    return result


def select_balanced_release(training, readings, profiles=74, shots=5):
    """Rank every training profile and keep weak slots within selected lifts.

    A first pass typically leaves very few losses of contact. A sample of
    192 profiles can miss them entirely. Preserve the original six anchors
    and select recontacts before filling the low-force and high-load sets.
    """
    if (
        training.ndim != 2
        or readings.shape != (*training.shape, len(RELEASE_FIELDS))
        or not 6 <= profiles <= len(training)
        or not 1 <= shots <= training.shape[1]
        or not np.isfinite(readings).all()
    ):
        raise ValueError("Expected a full, finite scan of the training partition")
    z = dict(zip(RELEASE_FIELDS, np.moveaxis(readings, -1, 0), strict=True))
    floor = np.minimum(z["index_n"], z["middle_n"])
    returns = z["guide_recontacts"] > 0
    # Rank each physical quantity separately, preserving units and ties.
    risks = (
        -z["index_n"],
        -z["middle_n"],
        z["peak_n"],
        z["max_push_depth_mm"],
        z["peak_guide_little_n"],
        -z["guide_little_impulse_mns"],
        z["push_mm"],
        z["guide_little_only_ms"],
        z["effort"],
        -z["entry_deg"],
        z["guide_little_impulse_mns"],
        -z["early_guide_min_n"],
        z["peak_guide_ring_n"],
        z["entry_mm_s"],
        z["error_mm"],
    )
    selected = sample(training, 6).tolist()
    n_low = round(0.7 * profiles)
    for i in (
        *np.flatnonzero(returns.any(1)),
        *np.argsort(floor.min(1), kind="stable")[:n_low],
    ):
        if len(selected) == profiles:
            break
        if i not in selected:
            selected.append(int(i))
    priorities = (
        3,
        4,
        2,
        5,
        9,
        6,
        7,
        2,
        4,
        8,
        10,
        12,
        11,
        3,
        5,
        13,
        14,
        3,
        4,
        0,
        1,
        10,
    )
    order = [np.argsort(-r.max(1), kind="stable") for r in risks]
    for j in range(profiles - len(selected)):
        rank = order[priorities[j % len(priorities)]]
        selected.append(next(int(i) for i in rank if i not in selected))
    result = {}
    for i in selected:
        ranked = np.argsort(-np.stack([r[i] for r in risks]), axis=1, kind="stable")
        critical = [*np.flatnonzero(returns[i]), *np.flatnonzero(floor[i] < 1.49)]
        ordered = dict.fromkeys(map(int, [*critical, *ranked.T.ravel()]))
        result[i] = list(ordered)[:shots]
    return result


def release_cases(values, first, *, impulse_only=False):
    """Choose paired nominal examples after fitting, including adverse changes."""
    if (
        values.ndim != 4
        or values.shape[0] != 3
        or not values.size
        or values.shape[-1] != len(RELEASE_FIELDS)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected three matched sets of release measurements")
    before, _, after = values

    def col(a, key):
        return a[..., RELEASE_FIELDS.index(key)]

    peak = "peak_guide_little_n"
    solo = "guide_little_only_ms"
    impulse = "guide_little_impulse_mns"
    late = "guide_recontacts"
    examples = {}

    def pick(case, score):
        i, j = np.unravel_index(np.argmax(score), score.shape)
        examples[case] = dict(profile=int(i + first), slot=int(j))

    pick("highest", col(before, peak))
    pick("typical", -np.abs(col(before, impulse) - np.median(col(before, impulse))))
    pick("longest", col(after, solo))
    change = col(after, impulse) - col(before, impulse)
    duration = col(after, solo) - col(before, solo)
    if impulse_only or change.max() > 0:
        pick("adverse", change)
    elif duration.max() > 0:
        # The worst impulse change can be a tie between two unloaded
        # fingers. Show when the little finger bore the load longer.
        pick("longer", np.where(duration == duration.max(), col(after, peak), -1))
    elif (col(after, peak) > col(before, peak)).any():
        pick("rise", col(after, peak) - col(before, peak))
    if np.any(col(after, late)):
        pick("return", col(after, late))
    elif np.any(col(before, late)):
        pick("removed", col(before, late))
    pick("deepest", col(before, "max_push_depth_mm"))
    pick("remaining", col(after, "max_push_depth_mm"))
    return examples
