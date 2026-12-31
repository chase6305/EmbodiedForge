"""Native G1 foot loads for selecting and checking post-release pitch changes.

Only the simulator sees the drive profile, sole sensors or reset offsets.
Every launch uses the complete policy on its own delayed encoder stream.
"""

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
import torch
from g1_ball_trials import actor_lift, deployed_lift
from g1_contact_trials import merge_slots, spec
from g1_support_cases import CORNERS, OFFSETS
from g1_support_sensors import PARTS, effort_ratio
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SOLES, SPEED, scene_xml

START = grip.RECOVERY
END = 343
WINDOW = START - grip.START
SEED = 489342
CHECK_SEED = 8351827
FIELDS = (
    "left_min_n",
    "right_min_n",
    "left_tick",
    "right_tick",
    "left_gap_mm",
    "right_gap_mm",
    "early_left_n",
    "early_right_n",
    "left_peak_n",
    "right_peak_n",
    "max_demand",
    "max_speed",
    "last_hand_tick",
    "left_gap_tick",
    "right_gap_tick",
)


def domains(*, full=False):
    """Train on high arm inertia. Check all corners on another noise stream."""
    return [
        (index, radius)
        for radius in (-1.5, 0.0, 1.5)
        for index, profile in enumerate(CORNERS)
        if full or (profile[4] == 1.01 and profile[5] == 1.025)
    ]


def pad_offsets(index, radius, seed):
    """The four deterministic pad perturbations for this physical profile."""
    rng = np.random.default_rng([index, seed, 1546799])
    return rng.choice([-1.0, 1.0], 4) * 0.04 if radius or seed % 2 else np.zeros(4)


def instrumented(source, index, radius, seed):
    pads = pad_offsets(index, radius, seed)
    return instrumented_profile(source, CORNERS[index], radius, pads)


def instrumented_profile(source, parameters, radius, pads):
    """Apply one drive and pad profile with sole and hand force sensors."""
    profile = spec(parameters)
    dynamics = profile.pop("dynamics")
    root = scene_xml(
        source, form="adaptive", radius=BALL_RADIUS + radius * 0.001, **profile
    )
    sensors = ET.SubElement(root, "sensor")
    for geom in SOLES:
        ET.SubElement(sensors, "contact", data="force", geom1="floor", geom2=geom)
    for geom in SOLES:
        ET.SubElement(sensors, "framepos", objtype="geom", objname=geom)
    for geom in PARTS:
        ET.SubElement(sensors, "contact", data="force", geom1=geom, geom2="ball")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    dynamics.apply(model)
    RubberDynamics(*(1 + pads)).apply(model)
    return model


def cases(index, *, full=False):
    seed = CHECK_SEED if full else SEED
    rng = np.random.default_rng([index, seed, 80314])
    lag = np.repeat([0, 4, 7, 10] if full else [0, 10], len(OFFSETS))
    offsets = np.tile(OFFSETS, (4 if full else 2, 1))
    offsets *= rng.uniform(0.981, 1, offsets.shape)
    # Both lateral signs at long range, then check the near and blended gains.
    x = np.array([3.1991, 3.1991, 2.0, 2.60, 2.90])[: 5 if full else 4]
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0])[: len(x)]
    side = signs[:, None] * np.sign(offsets[:, 1])
    targets = np.column_stack(
        (np.repeat(x, len(lag)), (0.0234 * side * x[:, None]).ravel())
    )
    return offsets, lag, targets


@torch.no_grad()
def lift(source, actor, profile, *, full=False, substeps=1, pickup=None):
    """Expose the same delayed launch inputs to the arm and foot fits."""
    index, radius = profile
    seed = CHECK_SEED if full else SEED
    model = instrumented(source, index, radius, seed)
    offsets, lag, targets = cases(index, full=full)
    initial, base = _initial(model, offsets)
    noise = dict(sigma=0.000225 if full else 0.000203, seed=seed + index * 951)
    if substeps == 1 and pickup is None:
        means, states = actor_lift(model, initial, base, lag, actor, **noise)
    elif substeps in (2, 4) and pickup is not None:
        model.opt.timestep = DT / substeps
        means, states = deployed_lift(
            model, initial, base, lag, pickup, substeps=substeps, **noise
        )
    else:
        raise ValueError("Refined foot trials require the deployed pickup")
    return model, base, offsets, lag, targets, means, states


@torch.no_grad()
def prepare(source, actor, profile, *, full=False, substeps=1, pickup=None):
    model, base, _, _, targets, means, states = lift(
        source, actor, profile, full=full, substeps=substeps, pickup=pickup
    )
    count = len(targets) // len(states)
    obs = torch.from_numpy(np.column_stack((targets, np.tile(means, (count, 1)))))
    issued = actor(obs)
    if substeps == 1:
        gains = actor.stance_factors(obs).numpy()
    else:
        gains = actor.ball_response.substep_amount(obs[:, 2:] - actor.center).numpy()
        issued = issued.float()  # ONNX command port precision.
    commands = np.concatenate(
        (issued.numpy(), np.tile(base[CUP_END:END], (len(obs), 1, 1))), axis=1
    )
    if substeps != 1:
        commands = commands.repeat(substeps, axis=1)
    return model, np.tile(states, (count, 1)), commands, gains


def measure(model, initial, commands, *, substeps=1):
    if substeps not in (1, 2, 4) or model.opt.timestep != DT / substeps:
        raise ValueError("Unexpected foot solver clock")
    path, sensors = rollout.rollout(model, mj.MjData(model), initial, commands)
    n = len(path)
    # Four sole spheres per foot. Force and pose are pre-integration samples.
    end = 3 * len(SOLES)
    loads = sensors[..., :end:3].reshape(n, -1, 2, 4).sum(-1)
    height = sensors[..., end + 2 : 2 * end : 3]
    gap = height - np.array([model.geom(g).size[0] for g in SOLES])
    gap = gap.reshape(n, -1, 2, 4).min(-1) * 1000
    fingers = sensors[..., 2 * end :: 3].sum(-1)
    tick = np.arange(fingers.shape[1]) / substeps + grip.START
    last = np.where(fingers > 1e-6, tick, -1).max(1)
    incoming = np.concatenate([initial[:, None], path[:, :-1]], axis=1)
    demand = effort_ratio(model, incoming, commands).max((1, 2))
    speed = np.max(abs(incoming[:, :, 50:79] / SPEED), axis=(1, 2))
    since = grip.STANCE if substeps == 1 else START
    start = (since - grip.START) * substeps
    after = loads[:, start:]
    separation = gap[:, start:]
    scores = np.column_stack(
        (
            after.min(1),
            after.argmin(1) / substeps + since,
            separation.max(1),
            loads[:, :start].min(1),
            after.max(1),
            demand,
            speed,
            last,
            separation.argmax(1) / substeps + since,
        )
    )
    if not np.isfinite(scores).all() or (last < grip.START).any():
        raise ArithmeticError("Missing launch or nonfinite foot measurements")
    return path, scores


def scan(source, actor, workers, *, full=False, substeps=1, pickup=None):
    def job(profile):
        model, initial, cmd, _ = prepare(
            source, actor, profile, full=full, substeps=substeps, pickup=pickup
        )
        return measure(model, initial, cmd, substeps=substeps)[1]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.stack(list(pool.map(job, domains(full=full))))


def summarize(scores):
    v = scores.reshape(-1, len(FIELDS))
    return dict(
        launches=len(v),
        early_unloaded=int(np.count_nonzero(v[:, 6:8].min(1) <= 0)),
        unloaded=int(np.count_nonzero(v[:, :2].min(1) <= 0)),
        min_n=v[:, :2].min(0).tolist(),
        max_n=v[:, 8:10].max(0).tolist(),
        max_gap_mm=v[:, 4:6].max(0).tolist(),
        max_demand=float(v[:, 10].max()),
        max_speed=float(v[:, 11].max()),
        last_hand_tick=float(v[:, 12].max()),
    )


def select(scores, count=14, shots=7):
    """Mix actual unloading with weak support, open gaps and high effort."""
    if (
        scores.ndim != 3
        or scores.shape[-1] != len(FIELDS)
        or not 1 <= count <= len(scores)
        or not 1 <= shots <= scores.shape[1]
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid stance calibration measurements")
    risks = scores[..., (0, 1, 4, 5, 8, 9, 10, 11)]
    risks[..., :2] *= -1
    order = np.argsort(-risks.max(1), axis=0, kind="stable")
    freq = np.lexsort((scores[..., 0].min(1), -(scores[..., 0] < 9.0).sum(1)))
    schedule = (0, 0, 1, 2, 4, 0, 3, 0, 2, 1, 5, 6, 0, 4, 7)
    selected = {}
    for k in range(count):
        axis = schedule[k % len(schedule)]
        ranking = order[:, axis] if k % 5 else freq
        i = next(int(j) for j in ranking if j not in selected)
        # Equal zero forces can be separated by very different gaps.
        weak = np.lexsort((-scores[i, :, 4:6].max(1), scores[i, :, :2].min(1)))[:3]
        worst = np.argsort(-risks[i], axis=0, kind="stable")
        slots = dict.fromkeys([*weak, *worst.ravel()])
        selected[i] = list(map(int, list(slots)[:shots]))
    return selected


def extend_selection(selected, scores, limit=24):
    """Return to the soles that lost contact or nearly lifted after a fit.

    The first few ticks are fixed by the original policy. A delayed loss of
    force after the first adjustable pitch command can still be corrected.
    """
    if (
        scores.ndim != 3
        or scores.shape[-1] != len(FIELDS)
        or not np.isfinite(scores).all()
        or limit < 1
    ):
        raise ValueError("Invalid recovery measurements or limit")
    force = scores[..., :2]
    gap = scores[..., 4:6]
    eligible = (scores[..., 2:4] > START) & (force < 12.0)
    near = (scores[..., 13:15] > START) & (gap > -0.035)
    rows, slots = np.nonzero((eligible | near).any(2))
    rank = np.lexsort((-gap[rows, slots].max(1), force[rows, slots].min(1) > 0))
    extra = {}
    count = 0
    for k in rank:
        i, j = int(rows[k]), int(slots[k])
        if j not in selected.get(i, ()):
            extra.setdefault(i, []).append(j)
            count += 1
            if count == limit:
                break
    return merge_slots(selected, extra)


def recovery_rank(score):
    """Compare full scans. Never trade a lost contact for a smaller average."""
    return (
        score["early_unloaded"],
        score["unloaded"],
        max(score["max_gap_mm"]),
        -min(score["min_n"]),
    )
