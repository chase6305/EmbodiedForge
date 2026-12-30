"""Differentiate the 84 native release steps through the new finger surfaces.

Use a single calibrated pulse basis. Each physics profile owns its own
MuJoCo world. The shots in a profile run sequentially in that world.
Project only the local motor derivatives through contact. The remaining
chain rule, from pulse amplitudes to policy parameters, is a small
outer product over aim and sensed pressure features.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy

import numpy as np
import torch
from g1_contact_loss import NormalEquations, contact_results
from g1_entry_cases import groups
from g1_entry_loss import Entry, aperture
from g1_near_wrist import basis
from g1_pressure_loss import index_handoff_loss
from g1_substep_release import JOINTS, check_gradient, commands, free_flight

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.finger_loads import PAIR, PUSH, THRESHOLD_N
from embodiedforge.basketball.scene import DT, GRAVITY, SPEED

AIM = (0, 1, 6, 7)
RIDGE = 1.0e8
HAND_WEIGHT = 0.0035
AIM_MM = 0.77
MAX_PULSE_RAD = 0.035
PROFILE_COUNT = 64
UPDATES = 6


class Distal(Entry):
    """Evaluate the native contact program, including tangential pad motion."""

    def __init__(self, source, actor, rows, programs):
        self.factor = 1
        self.gate = np.ones(len(rows))
        self.rows = rows
        self.commands = commands(actor, rows)
        self.sim = LaunchAdjoint(self.make_model(source, rows, 1))
        self.tangent = ContactTangent(
            self.sim, compact=True, programs=programs, friction=True
        )

    def single(self, i):
        w = copy(self)
        w.rows = self.rows[i : i + 1]
        w.commands = self.commands[i : i + 1]
        w.features = self.features[i]
        return w

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        states = trace.states
        if abs(np.diff(states[-3:, 78:81], axis=0) + [0, 0, GRAVITY * DT]).max() > 1e-7:
            raise UnsupportedContact("Late contact in release")
        lim = model.actuator_forcerange[:, 1]
        kp = model.actuator_gainprm[:, 0] / lim
        kd = model.actuator_biasprm[:, 2] / lim
        effort = (trace.steps[:, 84:113] - states[:-1, 7:36]) * kp + states[
            :-1, 49:78
        ] * kd
        de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kd[:, None]
        for level, sd in ((0.922, 0.0015), (0.956, 0.00029), (0.977, 0.000072)):
            loss.cap(effort, level, sd, de)
        loss.cap(states[:, 49:78] / SPEED, 0.89, 0.0014, dx[:, 49:78] / SPEED[:, None])
        xy, dxy, apex, da = free_flight(states[-1], dx[-1], DT)
        delta = xy - row["target"]
        v, dv = states[-1, 78:80], dx[-1, 78:80]
        gap, gx, gh, gv = aperture(delta, v, apex)
        gap -= row["shift"][0] * 0.001
        dg = gx @ dxy + gh[:, None] * da + gv @ dv
        loss.add(delta, 0.001 * AIM_MM, dxy)
        loss.add(delta[1:], 0.00044, dxy[1:])
        for threshold, width in ((0.009, 0.00046), (0.003, 0.000055)):
            loss.add(threshold - gap, width, -dg, positive=True)
        loss.add(v - row["horizontal_velocity"], 0.027, dv)
        loss.add(np.array([apex - row["apex_m"]]), 0.014, da[None])
        loss.add(contact.region_n - 32, 0.28, tangent.region_n, positive=True)
        loss.add(
            0.00085 - contact.housing_m, 0.000060, -tangent.housing_m, positive=True
        )
        loss.add(14 - contact.foot_n, 0.41, -tangent.foot_n, positive=True)
        target = np.s_[PUSH[0] - grip.START : PUSH[1] - grip.START, 1, :2]
        f = contact.tip_normal_n[target]
        df = tangent.tip_normal_n[target]
        loss.add(3.0 - f, 0.098, -df, positive=True)
        loss.add(1.8 - f, 0.015, -df, positive=True)
        gap_tip = contact.tips_m[target[0], 1][:, PAIR]
        dgap = tangent.tips_m[target[0], 1][:, PAIR]
        loss.add(gap_tip + 0.00014, 0.000024, dgap, positive=True)
        loss.add(-gap_tip - 0.001145, 0.000025, -dgap, positive=True)
        hand = NormalEquations(du.shape[-1])
        info = index_handoff_loss(hand, contact, tangent, revision=3)
        loss.loss += HAND_WEIGHT * hand.loss
        loss.gradient += HAND_WEIGHT * hand.gradient
        loss.gram += HAND_WEIGHT * hand.gram
        return (
            1000 * np.linalg.norm(delta),
            np.abs(effort).max(),
            1000 * gap.min(),
            f.min(),
            f.max(),
            -1000 * gap_tip.min(),
            info["min_handoff_lead_ms"],
            info["max_handoff_speed_mm_s"],
            info["max_push_pad_path_mm"],
        )


@torch.no_grad()
def features(actor, obs):
    r = actor.ball_response
    target = obs[:, :2]
    offs = obs[:, 2:] - actor.center
    mm = r.observe(offs)[1]
    d, y = actor.aim_coordinates(actor.corrected_aim(obs))
    f = torch.cat([d, d * d, y, y * d, r.pressure_features(offs, mm, target)], dim=1)
    return f.detach().numpy()


@torch.no_grad()
def fold(actor, table):
    """Distribute the learned right-arm residual between the two existing banks."""
    r = actor.ball_response
    if (
        table.shape != (len(AIM) + len(r.arm), actor.pulses.shape[1] * len(JOINTS))
        or not np.isfinite(table).all()
    ):
        raise ValueError("Different pressure features or invalid motor pulse")
    w = np.zeros((len(table), actor.pulses.shape[1], 17))
    w[:, :, np.array(JOINTS) - 12] = table.reshape(len(w), -1, len(JOINTS))
    for i, j in enumerate(AIM):
        actor.direction[j].add_(torch.from_numpy((w[i] / actor.scale.numpy()).ravel()))
    r.arm.add_(torch.from_numpy(w[len(AIM) :].reshape(tuple(r.arm.shape))))


def prepare(source, teacher, actor, rows):
    programs = ContactPrograms()
    worlds = []
    for selected in groups(rows):
        a = rows[selected]
        w = Distal(source, teacher, a, programs)
        obs = torch.from_numpy(np.column_stack((a["target"], a["angles"])))
        w.features = features(actor, obs)
        # Export uses integer centering followed by float32. Use native graph
        # calls for the dynamics and check the same bound as deploy._convert.
        np.testing.assert_allclose(w.commands, actor(obs).numpy(), atol=2e-5, rtol=0)
        worlds.append([w.single(j) for j in range(len(a))])
    return worlds


def metrics(total, values, peak):
    e, d, g, f, h, z, t, v, p = np.array(values).T
    return dict(
        count=len(values),
        loss=total.loss / len(values),
        mean_mm=e.mean(),
        max_mm=e.max(),
        max_demand=d.max(),
        min_aperture_mm=g.min(),
        min_pair=f.min(),
        peak_pair=h.max(),
        peak_mm=z.max(),
        lead_ms=t.mean(),
        peak_speed_mm_s=v.max(),
        peak_path_mm=p.max(),
        peak_wave_rad=peak,
    )


def assess(pool, worlds, B, params, *, linearize):
    shape = params.shape
    size = params.size if linearize else 0
    total = NormalEquations(size)

    def run(group):
        out = []
        for w in group:
            x = w.features
            wave = B @ (x @ params)
            energy, values = w.evaluate(wave, B, linearize=linearize)
            out.append((x, energy, values[0], abs(wave).max()))
        return out

    if linearize:
        gram = total.gram.reshape(*shape, *shape)
        grad = total.gradient.reshape(*shape)
    values = []
    peak = 0.0
    for part in contact_results(pool, run, worlds):
        for x, energy, stat, amplitude in part:
            total.loss += energy.loss
            if linearize:
                grad += x[:, None] * energy.gradient
                gram += np.einsum("i,k,jl->ijkl", x, x, energy.gram)
            peak = max(peak, amplitude)
            values.append(stat)
    total.loss += RIDGE * float((params**2).sum())
    if linearize:
        total.gram.flat[:: size + 1] += RIDGE
        total.gradient += RIDGE * params.ravel()
    if not np.isfinite(total.loss):
        raise ArithmeticError("Bad objective")
    return total, metrics(total, values, float(peak))


def _optimize(pool, worlds, actor, model):
    B = basis(actor)
    size = (len(worlds[0][0].features), B.shape[-1])
    params = np.zeros(size)
    history = []
    sequence = [params.copy()]
    check = worlds[0][0]
    rng = np.random.default_rng(29854312)
    checks = [
        check_gradient(
            check, B @ (check.features @ params), B @ rng.normal(size=size[-1])
        )
    ]
    print("Gradient", checks[-1]["relative_error"], flush=True)
    for i in range(UPDATES):
        old, measured = assess(pool, worlds, B, params, linearize=True)
        if i == 0:
            history.append(dict(update=i, **measured))
            print(history[-1], flush=True)
        delta = -np.linalg.solve(old.gram, old.gradient).reshape(size)
        for alpha in (1.0, 0.65, 0.35, 0.18, 0.085, 0.04, 0.02, 0.009, 0.004):
            nxt = params + alpha * delta
            proposed = deepcopy(actor)
            fold(proposed, nxt)
            margin = proposed.command_margin(model)["min_margin_rad"]
            if margin < 0.008:
                continue
            try:
                loss, m = assess(pool, worlds, B, nxt, linearize=False)
            except UnsupportedContact:
                continue
            if (
                loss.loss < old.loss
                and m["peak_wave_rad"] < MAX_PULSE_RAD
                and m["max_demand"] < 1
                and m["min_pair"] > THRESHOLD_N
            ):
                params = nxt
                history.append(dict(update=i + 1, alpha=alpha, margin_rad=margin, **m))
                print(history[-1], flush=True)
                sequence.append(params.copy())
                break
        else:
            break
    checks.append(
        check_gradient(
            check, B @ (check.features @ params), B @ rng.normal(size=size[-1])
        )
    )
    print("Gradient", checks[-1]["relative_error"], flush=True)
    if len(history) < 2:
        raise ArithmeticError("No safe APG step")
    return np.stack(sequence), history, checks


def select(data, count=PROFILE_COUNT):
    """Choose whole training profiles, then hard contacts and random anchors."""
    if not 1 <= count <= len(data) or data.ndim != 2 or data.shape[1] < 5:
        raise ValueError("Invalid training profiles")
    rng = np.random.default_rng(312987)
    idx = rng.permutation(len(data))[:count]
    choices = []
    for i in idx:
        v = data["metrics"][i]
        k = list(
            dict.fromkeys(
                [
                    v["swept_mm"].argmin(),
                    v["max_demand"].argmax(),
                    v["min_pair_n"].argmin(),
                    *rng.permutation(len(v)),
                ]
            )
        )[:5]
        choices.extend((int(i), int(j)) for j in k)
    return choices


@torch.no_grad()
def fit(source, teacher, actor, samples, workers):
    if workers < 1:
        raise ValueError("Need positive workers")
    ids = select(samples)
    batch = np.array([samples["launch"][k] for k in ids])
    worlds = prepare(source, teacher, actor, batch)
    model = teacher.model()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sequence, history, checks = _optimize(pool, worlds, actor, model)
    obs = torch.from_numpy(np.column_stack((batch["target"], batch["angles"])))
    adj = deepcopy(actor)
    fold(adj, sequence[-1])
    np.testing.assert_allclose(
        (adj(obs) - actor(obs)).numpy(),
        np.einsum("sk,ijk->sij", features(actor, obs) @ sequence[-1], basis(actor)),
        atol=2e-14,
        rtol=0,
    )
    return (
        adj,
        sequence,
        dict(
            history=history,
            checks=checks,
            ids=ids,
            ridge=RIDGE,
            hand_weight=HAND_WEIGHT,
            aim_mm=AIM_MM,
            max_pulse_rad=MAX_PULSE_RAD,
        ),
    )
