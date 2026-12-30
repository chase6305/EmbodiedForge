"""Full-batch pathwise policy gradients through the multi-contact launch."""

import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..runtime.artifacts import write_json
from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import overhead, support
from .adjoint import LaunchAdjoint, UnsupportedContact
from .effort import FOLLOW, EffortStage, curriculum, derating, stabilization
from .effort import penalty as effort_penalty
from .launch import backspin, crossing, launch, release_state, separation
from .motion import WINDOW, command_window, contract
from .policy import checkpoint, checkpoint_form, make_policy, prefix, read_policy
from .scene import MULTI_FINGER, SPEED


@dataclass(frozen=True)
class Schedule:
    aim: int = 55
    feedback: int = 70
    robust: int = 80
    widen_grip: bool = False
    reserve: bool = False
    stabilize: bool = False
    derate: bool = False
    stance: int = 0
    share_load: bool = False
    release: int = 0
    residual: int = 0
    residual_profiles: int | None = None
    guide: int = 0
    near_stance: int = 0
    wrist: int = 0
    arm_effort: int = 0

    @classmethod
    def for_form(cls, form, **options):
        defaults = {
            "overhead": {"aim": 18, "feedback": 12, "robust": 16},
            "cupped": {"aim": 14, "feedback": 6, "robust": 4},
            "adaptive": {"aim": 21, "feedback": 3, "robust": 2},
        }.get(form, {})
        defaults.update({k: v for k, v in options.items() if v is not None})
        return cls(**defaults)

    def __post_init__(self):
        if self.residual_profiles is not None and (
            type(self.residual_profiles) is not int
            or self.residual_profiles < 2
            or not self.residual
        ):
            raise ValueError(
                "Use --residual-epochs and at least two --residual-profiles"
            )
        counts = (
            self.aim,
            self.feedback,
            self.robust,
            self.stance,
            self.release,
            self.residual,
            self.guide,
            self.near_stance,
            self.wrist,
            self.arm_effort,
        )
        if (
            any(type(n) is not int or n < 0 for n in counts)
            or type(self.widen_grip) is not bool
            or type(self.reserve) is not bool
            or type(self.stabilize) is not bool
            or type(self.derate) is not bool
            or type(self.share_load) is not bool
            or not (
                any(counts)
                or self.widen_grip
                or self.reserve
                or self.stabilize
                or self.derate
                or self.share_load
            )
        ):
            raise ValueError(
                "Use nonnegative update counts with at least one active stage"
            )


@dataclass
class Batch:
    simulator: LaunchAdjoint
    initial: torch.Tensor
    inputs: torch.Tensor


def _samples(stage, friction):
    """Deterministic training grid. Held-out court locations are scored separately."""
    if stage == "aim":
        return [
            (x, y, 0.0) for x in np.linspace(2.0, 3.2, 7) for y in (-0.08, 0.0, 0.08)
        ]
    ranges = np.linspace(2.0, 3.2, 5)
    offsets = (-0.003, -0.0015, 0.0015, 0.003)
    if stage == "feedback":
        return [(x, y, d) for x in ranges for y in (-0.07, 0.07) for d in offsets]
    rows = []
    for i, x in enumerate(ranges):
        for j, d in enumerate((-0.003, -0.0015, 0.0, 0.0015, 0.003)):
            y = 0.07 * (-1) ** (i + j)
            rows.append((x, y, d))
            if j % 2 == 0:
                rows.append((x, -y, d))
            if friction == 0.9 and j % 2 == 0:
                rows.append((x, 0.0, d))
    return rows


def _batch(sim, stage, friction):
    return _prepare(sim, _samples(stage, friction))


def _prepare(sim, samples):
    rows = np.array(samples)
    offset = np.zeros((len(rows), 3))
    offset[:, : rows.shape[1] - 2] = rows[:, 2:]
    initial, ball = prefix(sim.model, offset)
    return Batch(sim, initial, torch.cat([torch.tensor(rows[:, :2]), ball], dim=1))


def _widening_stages(sim):
    """Move the ball toward the torso gradually, before fitting both sides.

    A single jump to 5 mm causes a third contact or a wrist limit. Neither
    belongs to the smooth contact branch used by the launch adjoint.
    """
    curriculum = (
        ((-3.55,), 0.065, 15),
        ((-4.25,), 0.065, 15),
        ((-4.6,), 0.067, 14),
        ((-4.92, -3.9), 0.067, 16),
        ((-5.2, -3.9), 0.067, 28),
        ((4.0, 5.2), 0.067, 30),
        ((-5.3, -4.55, -3.8, -3.25, 3.25, 3.8, 4.55, 5.3), 0.07, 30),
    )
    for i, (offsets_mm, lateral, steps) in enumerate(curriculum, start=1):
        samples = [
            (x, y, d * 0.001)
            for x in np.linspace(2.0, 3.2, 5)
            for y in (-lateral, lateral)
            for d in offsets_mm
        ]
        yield f"grip-{i}", [_prepare(sim, samples)], steps


def _objective(policy, batches, stage):
    losses = []
    stats = []
    reserve = isinstance(stage, EffortStage)
    for batch in batches:
        sim = batch.simulator
        targets = batch.inputs[:, :2]
        commands = policy(batch.inputs)
        controls = commands
        if reserve:
            follow = policy.reserve.follow.expand(len(commands), -1, -1)
            controls = torch.cat((commands, follow), dim=1)
        states = launch(sim, batch.initial, controls)
        final = release_state(states[:, : WINDOW + 1])
        xy, height = crossing(final)
        miss = torch.linalg.vector_norm(xy - targets, dim=1)
        spin = backspin(final, targets)
        gaps = separation(sim, states)
        gap = gaps.amin(dim=1)
        speed = (states[:, :, 49:78].abs() / torch.as_tensor(SPEED)).amax(dim=(1, 2))
        joints = states[:, :, 7:36]
        bounds = torch.as_tensor(sim.model.jnt_range[1:30])
        margin = torch.minimum(joints - bounds[:, 0], bounds[:, 1] - joints).amin(
            dim=(1, 2)
        )
        desired_height = 3.455 + 0.06 * (targets[:, 0] - 2.6)
        metrics = [miss, spin, height, gap, speed, margin]
        if reserve:
            demand = policy.reserve.demand(states, controls)
            metrics.append(demand.abs().amax(dim=(1, 2)))
            losses.append(
                miss.square()
                + 0.32 * (height - desired_height).square()
                + 0.00015 * (spin - 20.0).square()
                + effort_penalty(
                    stage,
                    demand,
                    states,
                    policy.arm_targets(batch.inputs),
                    commands,
                    bounds,
                    gaps,
                )
            )
            stats.append(torch.stack(metrics).detach())
            continue
        if stage.startswith("grip-"):
            # During lifting (266-342 ms), leave extra room near the chest.
            lift = gaps[:, 35:74].amin(dim=1)
            penalty = 140 * (0.003 - gap).clamp_min(0).square()
            penalty = penalty + 200 * (0.007 - lift).clamp_min(0).square()
            speed_limit = 0.95
        else:
            penalty = 90 * (0.004 - gap).clamp_min(0).square()
            speed_limit = 0.96
        losses.append(
            miss.square()
            + (0.5 if stage == "aim" else 0.32) * (height - desired_height).square()
            + (0.00025 if stage == "aim" else 0.00012) * (spin - 20.0).square()
            + 0.02 * (commands - policy.base).square().mean(dim=(1, 2))
            + (speed - speed_limit).clamp_min(0).square()
            + 2 * (0.04 - margin).clamp_min(0).square()
            + penalty
        )
        stats.append(torch.stack(metrics).detach())
    return torch.cat(losses).mean(), torch.cat(stats, dim=1)


def _fit(policy, stage, batches, updates):
    """Fit each stage using analytic gradients and native trial rollouts."""
    if stage == "drive-guide":
        from .adaptive_guide import fit

        yield from fit(policy, *batches, updates)
        return
    if stage in ("drive-release", "drive-wrist", "drive-arm-effort"):
        from .adaptive_load import refine_release

        yield from refine_release(policy, *batches, updates, stage=stage)
        return
    if stage == "drive-residual":
        from .adaptive_residual import fit

        yield from fit(policy, *batches, updates)
        return
    if stage == "adaptive-load":
        from .adaptive_load import fit

        yield from fit(policy, *batches, updates)
        return
    if stage in ("drive-stance", "drive-near-stance"):
        from .adaptive_stance import fit_response

        yield from fit_response(
            policy, *batches, updates, near=stage == "drive-near-stance"
        )
        return
    if stage == "adaptive-stance":
        from .adaptive_stance import fit

        yield from fit(policy, *batches, updates)
        return
    if stage == "drive-feedback":
        from .drive_fit import fit_feedback

        yield from fit_feedback(policy, *batches, updates)
        return
    if stage == "adaptive-feedback":
        from .adaptive_fit import fit_feedback

        yield from fit_feedback(policy, *batches, updates)
        return
    if stage in ("adaptive-robust", "drive-robust"):
        from .adaptive_fit import refine

        yield from refine(
            policy, *batches, updates, vary_drives=stage == "drive-robust"
        )
        return
    if stage == "fingertip-support":
        yield from support.fit(policy, batches, updates)
        return
    if isinstance(stage, overhead.Stage):
        (batch,) = batches
        yield from overhead.fit(policy, batch, stage, updates)
        return
    policy.requires_grad_(False)
    reserve = isinstance(stage, EffortStage)
    if reserve:
        getattr(policy.reserve, stage.parameter).requires_grad_(True)
    else:
        policy.aim.requires_grad_(stage in ("aim", "robust"))
        policy.feedback.requires_grad_(stage in ("feedback", "robust"))
        if policy.extension is not None:
            policy.extension.requires_grad_(stage.startswith("grip-"))
    params = [p for p in policy.parameters() if p.requires_grad]
    rate = 0.85
    tolerance = 1e-13
    optimizer = None
    done = attempts = rollbacks = 0
    last_rejection = None
    while done < updates:
        chunk = min(10 if reserve else 5, updates - done)
        if optimizer is None:
            optimizer = torch.optim.LBFGS(
                params,
                lr=rate,
                max_iter=chunk,
                history_size=50 if reserve else 40,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-10,
                tolerance_change=tolerance,
            )
        optimizer.param_groups[0]["max_iter"] = chunk
        saved = [p.detach().clone() for p in params]

        def closure(optimizer=optimizer):
            nonlocal attempts
            optimizer.zero_grad(set_to_none=True)
            attempts += 1
            objective, _ = _objective(policy, batches, stage)
            if not torch.isfinite(objective):
                raise ArithmeticError("Non-finite shot objective")
            objective.backward()
            if not all(torch.isfinite(p.grad).all() for p in params):
                raise ArithmeticError("Non-finite shot gradient")
            return objective

        before = optimizer.state[params[0]].get("n_iter", 0)
        try:
            optimizer.step(closure)
            with torch.no_grad():
                loss, measurements = _objective(policy, batches, stage)
        except UnsupportedContact as exc:
            with torch.no_grad():
                for p, snapshot in zip(params, saved, strict=True):
                    p.copy_(snapshot)
            rate *= 0.5
            rollbacks += 1
            last_rejection = str(exc)
            if rate < 0.02:
                raise
            optimizer = None
            continue
        count = optimizer.state[params[0]].get("n_iter", 0) - before
        change = max(
            float((p.detach() - snapshot).abs().max())
            for p, snapshot in zip(params, saved, strict=True)
        )
        if change > 0:
            done += count
        # A line search at a contact boundary can keep making updates far
        # below the precision of the float32 deployment, even across chunks.
        converged = not count or change <= 1e-8
        miss, spin, height, gap, speed, margin = measurements[:6]
        extra = {}
        if reserve:
            extra.update(
                peak_demand_fraction=measurements[6].max().item(),
                demand_target=stage.limit,
                follow_steps=FOLLOW,
            )
        yield {
            "stage": stage.name if reserve else stage,
            **extra,
            "updates": done,
            "max_weight_change": change,
            "converged": converged,
            "closure_calls": attempts,
            "rollbacks": rollbacks,
            "last_rejection": last_rejection,
            "batch": len(miss),
            "loss": loss.item(),
            "predicted_mean_cm": 100 * miss.mean().item(),
            "predicted_worst_cm": 100 * miss.max().item(),
            "mean_backspin_rad_s": spin.mean().item(),
            "mean_apex_m": height.mean().item(),
            "min_body_separation_mm": 1000 * gap.min().item(),
            "peak_speed_fraction": speed.max().item(),
            "min_joint_margin_rad": margin.min().item(),
        }
        if converged:
            break


def _stages(sim, source, schedule, policy, physics, *, vary_drives=False):
    if policy.form == "adaptive":
        from .adaptive_fit import aim

        if schedule.aim:
            stage, rows = aim(vary_drives=vary_drives)
            yield stage, [_prepare(sim, rows)], schedule.aim
        if schedule.share_load:
            from .adaptive_load import STEPS

            yield "adaptive-load", [sim, source, physics], STEPS
        if schedule.release:
            yield "drive-release", [sim, source, physics], schedule.release
        if schedule.wrist:
            yield "drive-wrist", [sim, source, physics], schedule.wrist
        if schedule.arm_effort:
            yield "drive-arm-effort", [sim, source, physics], schedule.arm_effort
        if schedule.feedback and vary_drives:
            yield "drive-feedback", [source, sim.threads], schedule.feedback
        elif schedule.feedback:
            yield "adaptive-feedback", [source], schedule.feedback
        if schedule.robust:
            name = "drive-robust" if vary_drives else "adaptive-robust"
            yield name, [sim, source, physics], schedule.robust
        if schedule.stance:
            responsive = vary_drives or policy.stance_rate is not None
            name = "drive-stance" if responsive else "adaptive-stance"
            yield name, [source, physics, sim.threads], schedule.stance
        if schedule.residual:
            yield (
                "drive-residual",
                [source, sim.threads, schedule.residual_profiles],
                schedule.residual,
            )
        if schedule.guide:
            yield "drive-guide", [sim], schedule.guide
        if schedule.near_stance:
            yield (
                "drive-near-stance",
                [source, physics, sim.threads],
                schedule.near_stance,
            )
        return
    if policy.form == "cupped":
        from .cupped import stages

        for stage, rows, updates in stages(schedule):
            yield stage, [_prepare(sim, rows)], updates
        return
    standard = ("aim", "feedback", "robust")
    if policy.form == "overhead":
        standard = ()
        for stage, rows, updates in overhead.stages(policy, schedule):
            yield stage, [_prepare(sim, rows)], updates
    for stage in standard:
        updates = getattr(schedule, stage)
        if not updates:
            continue
        sims = {0.9: sim}
        if stage == "robust":
            for mu in (0.735, 1.06):
                sims[mu] = LaunchAdjoint.build(
                    source,
                    friction=mu,
                    physics=physics,
                    threads=sim.threads,
                    form=policy.form,
                )
        batches = [_batch(s, stage, mu) for mu, s in sorted(sims.items())]
        yield stage, batches, updates
    if schedule.widen_grip:
        policy.widen()
        yield from _widening_stages(sim)
    if schedule.reserve:
        policy.refine_effort(sim.model)
        for stage in curriculum(policy.extension is not None):
            yield stage, [_prepare(sim, stage.samples())], stage.updates
    if policy.form == "overhead":
        if schedule.stabilize:
            for stage, rows, updates in overhead.stabilization():
                yield stage, [_prepare(sim, rows)], updates
        if schedule.derate:
            groups = support.prepare(policy, source, physics, sim.threads)
            yield "fingertip-support", groups, 24
        return
    stabilize = schedule.stabilize
    if stabilize or schedule.derate:
        variants = [
            sim
            if mu == 0.9
            else LaunchAdjoint.build(
                source,
                friction=mu,
                physics=physics,
                threads=sim.threads,
                form=policy.form,
            )
            for mu in (0.725, 0.9, 1.075)
        ]
        wide = policy.extension is not None
        if stabilize:
            for stage in stabilization(wide):
                rows = stage.samples()
                yield stage, [_prepare(s, rows) for s in variants], stage.updates
        if schedule.derate:
            for stage, vary_friction in derating(wide):
                rows = stage.samples()
                cases = variants if vary_friction else [sim]
                yield stage, [_prepare(s, rows) for s in cases], stage.updates


def _snapshot(path, run, weights, *, stage, updates):
    """Save the actual weights at a log boundary, including the initial pose."""
    entries = run.setdefault("snapshots", [])
    folder = path / "snapshots"
    if not entries:
        folder.mkdir()
    file = folder / f"{len(entries):04d}.json"
    write_json(file, weights)
    entries.append(
        {
            "file": file.relative_to(path).as_posix(),
            "sha256": file_sha256(file),
            "stage": stage,
            "updates": updates,
        }
    )


def train(
    output,
    source=None,
    *,
    schedule=None,
    initial=None,
    physics="mujoco",
    threads=1,
    form=None,
    snapshots=False,
    vary_drives=False,
):
    """Publish finite, weights-only snapshots and auditable training metrics."""
    torch.set_num_threads(1)
    form = checkpoint_form(initial, form)
    schedule = schedule or Schedule.for_form(form)
    if vary_drives and form != "adaptive":
        raise ValueError("--vary-drives needs the adaptive form")
    if schedule.stance and form != "adaptive":
        raise ValueError("--stance-updates needs the adaptive form")
    if schedule.near_stance and form != "adaptive":
        raise ValueError("--near-stance-updates needs the adaptive form")
    if schedule.share_load and form != "adaptive":
        raise ValueError("--share-load needs the adaptive form")
    if schedule.arm_effort and form != "adaptive":
        raise ValueError("--arm-effort-updates needs the adaptive form")
    if schedule.wrist and form != "adaptive":
        raise ValueError("--wrist-updates needs the adaptive form")
    if (schedule.release or schedule.residual or schedule.guide) and form != "adaptive":
        raise ValueError(
            "Release, residual and guide-hand training need the adaptive form"
        )
    sim = LaunchAdjoint.build(source, physics=physics, threads=threads, form=form)
    model = sim.model
    policy = read_policy(model, initial) if initial else make_policy(model)
    if (
        schedule.near_stance
        and policy.stance_rate is None
        and not (schedule.stance and vary_drives)
    ):
        raise ValueError("Near stance needs fitted --stance-updates with --vary-drives")
    if schedule.residual:
        from .adaptive import DRIVE_MODES

        if policy.stance_sensor is None and not (schedule.stance and vary_drives):
            raise ValueError(
                "Residual calibration requires a fitted drive response from --vary-drives and --stance-updates"
            )
        if policy.origin.shape[1] != DRIVE_MODES and not (
            schedule.feedback and vary_drives
        ):
            raise ValueError("Residual calibration requires fitted drive feedback")
    if form in MULTI_FINGER and any(
        (schedule.stabilize, schedule.derate, schedule.reserve, schedule.widen_grip)
    ):
        raise ValueError(
            f"{form.capitalize()} training does not use the legacy grip or reserve stages"
        )
    if (
        (schedule.stabilize or schedule.derate)
        and not (
            form == "overhead"
            and (schedule.aim > 5 or schedule.feedback or schedule.robust)
        )
        and not schedule.reserve
        and policy.reserve is None
    ):
        raise ValueError(
            "Use --stabilize or --derate with --reserve or a reserve checkpoint"
        )
    path = Path(output)
    metadata = {
        "kind": "basketball-apg",
        "algorithm": "apg",
        "optimizer": (
            "damped Gauss-Newton + LBFGS" if schedule.derate else "damped Gauss-Newton"
        )
        if form in ("overhead", *MULTI_FINGER)
        else "LBFGS",
        "launch_physics": physics,
        "threads": threads,
        "gradient": "implicit contact adjoint + symplectic free flight",
        "schedule": asdict(schedule),
        "initial_weights": str(initial) if initial else None,
        "initial_sha256": policy.source_sha256,
        "contract": contract(model),
        "versions": {
            pkg: version(pkg) for pkg in ("mujoco", "numpy", "torch", "casadi")
        },
    }
    if form == "adaptive":
        optimizers = []
        metadata["feedback_physics"] = "mujoco"
        metadata["vary_drives"] = vary_drives
        if schedule.aim:
            optimizers.append("damped Gauss-Newton")
        if schedule.share_load:
            from .adaptive_load import settings as load_settings

            metadata["share_load"] = load_settings()
            optimizers.append("LBFGS through individual finger contacts")
        if schedule.release:
            from .adaptive_load import release_settings

            metadata["release"] = release_settings()
            optimizers.append("LBFGS through varied hand loads")
        if schedule.wrist:
            from .adaptive_load import wrist_settings

            metadata["wrist"] = wrist_settings()
            optimizers.append("LBFGS through right wrist demand and ball flight")
        if schedule.arm_effort:
            from .adaptive_load import wrist_settings

            metadata["arm_effort"] = wrist_settings(
                arms=True, relaxed="relaxed_lift" in metadata["contract"]
            )
            optimizers.append(
                "LBFGS through both arms and post-launch ground reactions"
            )
        if schedule.feedback:
            optimizers.append("inverse regression")
        if schedule.robust:
            optimizers.append("pathwise refinement")
        if schedule.stance:
            from .adaptive_stance import settings

            metadata["stance"] = settings(
                responsive=vary_drives or policy.stance_rate is not None,
                refine=policy.residual is not None
                and not (schedule.feedback and vary_drives),
            )
            optimizers.append("LBFGS through post-release contact")
        if schedule.residual:
            from .adaptive_residual import settings as residual_settings

            metadata["residual"] = residual_settings(
                schedule.residual_profiles,
                transition=policy.transition,
                smooth=policy.smooth,
            )
            if not optimizers and not schedule.guide and not schedule.near_stance:
                metadata["algorithm"] = "encoder residual calibration after APG"
                metadata["gradient"] = (
                    "supervised inverse correction on frozen MuJoCo trajectories"
                )
            optimizers.append("AdamW on on-policy inverse data")
        if schedule.guide:
            from .adaptive_guide import settings as guide_settings

            metadata["guide"] = guide_settings()
            optimizers.append("LBFGS through guide-hand separation")
        if schedule.near_stance:
            from .adaptive_stance import settings as stance_settings

            metadata["near_stance"] = stance_settings(near=True)
            optimizers.append("LBFGS through near-range foot contacts")
        metadata["optimizer"] = ", ".join(optimizers)
    if physics == "mjbatch":
        metadata["versions"]["mjbatch"] = version("mjbatch")
    path.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "train", "g1-basketball")
    with managed_run(path, identity, metadata=metadata) as run:
        if snapshots:
            _snapshot(path, run, checkpoint(policy, model), stage="initial", updates=0)
            write_json(path / "run.json", run)
        with (path / "metrics.jsonl").open("x", encoding="utf-8") as log:
            for stage, batches, updates in _stages(
                sim, source, schedule, policy, physics, vary_drives=vary_drives
            ):
                for row in _fit(policy, stage, batches, updates):
                    record = json.dumps(row, allow_nan=False)
                    print(record, file=log, flush=True)
                    print(record, flush=True)
                    weights = checkpoint(policy, model)
                    write_json(path / "checkpoint.json", weights)
                    if snapshots:
                        _snapshot(
                            path,
                            run,
                            weights,
                            stage=row["stage"],
                            updates=row["updates"],
                        )
                    run.update(
                        progress=row,
                        checkpoint="checkpoint.json",
                        checkpoint_sha256=file_sha256(path / "checkpoint.json"),
                        horizon_steps=command_window(form)[1]
                        + row.get("follow_steps", 0),
                    )
                    write_json(path / "run.json", run)
        run["metrics_sha256"] = file_sha256(path / "metrics.jsonl")
    return policy
