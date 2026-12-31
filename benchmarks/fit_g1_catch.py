"""Optimize the preset and measured phases together on the refined support fit."""

import argparse
import shutil
from pathlib import Path

import g1_catch_cases as cases
import g1_catch_loss as catch
import numpy as np
from audit_g1_support_gradient import CATCH_START, snapshots
from fit_g1_lift_feedback import ensemble, minimize

from embodiedforge.basketball import grip_history as grip
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def resume(source, folder, initial, weights, updates, levels=None):
    """Recover a completed checkpoint, tied to its exact starting fit."""
    report, saved, history = snapshots(source, folder)
    done = len(history) - CATCH_START
    if (
        report["timing"] != catch.WINDOW.contract()
        or done not in catch.CHECKPOINTS
        or done >= len(updates)
        or (
            levels is not None
            and catch.levels(
                done,
                report.get("damped_catch", False),
                report.get("sustained_catch", False),
                report.get("interval_catch", False),
            )
            != levels[:done]
        )
        or report.get("initial_support_sha256") != initial["support_sha256"]
        or report["stages"][:CATCH_START] != initial["stages"]
        or set(saved) != set(weights)
        or any(
            not np.array_equal(saved[k], weights[k])
            for k in weights
            if k != "support_waves"
        )
    ):
        raise ValueError("Expected an earlier catch fit on the same sensor model")
    for j, stage in enumerate(report["stages"][CATCH_START:]):
        steps = stage.get("history", [])
        completed = stage.get("updates", len(steps) - 1)
        if (
            completed != updates[j]
            or not 1 <= len(steps) <= completed + 1
            or any(row["step"] != k for k, row in enumerate(steps))
        ):
            raise ValueError("Catch update counts differ from the stored schedule")
    return report["stages"], history


def fit(
    source,
    initial,
    output,
    workers,
    updates=None,
    resume_from=None,
    share_graphs=False,
    damped=False,
    sustained=False,
    interval=False,
):
    sustained = sustained or interval
    damped = damped or sustained
    if updates is None:
        updates = (
            catch.INTERVAL_UPDATES
            if interval
            else catch.SUSTAINED_UPDATES
            if sustained
            else catch.DAMPED_UPDATES
            if damped
            else catch.UPDATES
        )
    if workers < 1 or len(updates) not in catch.CHECKPOINTS or min(updates) < 1:
        raise ValueError(
            "Expected positive workers and update counts for complete catch passes"
        )
    levels = catch.levels(len(updates), damped, sustained, interval)
    info, readout, original = snapshots(source, initial)
    if info["timing"] != grip.QUICK_SUPPORT.contract() or len(original) != CATCH_START:
        raise ValueError("The queued catch requires the refined 72 ms support fit")
    if resume_from is not None:
        info["stages"], original = resume(
            source, resume_from, info, readout, updates, levels
        )
    output.mkdir(parents=True, exist_ok=False)
    stages = info["stages"]
    for i, nodes in enumerate(original):
        path = output / f"nodes-{i}.npy"
        np.save(path, nodes, allow_pickle=False)
        if file_sha256(path) != stages[i]["sha256"]:
            raise ValueError("Unable to reproduce initial support snapshot")

    start = len(original) - CATCH_START
    for level, name in (
        (catch.DAMPED_LEVEL, "proposal.npy"),
        (catch.HOLD_LEVEL, "hold-proposal.npy"),
    ):
        if level in levels[:start]:
            shutil.copyfile(resume_from / name, output / name)
    history_nodes = list(original[CATCH_START:])
    waves = readout["support_waves"]
    for offset in range(start, len(updates)):
        level = levels[offset]
        iterations = updates[offset]
        stage = CATCH_START + offset
        decision = {}
        start_nodes = catch.anchor(level, history_nodes)
        candidate = history_nodes[-1] if history_nodes else start_nodes
        groups = list(cases.domains(level))
        with ensemble(
            source,
            level,
            workers,
            dict(
                readout, candidate=catch.combine(waves, candidate), anchor=start_nodes
            ),
            groups=groups,
            factory=catch.Catch,
            shots=cases.shot_count(level, groups),
            regularization=catch.STAGES[level].penalties,
            share_graphs=share_graphs,
        ) as evaluate:
            step = catch.constrained(evaluate, level, start_nodes)
            nodes, history = minimize(
                step,
                stage,
                start_nodes,
                iterations,
                shape=catch.SHAPE,
            )
            if level == catch.DAMPED_LEVEL:
                # Save the unconstrained step length separately. Every published
                # node and film uses the damped solution, rescored on all shots.
                path = output / "proposal.npy"
                np.save(path, nodes, allow_pickle=False)
                nodes = catch.blend(start_nodes, nodes)
                loss, _, _, stats = step(nodes)
                if not np.isfinite(loss) or loss > history[0]["loss"]:
                    raise ValueError("Damped catch did not improve training cost")
                decision = dict(
                    fraction=catch.FRACTION,
                    proposal_sha256=file_sha256(path),
                    applied=dict(loss=loss, **stats),
                )
            if level in (catch.HOLD_LEVEL, catch.INTERVAL_LEVEL):
                frozen = catch.frozen(level)
                np.testing.assert_array_equal(nodes[frozen], start_nodes[frozen])
            if level == catch.HOLD_LEVEL:
                # The refinement preserves the onset pass. Limit the total
                # displacement of both passes from the damped parent.
                path = output / "hold-proposal.npy"
                np.save(path, nodes, allow_pickle=False)
                parent = history_nodes[-2]
                nodes = catch.blend(parent, nodes, catch.HOLD_FRACTION)
                loss, _, _, stats = step(nodes)
                if not np.isfinite(loss):
                    raise ValueError("Non-finite sustained catch objective")
                decision = dict(
                    fraction=catch.HOLD_FRACTION,
                    proposal_sha256=file_sha256(path),
                    applied=dict(loss=loss, **stats),
                )
        catch.validate(nodes)
        history_nodes.append(nodes)
        path = output / f"nodes-{stage}.npy"
        np.save(path, nodes, allow_pickle=False)
        stages.append(
            dict(
                stage=stage,
                share_graphs=share_graphs,
                updates=iterations,
                shots=cases.shot_count(level, groups),
                history=history,
                sha256=file_sha256(path),
                **decision,
            )
        )
    path = output / "support.npz"
    np.savez(path, **dict(readout, support_waves=catch.combine(waves, nodes)))
    info.update(
        timing=catch.WINDOW.contract(),
        support_sha256=file_sha256(path),
        initial_support_sha256=info["support_sha256"],
    )
    if damped:
        info["damped_catch"] = True
    if sustained:
        info["sustained_catch"] = True
    if interval:
        info["interval_catch"] = True
    write_json(output / "run.json", info)


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for name in ("source", "initial", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--updates",
        nargs="+",
        type=int,
        default=None,
        help="One count per pass, including nine for --sustained or ten for --interval.",
    )
    parser.add_argument(
        "--damped",
        action="store_true",
        help="Constrain the force rise on first contact in the seventh pass",
    )
    parser.add_argument(
        "--interval",
        action="store_true",
        help="Stabilize the six loaded tips over 150 ms per reset after --sustained",
    )
    parser.add_argument(
        "--sustained",
        action="store_true",
        help="Preserve contact onset and rebalance the seated load after --damped",
    )
    parser.add_argument(
        "--resume-from", type=Path, help="Reuse a matching earlier catch checkpoint"
    )
    fit(**vars(parser.parse_args()))
