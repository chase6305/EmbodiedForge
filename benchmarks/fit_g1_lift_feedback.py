"""Fit sensor-driven pickup pulses before identifying the release controller.

Regress the first eight encoder windows on training data only. Then adapt
the lift on matched MuJoCo worlds with the derivatives of the active
contacts. The staged solve starts with radius alone, adds curvature, and
finally accounts for the load and driver estimates. Each stage retains
the preceding pulse coefficients.
"""

import argparse
import gc
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from fit_g1_cradle import CORNERS
from g1_contact_trials import NOMINAL, spec
from g1_contact_workers import local_factory, start_worlds
from g1_lift_loss import WIDTH, MatchedPickup
from g1_lift_readout import UPPER, expand, fit_readout, validate_readout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

UPDATES = (3, 11, 13)
FEATURES = (1, 2, 7, 7, 7, 7)
REGULARIZATION = [1.0, 1.5, 1.75, 1.72, 1.95, 1.70, 1.85]


def domains(stage):
    for index in [75, 128] if stage == 0 else [128, 75, 76, 109, 48, 117, 82, 37]:
        if stage == 0:
            sizes = [-1.41 if index < 96 else 1.42]
        else:
            sizes = [-0.55, 0.55] if stage == 1 else [-1.49, 1.49]
        resets = [
            (10, -3, -2, -2),
            (10, 3, -2, -2),
            (0, 3, -2, 2),
            (0, -3, 2, 2),
            (6, 3, 2, -2),
        ]
        if index == 128:
            resets = [(0, 0, 0, 0), (10, 0, 0, 0), (0, -3, -2, -2)]
        profile = spec(NOMINAL if index == 128 else CORNERS[index])
        for size in sizes:
            yield (profile, index, size, resets[: (2, 3, 5)[stage]])


def transfer_domains(stage):
    """Vary the four pad settings independently of the two ball sizes."""
    if stage == 5:
        profiles = [
            16,
            18,
            20,
            39,
            50,
            51,
            52,
            55,
            59,
            67,
            71,
            79,
            84,
            91,
            100,
            109,
            116,
            123,
        ]
    elif stage in (3, 4):
        profiles = [75, 64, 71, 79, 82, 99, 111, 120, 128, 37, 0, 54]
    else:
        raise ValueError("Invalid pickup transfer stage")
    for j, index in enumerate(profiles):
        if stage == 5:
            pads = tuple(0.041 * (-1) ** (index // (2**k)) for k in range(4))
            resets = [
                (10, 3, -2, 2),
                (0, 3, -2, 2),
                (0, 3, 2, 2),
                (10, -3, -2, -2),
                (10, 3, -2, -2),
                (0, -3, 2, 2),
            ]
        else:
            pads = (
                0.045 * (-1) ** j,
                0.034 * (-1) ** (j // 2),
                0.033 * (-1) ** (j // 4),
                -0.039 * (-1) ** (j // 8),
            )
            resets = [
                (10, -3, -2, -2),
                (10, 3, -2, -2),
                (0, 3, -2, 2),
                (0, -3, 2, 2),
                (6, 3, 2, -2),
            ]
            if index == 128:
                resets = [(0, 0, 0, 0), (10, 0, 0, 0), (0, -3, -2, -2)]
        profile = spec(NOMINAL if index == 128 else CORNERS[index])
        for radius in (-1.49, 1.49):
            yield (profile, index, radius, resets), pads


def _initialize(
    source, settings, readout, stage, deployment, factory, share_graphs=False
):
    from embodiedforge.basketball.deploy import Deployment

    global _WORLDS
    factory = local_factory(factory, share_graphs)
    teacher = Deployment(deployment) if deployment is not None else None
    _WORLDS = [
        (
            i,
            factory(
                source, *domain, readout, stage=stage, rubber=pads, teacher=teacher
            ),
        )
        for i, (domain, pads) in settings
    ]


def _score(nodes, linearize):
    return [(i, sim.evaluate(nodes, linearize)) for i, sim in _WORLDS]


def _profile(slot, nodes):
    i, sim = _WORLDS[slot]
    return i, sim.evaluate(nodes, True)


def _linearized(pools, profiles, nodes, shots):
    """Keep only one result per worker in flight and one copy of each Gram block.

    A profile can return tens of MB. Returning all profiles at once previously
    held three copies of these matrices during pickling and stacking. Preserve
    the original shot order and dense reduction for identical updates.
    """
    width = nodes.shape[1]
    blocks = np.empty((shots, width, width))
    terms = []
    pending = [pool.submit(_profile, 0, nodes) for pool in pools]
    for i in range(profiles):
        slot, worker = divmod(i, len(pools))
        index, rows = pending[worker].result()
        if index != i or len(terms) + len(rows) > shots:
            raise ValueError("Unexpected pickup profile or shot count")
        if i + len(pools) < profiles:
            pending[worker] = pools[worker].submit(_profile, slot + 1, nodes)
        for term, features, stats in rows:
            block = blocks[len(terms)]
            block[:] = term.gram
            term.gram = block
            terms.append((term, features, stats))
    if len(terms) != shots:
        raise ValueError("Incomplete pickup shot count")
    return terms, blocks


def _clear_worlds():
    # Destroy the MuJoCo and CasADi objects while their extension modules
    # are still live. In particular, report any worker failure to the parent
    # before it can publish a checkpoint for the next stage.
    while _WORLDS:
        _, world = _WORLDS.pop()
        if hasattr(world, "close"):
            world.close()
        del world
    gc.collect()


def system(nodes, terms, linearize, *, regularization=REGULARIZATION, blocks=None):
    """Lift each shot's local pulse derivatives into the shared feature basis."""
    n, k = len(terms), len(nodes)
    width = nodes.shape[1]
    scale = np.tile(
        [3.0] * 3 + [1.2] * 4 + [1.0] * 3 + [1.2] * 4 + [1.0] * 3, width // UPPER
    )
    reg = np.array(regularization[:k])[:, None] * scale * np.sqrt(n) / 0.011
    cost = (sum(t.loss for t, _, _ in terms) + np.sum((nodes * reg) ** 2)) / n
    if not np.isfinite(cost):
        raise ArithmeticError("Nonfinite early lift objective")
    gram = grad = None
    if linearize:
        features = np.stack([f for _, f, _ in terms])
        local = np.stack([t.gradient for t, _, _ in terms])
        grad = (features.T @ local + nodes * reg**2).ravel() / n
        if blocks is None:
            blocks = np.stack([t.gram for t, _, _ in terms])
        blocks = blocks.reshape(n, -1)
        products = features[:, :, None] * features[:, None, :]
        gram = (products.reshape(n, -1).T @ blocks).reshape(k, k, width, width)
        gram = gram.transpose(0, 2, 1, 3).reshape(nodes.size, nodes.size)
        gram.flat[:: nodes.size + 1] += reg.ravel() ** 2
        gram /= n
    worst = {}
    for key in terms[0][2]:
        reduce = min if key.startswith("min_") else max
        worst[key] = reduce(row[key] for _, _, row in terms)
    return cost, gram, grad, worst


@contextmanager
def ensemble(
    source,
    stage,
    workers,
    readout,
    deployment=None,
    *,
    groups=None,
    factory=MatchedPickup,
    shots=None,
    regularization=REGULARIZATION,
    share_graphs=False,
):
    if groups is None and stage < 3:
        groups = ((domain, (0.0,) * 4) for domain in domains(stage))
    elif groups is None:
        groups = transfer_domains(stage)
    settings = list(enumerate(groups))
    with ExitStack() as stack:
        pools = start_worlds(
            stack,
            _initialize,
            [
                (
                    source,
                    settings[i::workers],
                    readout,
                    stage,
                    deployment,
                    factory,
                    share_graphs,
                )
                for i in range(min(len(settings), workers))
            ],
        )

        def evaluate(nodes, linearize=False):
            if linearize and shots is not None:
                terms, blocks = _linearized(pools, len(settings), nodes, shots)
                return system(
                    nodes, terms, True, regularization=regularization, blocks=blocks
                )
            tasks = [pool.submit(_score, nodes, linearize) for pool in pools]
            by_profile = dict(row for job in tasks for row in job.result())
            # Keep the arithmetic order independent of the worker allocation.
            terms = [term for i in range(len(settings)) for term in by_profile[i]]
            return system(nodes, terms, linearize, regularization=regularization)

        yield evaluate
        cleanup = [pool.submit(_clear_worlds) for pool in pools]
        for task in cleanup:
            task.result()


def minimize(evaluate, stage, start, iterations, *, shape=None):
    nodes = np.zeros(shape or (FEATURES[stage], WIDTH))
    nodes[: len(start)] = start
    damping = 1.0
    history = []
    for i in range(iterations + 1):
        score, gram, grad, stats = evaluate(nodes, i < iterations)
        history.append(dict(step=i, loss=score, **stats))
        print(
            stage, i, round(score, 3), "max mm", round(stats["end_mm"], 3), flush=True
        )
        if i == iterations:
            break
        for _ in range(9):
            delta = np.linalg.solve(gram + np.eye(nodes.size) * damping * 3e5, -grad)
            delta *= min(1.0, 0.012 / max(abs(delta).max(), 1e-10))
            predicted = -2 * delta @ grad - delta @ gram @ delta
            trial = nodes + delta.reshape(nodes.shape)
            try:
                actual = evaluate(trial)[0]
            except UnsupportedContact:
                actual = np.inf
            if actual < score:
                ratio = (score - actual) / max(predicted, 1e-9)
                damping = max(0.0001, damping * max(0.35, 1.0 - (2 * ratio - 1) ** 3))
                nodes = trial
                break
            damping *= 3.0
        else:
            break
    return nodes, history


def fit(source, trials, output, workers, updates=UPDATES, share_graphs=False):
    from g1_ball_trials import load_trials

    if workers < 1 or len(updates) != 3 or min(updates) < 1:
        raise ValueError(
            "Supply three positive iteration counts and a positive worker count"
        )
    rows, info = load_trials(trials, source)
    if "lift_sha256" in info:
        raise ValueError("Use the original uncorrected paired lifts")
    cut = info["training_profiles"]
    readout = fit_readout(rows[:cut])
    report = validate_readout(rows[cut:], readout)
    output.mkdir(exist_ok=False, parents=True)
    stages = []
    nodes = np.zeros((0, WIDTH))
    for stage, iterations in enumerate(updates):
        with ensemble(
            source, stage, workers, readout, share_graphs=share_graphs
        ) as evaluate:
            nodes, history = minimize(evaluate, stage, nodes, iterations)
        path = output / f"nodes-{stage}.npy"
        np.save(path, nodes)
        stages.append(dict(history=history, sha256=file_sha256(path)))
    final = output / "lift.npz"
    np.savez(final, **expand(nodes, readout))
    write_json(
        output / "run.json",
        dict(
            share_graphs=share_graphs,
            lift_sha256=file_sha256(final),
            pairs_sha256=info["pairs_sha256"],
            court_sha256=info["court_sha256"],
            timing=grip.lift_contract(),
            training_pairs=rows[:cut].size,
            updates=updates,
            stages=stages,
            **report,
        ),
    )


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for name in ("source", "trials", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, nargs=3, default=UPDATES)
    fit(**vars(parser.parse_args()))
