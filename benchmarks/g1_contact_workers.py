"""Initialize independent contact graphs for the pickup and release fits."""

import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial


def graph_option(parser):
    parser.add_argument(
        "--share-graphs",
        action="store_true",
        help="Bind dynamics to common contact Jacobians within each worker",
    )


def local_factory(factory, share_graphs):
    """Each worker keeps the native models separate, even on a shared graph."""
    if not share_graphs:
        return factory
    from embodiedforge.basketball.contact_tangent import ContactPrograms

    return partial(factory, programs=ContactPrograms())


def start_worlds(stack, initialize, arguments):
    """Keep each compiled model in a single process for its whole lifetime."""

    def start(args):
        pool = stack.enter_context(
            ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        )
        # Initializers hide native compilation exceptions behind BrokenProcessPool.
        # A task preserves the diagnostic and runs before any work is submitted.
        return pool, pool.submit(initialize, *args)

    slots = [start(args) for args in arguments]
    for i, (pool, ready) in enumerate(slots):
        try:
            ready.result()
        except RuntimeError as error:
            # A rare CasADi 3.7.2 SX construction failure reports invalid node
            # indices. Discard only that process and compile once more
            # in a clean interpreter. Never retry a simulation or an update.
            message = str(error)
            if not all(
                key in message
                for key in (
                    "SXFunction",
                    "contact_linearization",
                    "vector::_M_range_check",
                )
            ):
                raise
            print(
                f"Recompiling contact Jacobian in a fresh worker for slot {i}",
                file=sys.stderr,
                flush=True,
            )
            pool.shutdown()
            slots[i] = start(arguments[i])
            slots[i][1].result()
    return [pool for pool, _ in slots]
