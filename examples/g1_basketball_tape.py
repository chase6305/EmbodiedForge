"""Run a G1 deployment on recorded observations without advancing physics.

    python examples/g1_basketball_tape.py --bundle deploy --inputs inputs-01-0.npz \
        --reference trial-01-0.npz

The optional reference is opened only after the entire run. This checks
controller parity on a fixed observation history. To compare different
policies in closed loop, run a fresh simulation for each one.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.tape import replay_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="scored trial, for parity only")
    parser.add_argument(
        "--output", type=Path, help="save reconstructed commands to NPZ"
    )
    args = parser.parse_args()
    actor = Deployment(args.bundle)
    with np.load(args.inputs, allow_pickle=False) as data:
        requested, applied = replay_inputs(actor, data)
    commands = dict(requested_rad=requested, applied_rad=applied)
    report = dict(
        simulation_only=True, steps=STEPS, hold=len(requested) - STEPS, joints=29
    )
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as reference:
            for key, value in commands.items():
                target = reference[key]
                np.testing.assert_allclose(value, target, rtol=0, atol=1e-9)
                report["max_delta_" + key] = float(np.max(np.abs(target - value)))
    if args.output:
        with args.output.open("xb") as out:
            np.savez_compressed(out, **commands)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
