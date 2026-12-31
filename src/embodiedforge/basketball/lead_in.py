"""Run the shared pickup before policy-specific actions."""

import numpy as np
import torch

from . import grip_history
from .motion import SENSE, command_window, reference
from .scene import shot_form


def prefix(model, offsets, *, lift=None, support=None, wrist=None, delay=0):
    """Run the common lead-in from rest, including the observation window."""
    import mujoco as mj
    from mujoco import rollout

    q, controls = reference(model)
    initial = np.tile(np.r_[0.0, q, np.zeros(model.nv)], (len(offsets), 1))
    initial[:, 37:40] += offsets  # Poses only, before the first simulation step
    form = shot_form(model)
    start, _ = command_window(form)
    actions = np.tile(controls[:start], (len(offsets), 1, 1))
    if type(delay) is not int or not 0 <= delay <= 10:
        raise ValueError("Expected a pickup motor delay of zero to ten ticks")

    def queued(end):
        # Measurements keep the original clock. Only motor targets are delayed.
        if not delay:
            return actions[:, :end]
        return actions[:, np.maximum(0, np.arange(end) - delay)]

    actor = getattr(support, "__self__", support)
    timing = getattr(actor, "support_window", grip_history.SUPPORT)
    if wrist is not None and (timing != grip_history.PREPARED_SUPPORT or lift is None):
        raise ValueError("Wrist feedback requires prepared support and lift")
    for window, action in (
        (timing, support),
        (grip_history.WRIST, wrist),
        (grip_history.LIFT, lift),
    ):
        if action is None:
            continue
        stop = window.readout
        first = rollout.rollout(model, mj.MjData(model), initial, queued(stop))[0]
        means = grip_history.measure(
            first[:, :, 8:37], first_step=1, windows=window.windows
        )
        actions[:, window.start : window.stop] += (
            action(torch.from_numpy(means)).detach().numpy()
        )
    data = rollout.rollout(model, mj.MjData(model), initial, queued(start + delay))[0][
        :, :, 1:
    ]
    # MuJoCo rollout omits the state at t=0.
    if form == "adaptive":
        observation = grip_history.measure(data[:, :, 7:36], first_step=1)
    else:
        observation = data[:, SENSE.start - 1 : SENSE.stop - 1, 36:39].mean(1)[
            :, [0, 2]
        ]
    return torch.tensor(data[:, -1]), torch.tensor(observation)
