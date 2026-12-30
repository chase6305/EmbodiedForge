"""Central differences restricted to an unchanged set of contact pairs."""

import numpy as np


def native_derivative(evaluate, center, *, scale=1.0, encoder_width=0):
    """Take the median of three native slopes on the original active set.

    At a nearly stationary solution, subtracting large, similar objective
    values can amplify solver noise for a single tiny step. For a policy
    readout, the last encoder_width integers are quantized angles. Require
    both physical and sensor agreement, with additional small steps only
    if the original range cannot produce three matching branches. No
    analytic derivative enters this calculation.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive derivative step scale")
    if type(encoder_width) is not int or encoder_width < 0:
        raise ValueError("Expected a nonnegative encoder width")
    center = np.asarray(center)
    steps = (1e-6, 3e-7, 1e-7, 3e-8, 1e-8, 3e-9)
    if encoder_width:
        if not center.ndim or center.shape[-1] <= encoder_width:
            raise ValueError("Missing contact or encoder signature")
        steps += (1e-9, 3e-10, 1e-10)
    samples, valid = [], []
    for step in steps:
        h = step * scale
        positive, right = evaluate(h)
        negative, left = evaluate(-h)
        same = np.array_equal(center, right) and np.array_equal(center, left)
        native = float((positive - negative) / (2 * h))
        if not np.isfinite(native):
            raise ArithmeticError("Non-finite contact objective derivative")
        trial = dict(step=h, native=native, same_contacts=same)
        if encoder_width:
            left, right = np.asarray(left), np.asarray(right)
            if center.shape != left.shape or center.shape != right.shape:
                raise ValueError("Different contact or encoder signature lengths")
            changed = (center != right) | (center != left)
            trial["same_contacts"] = not changed[..., :-encoder_width].any()
            trial["same_encoders"] = not changed[..., -encoder_width:].any()
        samples.append(trial)
        if same:
            valid.append(trial)
        if len(valid) == 3:
            middle = sorted(valid, key=lambda item: item["native"])[1]
            return dict(step=middle["step"], native=middle["native"], trials=samples)
    if encoder_width:
        n_contacts = sum(not s["same_contacts"] for s in samples)
        n_encoders = sum(not s["same_encoders"] for s in samples)
        raise ArithmeticError(
            f"Only {len(valid)} matched perturbation pairs. Contact changes in "
            f"{n_contacts}, encoder changes in {n_encoders} of {len(samples)} pairs"
        )
    raise ArithmeticError("Could not keep the contacts fixed")
