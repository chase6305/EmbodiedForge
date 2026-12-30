"""Causal response to the early encoder history of a loaded pickup.

The readout is fitted on the first eight windows of nominal and perturbed
rollouts. All values below are estimates made from those same encoders.
The fixed limits also bound interpolation between tested ball sizes.
"""

SUPPORT_HIDDEN = 64
FEATURE_LIMITS = (1.10, 1.21, 1.10, 1.10, 1.10, 1.10, 1.0, 1.10, 1.10, 1.0)
CHANNELS = ("radius_mm", "mass_kg", "friction", "delay", "y_mm", "kp", "kv")


def features(radius, mass, friction, delay, lateral, kp, kv):
    """Scalar operations shared by the NumPy fit and the Torch/ONNX graph."""
    t = ((abs(radius) - 0.125) / 0.16).clip(0, 1)
    size = (radius / 1.45).clip(-1.1, 1.1) * (t * t * (3 - 2 * t))
    load = ((mass - 0.605) / 0.025).clip(-1, 1)
    grip = ((friction - 0.925) / 0.175).clip(-1, 1)
    lag = ((delay - 5) / 5).clip(-1, 1)
    stiffness = ((kp - 1) / 0.03).clip(-1, 1)
    y = (lateral / 2).clip(-1, 1)
    damping = ((kv - 1) / 0.03).clip(-1, 1)
    # Smaller, heavier balls sliding on a less responsive hand have the
    # highest chance of briefly losing contact before release.
    risk = (0.5 + 0.5 * load) * (0.5 - 0.5 * grip) * (0.5 - 0.5 * stiffness)
    small = (-size).clip(0, 1) * risk
    return (
        size,
        size * size,
        size * load,
        size * grip,
        size * stiffness,
        size * lag,
        small,
        size * y,
        size * damping,
        small * lag,
    )
