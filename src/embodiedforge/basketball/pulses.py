"""Smooth temporal basis for learned joint corrections."""

import numpy as np


def _pulses(length, centers, radius, *, fade_in=0, fade_out=0):
    time = np.arange(length)[:, None]
    x = np.clip((time - centers) / radius, -1, 1)
    pulses = np.cos(x * (np.pi / 2)) ** 2
    if fade_in:
        pulses[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    if fade_out:
        pulses[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    return pulses
