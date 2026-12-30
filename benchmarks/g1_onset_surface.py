"""Visible finger contact from free fall through the first encoder window.

Use the original hand triangles at the incoming pose. The collision model
and the observer do not read these measurements.
"""

from types import SimpleNamespace

import numpy as np
from audit_g1_patches import PatchRays

from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT

EPSILON_N = 1e-6


def timing(gaps, hand, factor):
    """Compare first shell overlap to first physical load on each hand.

    A visible hand that never overlaps the ball has no contact time. Reject
    the input in that case rather than interpreting argmax(False) as reset.
    """
    if (
        factor not in (1, 2, 4)
        or gaps.ndim != 2
        or gaps.shape != hand.shape
        or gaps.shape[1] != 2
        or not len(hand)
        or not np.isfinite(gaps).all()
        or not np.isfinite(hand).all()
        or np.any(hand < 0)
    ):
        raise ValueError("Expected two hand trajectories on the native clock")
    loaded = hand > EPSILON_N
    visible = gaps <= 0
    if not loaded.any(0).all() or not visible.any(0).all():
        raise ValueError("Missing first surface contact or hand load")
    first = loaded.argmax(0)
    seen = visible.argmax(0)
    delay = (first - seen) * (1000 * DT / factor)
    free = np.arange(len(hand))[:, None] < first
    return dict(
        initial_mesh_mm=gaps[0].min(),
        first_mesh_ms=seen.min() * (1000 * DT / factor),
        min_mesh_lead_ms=delay.min(),
        max_mesh_lead_ms=delay.max(),
        max_free_overlap_mm=np.maximum(-gaps, 0)[free].max(initial=0.0),
        loaded_hand_samples=loaded.sum(),
        separated_hand_samples=(loaded & ~visible).sum(),
        min_loaded_mesh_mm=gaps[loaded].min(),
        max_loaded_mesh_mm=gaps[loaded].max(),
    )


def measure(mesh, states, pads, hand, factor, radius):
    """Check each loaded pad along its normal and both complete hand meshes."""
    # These rollouts use mjSTATE_FULLPHYSICS with time in column zero.
    # The mesh checker expects qpos starting in column zero.
    if states.shape != (len(hand), 85) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a timed G1 pose and positive ball radius")
    patches = pads[..., : len(PATCHES)]
    shot = SimpleNamespace(
        hand_patch_loads_n=patches, hand_region_loads_n=hand[..., None]
    )
    rays = PatchRays(mesh, shot, 0, ball_radius=radius)
    gap = mesh.gaps(states[:, 1:44], on_loaded_step=rays, ball_radius=radius)
    report = timing(gap, hand, factor)
    parts = [row for side in rays.report().values() for row in side.values()]
    samples = sum(v["samples"] for v in parts)
    if not samples or samples != np.count_nonzero(patches > EPSILON_N):
        raise ValueError("Incomplete onset contact rays")
    return dict(
        **report,
        loaded_patch_rays=samples,
        separated_patch_rays=sum(v["positive"] for v in parts),
        min_radial_mm=min(v["minimum_mm"] for v in parts),
        max_radial_mm=max(v["maximum"]["mm"] for v in parts),
    )
