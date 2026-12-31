"""Fit the G1 aim residual after a change in physical finger contacts."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from g1_pressure_inverse import _fold
from g1_pressure_loss import centered_clearance


@dataclass(frozen=True)
class Schedule:
    epochs: int
    gain: float
    rate: float
    lead_mm: float = 9.5
    keep_difference: float = 0.04


SCHEDULES = (
    Schedule(44, 0.965, 0.00043),
    Schedule(37, 0.86, 0.00021),
    Schedule(34, 0.9, 0.00019, lead_mm=10.25),
)


def weighted_indices(margin, swept):
    """Repeat rare training events in a fixed order, never at inference."""
    if (
        margin.ndim != 1
        or margin.shape != swept.shape
        or not len(margin)
        or not np.isfinite(margin).all()
        or not np.isfinite(swept).all()
    ):
        raise ValueError("Expected paired finite gate and flight margins")
    order = [np.arange(len(margin))]
    for condition, repeats in ((margin < 11, 2), (swept < 5.5, 3), (swept < 2, 4)):
        order.extend([np.flatnonzero(condition)] * repeats)
    return np.concatenate(order)


@torch.no_grad()
def labels(actor, rows, settings):
    """Convert native trajectory error into bounded centimetre-scale head targets.

    A shallow descent needs extra forward allowance. Only the supervision
    uses the measured radius and simulated flight. The inputs to both heads
    remain the pre-release encoder features and the requested position.
    """
    r = actor.ball_response
    out = []
    for k in range(0, len(rows), 1024):
        a = rows[k : k + 1024]
        obs = torch.from_numpy(np.column_stack((a["target"], a["angles"])))
        u = obs[:, 2:] - actor.center
        raw, mm, shift = r.observe(u)
        x, _, _ = r.inverse_features(actor, obs[:, :2], u, obs[:, 2:] - shift, raw, mm)
        amt = r.blend(raw, x)
        e = r.inverse(x)
        n = r.nominal(x)
        combined = r.combine(n, e, amt)
        aim = actor.corrected_aim(obs)
        diff = torch.from_numpy(a["target"] - a["crossing"])
        minimum = (
            1000 * centered_clearance(a["apex_m"], a["horizontal_velocity"])[0]
            - a["shift"][:, 0]
        )
        diff[:, 0] += torch.from_numpy(
            np.minimum(12, np.maximum(settings.lead_mm - minimum, 0) * 1.22) * 0.001
        )
        delta = settings.gain * diff + 0.8 * (actor.applied_aim(aim) - aim)
        delta.clamp_(-0.052, 0.052)
        label = combined + 100 * delta
        nom = torch.from_numpy((a["shift"] == 0).all(1)[:, None].astype(float))
        out.append([v.float() for v in (x, label, amt, nom, n, e)])
    return [torch.cat(z) for z in zip(*out, strict=True)]


def normalize(model, x):
    center = x.mean(0)
    scale = 1 / x.std(0).clamp(0.08, 4.0)
    with torch.no_grad():
        f = deepcopy(model).float()
        f[0].bias.add_(f[0].weight @ center)
        f[0].weight.div_(scale)
        f.requires_grad_(True)
        h = f((x[:32] - center) * scale)
        np.testing.assert_allclose(
            h.numpy(), model(x[:32].double()).numpy(), atol=6.0e-5, rtol=0
        )
    return f, center, scale


def fit(r, samples, settings):
    """Fine-tune both heads jointly, then absorb the affine input change."""
    epochs = settings.epochs
    x, target, rate, nominal, n0, e0 = samples
    n, mu, scale = normalize(r.nominal, x)
    e, _, _ = normalize(r.inverse, x)
    y = (x - mu) * scale
    rng = torch.Generator().manual_seed(2768329)
    opt = torch.optim.AdamW(
        [*n.parameters(), *e.parameters()],
        lr=settings.rate,
        weight_decay=0.009,
        fused=True,
    )

    def loss(i):
        nn = n(y[i])
        ee = e(y[i])
        t = target[i]
        pred = r.combine(nn, ee, rate[i])

        def robust(z, beta=0.57):
            # Lag the robust weights for one backward pass.
            q = z.square().sum(1, keepdim=True)
            return q * (1 + q.detach() / beta**2).rsqrt()

        return (
            robust(pred - t)
            + 0.35 * robust(ee - t)
            + 0.45 * nominal[i] * robust(nn - t)
            + settings.keep_difference * robust(nn - ee - (n0[i] - e0[i]))
        ).mean()

    history = []
    nominal_heads = []
    inverse_heads = []

    def pack(model):
        return (
            torch.nn.utils.parameters_to_vector(model.parameters())
            .detach()
            .numpy()
            .copy()
        )

    for epoch in range(epochs + 1):
        if epoch:
            opt.param_groups[0]["lr"] = settings.rate * (
                0.058 + 0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs))
            )
            for i in torch.randperm(len(x), generator=rng).split(1024):
                opt.zero_grad(set_to_none=True)
                z = loss(i)
                z.backward()
                opt.step()
        if epoch in (0, 1, 3, 8, epochs) or epoch % 14 == 0:
            with torch.no_grad():
                pred = torch.cat(
                    [
                        r.combine(n(y[i]), e(y[i]), rate[i])
                        for i in torch.arange(len(x)).split(2048)
                    ]
                )
                err = torch.linalg.vector_norm((pred - target) * 10, dim=1)

                if not torch.isfinite(err).all():
                    raise ArithmeticError("Invalid aim calibration")
                item = dict(
                    epoch=epoch,
                    mean_mm=float(err.mean()),
                    nominal_mm=float(err[nominal[:, 0] > 0].mean()),
                    p95_mm=float(err.quantile(0.95)),
                    peak_mm=float(err.max()),
                )
                history.append(item)
                print("Aim error to supervision", item, flush=True)

                def snapshot(current, original, epoch):
                    return pack(
                        _fold(deepcopy(current).double(), scale.double(), mu.double())
                        if epoch
                        else original
                    )

                nominal_heads.append(snapshot(n, r.nominal, epoch))
                inverse_heads.append(snapshot(e, r.inverse, epoch))
    return history, dict(
        nominal=np.stack(nominal_heads), inverse=np.stack(inverse_heads)
    )


@torch.no_grad()
def restore(response, parameters, index):
    """Load a calibrated pair without altering controller structure or features."""
    for name in ("nominal", "inverse"):
        head = getattr(response, name)
        flat = parameters[name][index]
        count = sum(p.numel() for p in head.parameters())
        if (
            flat.shape != (count,)
            or flat.dtype != np.float64
            or not np.isfinite(flat).all()
        ):
            raise ValueError("Invalid stored aim weights")
        torch.nn.utils.vector_to_parameters(
            torch.from_numpy(flat.copy()), head.parameters()
        )
