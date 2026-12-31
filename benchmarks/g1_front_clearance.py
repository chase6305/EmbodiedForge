"""Learn a conservative forward aim change for shallow descending entries.

Use the realised free-flight crossing as the target, just as in the inverse.
The teaching signal is the distance to the front capsule if the shot is
centred. Neither the realised trajectory nor ball properties are observed
during inference. Validation uses entire held-out pairs of simulated worlds.
"""

import numpy as np
import torch
from g1_pressure_loss import centered_clearance

from embodiedforge.basketball.ball_response import (
    CLEARANCE_MM,
    LEAD_GAIN,
    MAX_LEAD_MM,
    clearance_model,
)

SEED = 79622
ORDER = 4288
EPOCHS = 100
BATCH = 1024


def margin_mm(apex, final, radius_delta_mm):
    """The analytic distance assumes the nominal ball and velocities in m/s."""
    margin = centered_clearance(apex.numpy(), final[:, 78:80].numpy())[0]
    return torch.from_numpy(1000 * margin - radius_delta_mm).reshape(-1, 1)


def fit(response, paired, split, supplement=None, *, epochs=EPOCHS):
    """Fit on inputs and margin only. The two inverse labels are excluded."""
    width = response.inverse[0].in_features
    if (
        response.pressure is None
        or response.clearance is not None
        or epochs < 1
        or not 0 < split < len(paired)
        or paired.ndim != 4
        or paired.shape[1] != 2
        or paired.shape[-1] != width + 3
    ):
        raise ValueError("Expected pressure labels with a held-out set and a margin")
    train = paired[:split].flatten(0, 2)
    if supplement is not None:
        if supplement.shape[1:] != (1, *paired.shape[2:]) or not len(supplement):
            raise ValueError("Expected unpaired supplementary launches with margins")
        train = torch.cat((train, supplement.flatten(0, 2)))
    validation = paired[split:].flatten(0, 2)
    x = train[:, :width]
    center, scale = x.mean(0), x.std(0).clamp_min(0.09)
    x = ((x - center) / scale).contiguous()
    y = (train[:, -1:] - 40.0) / 10.0
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid flight clearance or encoder features")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = clearance_model(width)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, fused=True, weight_decay=0.012
    )
    generator = torch.Generator().manual_seed(ORDER)
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = (
            0.0015 * (1 + np.cos(np.pi * epoch / epochs)) + 0.00011
        )
        for idx in torch.randperm(len(x), generator=generator).split(BATCH):
            opt.zero_grad(set_to_none=True)
            labels = y[idx]
            error = model(x[idx]) - labels
            # Give extra weight to entries with <30 mm of centred clearance.
            loss = (error.square() * (1 + 2 * (-1.0 - labels).clamp(0, 2))).mean()
            loss.backward()
            opt.step()
        if (epoch + 1) % 20 == 0:
            print(f"clearance {epoch + 1}/{epochs}", flush=True)
    with torch.no_grad():
        # Fold the transform into the first and last linear layers so the
        # runtime takes inverse features and predicts directly in mm.
        model[0].weight.div_(scale)
        model[0].bias.sub_(model[0].weight @ center)
        model[-1].weight.mul_(10)
        model[-1].bias.mul_(10).add_(40)
        predicted = model(validation[:, :width]).flatten()
        target = validation[:, -1]
        error = (predicted - target).abs()
        if not torch.isfinite(error).all():
            raise ArithmeticError("Non-finite margin on held-out shots")
        response.enable_clearance()
        response.clearance.load_state_dict(model.state_dict())
        response.clearance.requires_grad_(False)
        return dict(
            model_seed=SEED,
            shuffle_seed=ORDER,
            epochs=epochs,
            training_examples=len(x),
            validation_examples=len(error),
            mae_mm=float(error.mean()),
            p95_abs_error_mm=float(torch.quantile(error, 0.95)),
            max_abs_error_mm=float(error.max()),
            validation_shallow=int((target < CLEARANCE_MM).sum()),
            predicted_shallow=int((predicted < CLEARANCE_MM).sum()),
            threshold_mm=CLEARANCE_MM,
            gain=LEAD_GAIN,
            max_lead_mm=MAX_LEAD_MM,
        )
