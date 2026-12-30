"""Damped least squares with a squared hinge for each soft contact limit.

Keep near-active inequalities until the inner solve. An ordinary Gauss-Newton
step that discards all inactive residuals can trade a small contact error
for a much larger error at the next tick. Recompute the active rows along
the step and minimize the resulting piecewise quadratic on that segment.
"""

import numpy as np
from g1_contact_loss import NormalEquations


class Local(NormalEquations):
    def __init__(self, n):
        super().__init__(n)
        self.j = []
        self.r = []

    def hinge(self, v, scale, j, margin):
        use = v > -margin
        if not use.any():
            return
        z = v[use] / scale
        clipped = np.maximum(z, 0)
        self.loss += float(clipped @ clipped)
        if self.gradient.size:
            self.j.append(j[use] / scale)
            self.r.append(z)

    def limit(self, z, maxval, scale, j, margin):
        self.hinge(np.abs(z) - maxval, scale, np.sign(z)[..., None] * j, margin)

    def add_world(self, b):
        self.loss += b.loss
        self.gram += b.gram
        self.gradient += b.gradient
        self.j.extend(b.j)
        self.r.extend(b.r)

    def derivative(self):
        return 2 * self.gradient + 2 * sum(
            j.T @ np.maximum(v, 0.0) for j, v in zip(self.j, self.r, strict=True)
        )

    def solve(self, damp, steps=40):
        if not np.isfinite(damp) or damp <= 0 or steps < 1 or not self.gradient.size:
            raise ValueError("Use a positive ridge and a nonempty tangent model")
        C = np.concatenate(self.j) if self.j else np.empty((0, self.gradient.size))
        r = np.concatenate(self.r) if self.r else np.empty(0)
        A = self.gram + np.eye(self.gradient.size) * damp
        b = self.gradient
        z = np.zeros_like(b)
        mask = r > 0
        initial = np.square(np.maximum(r, 0.0)).sum()
        f = 0.0
        for _ in range(steps):
            rows = C[mask]
            target = r[mask]
            model = A + rows.T @ rows
            p = np.linalg.solve(model, -(b + rows.T @ target))
            y = p - z
            u = C @ z + r
            v = C @ y
            g = (z @ A + b) @ y + v @ np.maximum(u, 0.0)
            if g >= -1.0e-10 * max(self.loss, 1.0):
                break
            # The derivative is monotone on the whole segment, including
            # the points at which a force or gap enters the active set.
            c = (A @ z + b) @ y
            h = (A @ y) @ y
            if c + h + v @ np.maximum(u + v, 0.0) <= 1.0e-12:
                alpha = 1.0
            else:
                lo, hi = 0.0, 1.0
                for _ in range(28):
                    a = 0.5 * (lo + hi)
                    if c + a * h + v @ np.maximum(u + v * a, 0.0) > 0.0:
                        hi = a
                    else:
                        lo = a
                alpha = 0.5 * (lo + hi)
            new = z + alpha * y
            slack = u + alpha * v
            val = (
                np.sum(np.maximum(slack, 0.0) ** 2) - initial + new @ (A @ new + 2 * b)
            )
            if val >= f - 1.0e-11 * max(self.loss, 1.0):
                break
            z = new
            f = val
            use = slack > 0.0
            if np.array_equal(mask, use):
                break
            mask = use
        return z, -(f - damp * (z @ z))
