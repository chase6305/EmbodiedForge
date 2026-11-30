"""Independent CPU orthographic renderer for the portable point-reach scene."""

import numpy as np

from embodiedforge.core import (
    Array,
    Capabilities,
    Config,
    RenderBatch,
    SceneSpec,
    SceneUpdate,
)

_TARGET_RADIUS = 0.10
_DIRECT_DEPTH_MIN_PIXELS = 4 * 1024 * 1024


class NullRenderer:
    """No image output; useful when only state observations are requested."""

    capabilities = Capabilities()

    def build(self, scene: SceneSpec, config: Config) -> None:
        self.config, self.scene = config, scene

    def sync(self, update: SceneUpdate) -> None:
        self.state = update.state
        self.entities = update.entities

    def render(self, ids: Array) -> RenderBatch:
        return RenderBatch(
            {}, self.state.time[ids].copy(), self.state.version[ids].copy()
        )

    def close(self) -> None:
        pass


class RasterRenderer(NullRenderer):
    """Debug planar disks, not photorealistic robot training imagery.

    Orthographic top-down camera at z=2. Objects are represented as flat disks
    on z=0; depth is 2m on foreground, 0 on background. IDs: agent=1, target=2.
    """

    capabilities = Capabilities(
        channels=frozenset({"rgb", "depth", "instance_id", "semantic_id"}),
        required_entities=frozenset({"agent", "target"}),
    )

    def build(self, scene: SceneSpec, config: Config) -> None:
        super().build(scene, config)
        s = config.image_size
        coord = (np.arange(s) + 0.5) * 3 / s - 1.5
        # Squared distances are separable: broadcast two axes only when adding.
        # This avoids computing each axis's difference/square S times per frame.
        self.x, self.y = coord[None, :], -coord[:, None]
        self.palette = np.array(
            [[20, 24, 32], [70, 155, 255], [65, 210, 120]], dtype=np.uint8
        )

    def _disk_width(self, radius: float) -> int:
        size = self.config.image_size
        return min(size, int(np.ceil(2 * min(radius, 3) * size / 3)) + 3)

    def _disk_pixels(
        self, positions: Array, radius: float
    ) -> Array | tuple[Array, Array, Array]:
        size = self.config.image_size
        width = self._disk_width(radius)
        if len(positions) * size**2 < 65536 or width * 2 >= size:
            return (
                (self.x[None] - positions[:, 0, None, None]) ** 2
                + (self.y[None] - positions[:, 1, None, None]) ** 2
            ) <= radius**2
        # Bound the work to each disk's pixel rectangle. Expand by a pixel on
        # either side before the original distance test, including tangent
        # pixels despite rounding in the rectangle bounds. Large disks and
        # small images use the cheaper full-frame broadcast above.
        coord = self.x[0]
        bounds = np.asarray(
            positions, dtype=np.result_type(positions.dtype, np.float64)
        )
        offsets = np.arange(width)
        x0 = np.clip(np.searchsorted(coord, bounds[:, 0] - radius) - 1, 0, size - width)
        y0 = np.clip(
            np.searchsorted(coord, -bounds[:, 1] - radius) - 1, 0, size - width
        )
        xs, ys = x0[:, None] + offsets, y0[:, None] + offsets
        mask = (
            (coord[xs][:, None, :] - positions[:, 0, None, None]) ** 2
            + (-coord[ys][:, :, None] - positions[:, 1, None, None]) ** 2
        ) <= radius**2
        row, y, x = np.nonzero(mask)
        return row, ys[row, y], xs[row, x]

    def render(self, ids: Array) -> RenderBatch:
        s = self.config.image_size
        channels = self.config.channels
        shape = (len(ids), 1, s, s)
        segmentation = "instance_id" in channels or "semantic_id" in channels
        wants_depth = "depth" in channels
        # Write large depth images at disk pixels when each disk rectangle
        # occupies at most one eighth of the image width.
        paint_depth = (
            wants_depth
            and not segmentation
            and len(ids) * s**2 >= _DIRECT_DEPTH_MIN_PIXELS
            and self._disk_width(max(_TARGET_RADIUS, self.scene.radius)) * 8 <= s
        )
        labels = None
        if segmentation or wants_depth:
            labels = np.zeros(shape, dtype=np.int32 if segmentation else bool)
        depth = np.zeros(shape, dtype=np.float32) if paint_depth else None
        rgb = rgb_pixels = None
        if "rgb" in channels:
            rgb = np.empty((*shape, 3), dtype=np.uint8)
            # Assign each three-byte RGB pixel as one element in either mask
            # path. The returned image still owns its uint8 storage.
            rgb_pixels = rgb.view("V3").reshape(shape)[:, 0]
            colors = np.ascontiguousarray(self.palette).view("V3").ravel()
            if len(ids):
                # Broadcast one contiguous background row across all frames.
                rows = rgb.reshape(-1, 3 * s)
                rows[0].reshape(s, 3)[:] = self.palette[0]
                rows[1:] = rows[0]
        for entity, positions, radius in (
            (2, self.entities["target"], _TARGET_RADIUS),
            (1, self.entities["agent"], self.scene.radius),
        ):
            pixels = self._disk_pixels(positions[ids], radius)
            if labels is not None:
                labels[:, 0][pixels] = entity
            if depth is not None:
                depth[:, 0][pixels] = 2
            if rgb_pixels is not None:
                rgb_pixels[pixels] = colors[entity]
            del pixels
        values = {"rgb": rgb, "instance_id": labels, "semantic_id": labels}
        if "instance_id" in channels and "semantic_id" in channels:
            values["semantic_id"] = labels.copy()
        if wants_depth:
            depth_valid = labels != 0 if segmentation else labels
            values["depth"] = (
                depth
                if depth is not None
                else np.multiply(depth_valid, 2, dtype=np.float32)
            )
        images = {channel: values[channel] for channel in channels}
        if "depth" in images:
            images["depth_valid"] = depth_valid
        return RenderBatch(
            images,
            self.state.time[ids].copy(),
            self.state.version[ids].copy(),
            {
                "model": "orthographic",
                "bounds_xy": [-1.5, 1.5, -1.5, 1.5],
                "meters_per_pixel": 3 / s,
                "depth": "optical_z_meters",
                "T_world_camera": [
                    [1, 0, 0, 0],
                    [0, -1, 0, 0],
                    [0, 0, -1, 2],
                    [0, 0, 0, 1],
                ],
                "ids": {"background": 0, "agent": 1, "target": 2},
            },
        )
