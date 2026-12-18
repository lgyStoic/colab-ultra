"""Spatial grids for tensors with trailing H,W axes. All coordinates are half-open."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class TileSpec:
    top: int
    left: int
    height: int
    width: int

    def crop(self, tensor):
        return tensor[..., self.top:self.top + self.height, self.left:self.left + self.width]


def _starts(length, size, overlap):
    end = max(0, length - size)
    return (*range(0, end, size - overlap), end)


@dataclass(frozen=True)
class GridSpec:
    """A row-major grid with square tiles, clipped on canvases smaller than a tile."""
    height: int
    width: int
    tile_size: int
    overlap: int = 0

    def __post_init__(self):
        if min(self.height, self.width) < 1 or not 0 <= self.overlap < self.tile_size:
            raise ValueError("Expected positive dimensions and 0 <= overlap < tile_size")

    def scaled(self, factor):
        return GridSpec(self.height * factor, self.width * factor,
                        self.tile_size * factor, self.overlap * factor)

    def _axes(self):
        return (_starts(n, self.tile_size, self.overlap) for n in (self.height, self.width))

    def tiles(self):
        rows, cols = self._axes()
        for y in rows:
            for x in cols:
                yield TileSpec(y, x, min(self.height, self.tile_size), min(self.width, self.tile_size))


class SpatialNoise:
    """Draw once on the host so adjacent tiles see identical noise in their overlap."""
    def __init__(self, shape, seed, *, dtype=torch.float32):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.tensor = torch.randn(shape, generator=generator, device="cpu", dtype=dtype)

    def tile(self, spec):
        return spec.crop(self.tensor)


def extract_tiles(tensor, grid):
    """Yield views in the order expected by blend_tiles."""
    if tensor.shape[-2:] != (grid.height, grid.width):
        raise ValueError("Tensor spatial dimensions differ from the grid")
    return (spec.crop(tensor) for spec in grid.tiles())


def _axis_weights(starts, length, method, device):
    weights = []
    for i, start in enumerate(starts):
        w = torch.ones(length, device=device, dtype=torch.float32)
        for neighbor in (i - 1, i + 1):
            if not 0 <= neighbor < len(starts):
                continue
            n = length - abs(starts[neighbor] - start)
            if n > 0:
                ramp = torch.arange(1, n + 1, device=device, dtype=w.dtype) / (n + 1)
                if method == "cosine":
                    ramp = (1 - torch.cos(math.pi * ramp)) * 0.5
                if neighbor < i:
                    w[:n] *= ramp
                else:
                    w[-n:] *= ramp.flip((0,))
        weights.append(w)
    return weights


def blend_tiles(tiles, grid, *, method="cosine"):
    """Stream tiles into a normalized float32 accumulator using actual edge overlaps."""
    if method not in ("cosine", "linear"):
        raise ValueError("Expected cosine or linear feathering")
    rows, cols = grid._axes()
    total = None
    for i, (tile, spec) in enumerate(zip(tiles, grid.tiles(), strict=True)):
        if tile.shape[-2:] != (spec.height, spec.width) or not tile.is_floating_point():
            raise ValueError("Expected a floating tensor matching the tile extent")
        if total is None:
            dtype = tile.dtype
            total = tile.new_zeros((*tile.shape[:-2], grid.height, grid.width), dtype=torch.float32)
            norm = total.new_zeros((grid.height, grid.width))
            wy = _axis_weights(rows, spec.height, method, tile.device)
            wx = _axis_weights(cols, spec.width, method, tile.device)
        if tile.shape[:-2] != total.shape[:-2]:
            raise ValueError("Inconsistent leading tile dimensions")
        row, col = divmod(i, len(cols))
        weight = wy[row][:, None] * wx[col]
        spec.crop(total).addcmul_(tile.float(), weight)
        spec.crop(norm).add_(weight)
    return total.div_(norm).to(dtype)


def color_stats(image):
    """Per-channel mean and population standard deviation over both spatial axes."""
    std, mean = torch.std_mean(image.float(), dim=(-2, -1), correction=0, keepdim=True)
    return mean, std


def apply_global_grading(image, reference_stats, strength=1.0):
    """Match global channel statistics once after blending. Strength is in [0, 1]."""
    if not 0 <= strength <= 1:
        raise ValueError("Grading strength must be between 0 and 1")
    mean, std = color_stats(image)
    ref_mean, ref_std = (x.to(mean) for x in reference_stats)
    matched = (image.float() - mean) * (ref_std / std.clamp_min(1e-6)) + ref_mean
    return torch.lerp(image.float(), matched, strength).to(image.dtype)
