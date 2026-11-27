"""Sensor-consistent reconstruction and direct multi-frame evolution."""

import math

import torch
from torch import nn


class SensorOperator(nn.Module):
    """Point sampling and nearest-sensor lift on a regular Cartesian lattice."""

    def __init__(self, grid_shape, points_per_axis):
        super().__init__()
        height, width = grid_shape
        if not 2 <= points_per_axis <= min(height, width):
            raise ValueError("The sensor lattice must fit within the working grid")

        y = torch.linspace(0, height - 1, points_per_axis).round().long()
        x = torch.linspace(0, width - 1, points_per_axis).round().long()
        nearest_y = (torch.arange(height)[:, None] - y).abs().argmin(dim=1)
        nearest_x = (torch.arange(width)[:, None] - x).abs().argmin(dim=1)
        mask = torch.zeros(1, 1, height, width, dtype=torch.bool)
        mask[:, :, y[:, None], x[None, :]] = True
        self.register_buffer("y", y)
        self.register_buffer("x", x)
        self.register_buffer("nearest_y", nearest_y)
        self.register_buffer("nearest_x", nearest_x)
        self.register_buffer("mask", mask)

    def sample(self, fields):
        """Return [..., C, Ny, Nx] in ascending sensor-row and sensor-column order."""
        return fields[..., self.y[:, None], self.x[None, :]]

    def lift(self, measurements):
        """Return [..., C, H, W] by nearest-neighbor assignment."""
        return measurements[..., self.nearest_y[:, None], self.nearest_x[None, :]]


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
        )

    def forward(self, features):
        return features + 0.1 * self.body(features)


class SensorSR(nn.Module):
    """Apply the residual correction on unobserved grid nodes (Eqs. 4–7)."""

    def __init__(self, channels=3, width=24, blocks=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels + 3, width, 3, padding=1),
            nn.LeakyReLU(0.2),
            *[ResidualBlock(width) for _ in range(blocks)],
            nn.Conv2d(width, channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, lifted, mask):
        batch, _, height, width = lifted.shape
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=lifted.device, dtype=lifted.dtype),
            torch.linspace(-1, 1, width, device=lifted.device, dtype=lifted.dtype),
            indexing="ij",
        )
        coordinates = torch.stack((x, y)).expand(batch, -1, -1, -1)
        mask = mask.expand(batch, -1, -1, -1)
        inputs = torch.cat((lifted, mask.to(lifted.dtype), coordinates), dim=1)
        corrected = lifted + self.net(inputs)
        return torch.where(mask, lifted, corrected)


def correlation_supports(training_fields):
    """Return target widths and the x/y crossing lags (Eqs. 8–10)."""
    velocity = training_fields[:, :2]
    fluctuations = velocity - velocity.mean(dim=0, keepdim=True)
    grid_width = min(fluctuations.shape[-2:])
    if grid_width < 5:
        raise ValueError("Correlation supports require at least five nodes along each axis")

    crossing_lags = []
    for axis in (-1, -2):
        axis_size = fluctuations.shape[axis]
        for lag in range(1, axis_size // 2):
            left = fluctuations.narrow(axis, 0, axis_size - lag)
            right = fluctuations.narrow(axis, lag, axis_size - lag)
            energy = (left.square().sum() * right.square().sum()).sqrt()
            correlation = (left * right).sum() / (energy + 1e-12)
            if float(correlation) < math.exp(-1):
                break
        crossing_lags.append(lag)

    length = max(crossing_lags)
    widths = (
        min(grid_width, max(3, 1 + 2 * length)),
        min(grid_width, max(5, 1 + 4 * length)),
    )
    return widths, tuple(crossing_lags)


def dilation_schedule(target_width):
    """Use the shortest prefix reaching the target, or the entire pool."""
    dilations = []
    for dilation in (1, 2, 4, 8, 16):
        dilations.append(dilation)
        if 1 + 2 * sum(dilations) >= target_width:
            break
    return tuple(dilations)


def dilated_branch(input_channels, dilations):
    layers = []
    for dilation in dilations:
        layers.extend((
            nn.Conv2d(input_channels, 12, 3, padding=dilation, dilation=dilation),
            nn.ReLU(),
        ))
        input_channels = 12
    return nn.Sequential(*layers)


class Evolution(nn.Module):
    """Predict [B, Hf, C, H, W] from [B, Hi, C, H, W] in one call."""

    def __init__(self, channels, history, horizon, target_widths):
        super().__init__()
        self.channels = channels
        self.history = history
        self.horizon = horizon
        self.dilations = tuple(dilation_schedule(width) for width in target_widths)
        input_channels = channels * history
        self.pt = nn.Sequential(nn.Conv2d(input_channels, 12, 1), nn.ReLU())
        self.ds_i = dilated_branch(input_channels, self.dilations[0])
        self.ds_ii = dilated_branch(input_channels, self.dilations[1])
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(36, 18), nn.ReLU(), nn.Linear(18, 3),
        )
        self.head = nn.Sequential(
            nn.Conv2d(36, 48, 3, padding=1), nn.ReLU(),
            nn.Conv2d(48, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 24, 3, padding=1), nn.ReLU(),
            nn.Dropout(0.05), nn.Conv2d(24, channels * horizon, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, reconstructed, return_weights=False):
        batch, _, _, height, width = reconstructed.shape
        flattened = reconstructed.flatten(start_dim=1, end_dim=2)
        features = (self.pt(flattened), self.ds_i(flattened), self.ds_ii(flattened))
        weights = self.gate(torch.cat(features, dim=1)).softmax(dim=1)
        weighted = [feature * weights[:, i, None, None, None]
                    for i, feature in enumerate(features)]
        corrections = self.head(torch.cat(weighted, dim=1))
        future = reconstructed[:, -1:] + corrections.reshape(
            batch, self.horizon, self.channels, height, width
        )
        return (future, weights) if return_weights else future


@torch.inference_mode()
def predict(measurements, sensor, reconstruction, evolution, mean, std):
    """Reconstruct and forecast from [Hi, C, Ny, Nx] in source units.

    Pass the selected models in eval mode and the training mean and standard
    deviation as [1, C, 1, 1] tensors on the same device as the measurements.
    """
    expected = (evolution.history, evolution.channels, len(sensor.y), len(sensor.x))
    if tuple(measurements.shape) != expected:
        raise ValueError(f"Expected measurements of shape {expected}")
    standardized = (measurements - mean) / std
    dense = reconstruction(sensor.lift(standardized), sensor.mask)
    future = evolution(dense.unsqueeze(0))[0]
    return dense * std + mean, future * std + mean
