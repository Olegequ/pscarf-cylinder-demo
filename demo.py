"""Train the two P-SCARF stages and run one direct cylinder-wake prediction."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pscarf.model import Evolution, SensorOperator, SensorSR, correlation_supports, predict
from pscarf.physics import training_loss


DATA = Path(__file__).resolve().parent / "data" / "cylinder_wake.npz"
HISTORY, HORIZON = 8, 4
TRAIN_END, VALIDATION_END = 45, 65
BATCH_SIZE = 16


def load_cylinder(device):
    with np.load(DATA, allow_pickle=False) as data:
        fields = torch.from_numpy(data["fields"]).to(device)
        dx = float(np.diff(data["x"]).mean())
        dy = float(np.diff(data["y"]).mean())
        dt = float(data["dt_s"])
    return fields, dx, dy, dt


def fit_stage(name, model, train_indices, val_indices, batch_pair, epochs, dx, dy, std):
    """Optimize physical-feature loss and restore the minimum validation-MSE state."""
    device = std.device
    use_amp = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_batches = DataLoader(train_indices, batch_size=BATCH_SIZE, shuffle=True)
    val_batches = DataLoader(val_indices, batch_size=BATCH_SIZE)
    best_mse = float("inf")
    best_parameters = None
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for indices in train_batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                prediction, reference = batch_pair(indices.to(device))
                loss = training_loss(prediction, reference, std, dx, dy)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name} training loss is non-finite")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        total_mse = 0.0
        with torch.no_grad():
            for indices in val_batches:
                prediction, reference = batch_pair(indices.to(device))
                total_mse += float((prediction - reference).square().mean()) * len(indices)
        val_mse = total_mse / len(val_indices)
        if not np.isfinite(val_mse):
            raise FloatingPointError(f"{name} validation MSE is non-finite")
        if val_mse < best_mse:
            best_mse = val_mse
            best_parameters = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(f"{name} epoch {epoch:3d} | validation MSE {val_mse:.6f}", flush=True)
        if stale_epochs >= 100:
            break

    model.load_state_dict(best_parameters)
    model.eval()


def run(device, epochs, sensor_side, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    fields, dx, dy, dt = load_cylinder(device)
    _, channels, height, width = fields.shape
    training = fields[:TRAIN_END]
    mean = training.mean(dim=(0, 2, 3), keepdim=True)
    std = training.std(dim=(0, 2, 3), correction=1, keepdim=True).clamp_min(1e-6)
    # Until both stages have been selected, only training and validation fields are used.
    fields_normalized = (fields[:VALIDATION_END] - mean) / std
    widths, crossing_lags = correlation_supports(fields_normalized[:TRAIN_END])
    sensor = SensorOperator((height, width), sensor_side).to(device)
    reconstruction = SensorSR(channels).to(device)

    def reconstruction_pair(indices):
        reference = fields_normalized[indices]
        lifted = sensor.lift(sensor.sample(reference))
        return reconstruction(lifted, sensor.mask), reference

    fit_stage(
        "SR", reconstruction, torch.arange(TRAIN_END),
        torch.arange(TRAIN_END, VALIDATION_END), reconstruction_pair, epochs, dx, dy, std,
    )
    reconstruction.requires_grad_(False)
    with torch.no_grad():
        dense_history = torch.cat([
            reconstruction_pair(indices)[0]
            for indices in torch.arange(VALIDATION_END, device=device).split(BATCH_SIZE)
        ])

    evolution = Evolution(channels, HISTORY, HORIZON, widths).to(device)
    offsets = torch.arange(-HISTORY, HORIZON, device=device)

    def forecast_pair(indices):
        window = indices[:, None] + offsets
        histories = dense_history[window[:, :HISTORY]]
        reference = fields_normalized[window[:, HISTORY:]]
        return evolution(histories), reference

    # Each index is the first future frame. Select windows wholly inside each partition.
    fit_stage(
        "Evolution", evolution, torch.arange(HISTORY, TRAIN_END - HORIZON + 1),
        torch.arange(TRAIN_END + HISTORY, VALIDATION_END - HORIZON + 1),
        forecast_pair, epochs, dx, dy, std,
    )

    # First complete test window. The demonstration passes only its observed history.
    measurements = sensor.sample(fields[VALIDATION_END:VALIDATION_END + HISTORY])
    dense, future = predict(measurements, sensor, reconstruction, evolution, mean, std)
    torch.testing.assert_close(sensor.sample(dense), measurements, atol=2e-6, rtol=1e-6)
    if not torch.isfinite(dense).all() or not torch.isfinite(future).all():
        raise FloatingPointError("Non-finite reconstructed or predicted field")

    print(f"Training x/y correlation lags {crossing_lags} | target widths {widths}")
    print(f"DS-I / DS-II dilations {evolution.dilations}")
    print(f"Sparse history {tuple(measurements.shape)} | reconstruction {tuple(dense.shape)}")
    print(f"Direct forecast {tuple(future.shape)} | final lead {HORIZON * dt:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5, help="maximum epochs per stage")
    parser.add_argument("--sensors", type=int, choices=(16, 64, 256, 1024), default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    run(torch.device(args.device), args.epochs, int(args.sensors**0.5), args.seed)


if __name__ == "__main__":
    main()
