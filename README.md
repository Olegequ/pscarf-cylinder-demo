# P-SCARF Cylinder Wake Demo

**This initial release contains the core P-SCARF modules and a cylinder-wake example. We will release the full research workflow after the paper is published, including data preparation, experiment configurations, and evaluation scripts.**

P-SCARF reconstructs dense flow fields from sparse point measurements and predicts their time evolution. The reconstruction stage uses a nearest-sensor lift and a residual CNN with exact observation consistency in standardized coordinates. The evolution stage uses a pointwise temporal branch and two correlation-informed dilated spatial branches. Adaptive weights fuse their features, and a residual head predicts all future frames in a single call.

## Run the demo

From the repository root, using an environment with Python and pip:

```sh
python -m pip install -r requirements.txt
python demo.py
```

The default run uses 64 sensors and five epochs per stage on CPU. To run with 16 sensors on a CUDA-enabled PyTorch installation:

```sh
python demo.py --device cuda --sensors 16 --epochs 5
```

The script trains the reconstruction model, restores the parameters with the lowest validation MSE, and freezes the model. It then trains and selects the evolution model using those reconstructed histories and dense future targets. The shared training loss combines data MSE with centered spatial gradients, in-plane vorticity and componentwise velocity second moments. Normalization and spatial correlation scales come from the training partition.

The final inference example uses eight held-out sparse snapshots and produces four future fields at leads of 0.15–0.60 s. Training and inference run in memory. The script prints validation MSE and tensor shapes to the terminal.

## Cylinder wake data

`data/cylinder_wake.npz` contains the 100 available spanwise-averaged LES snapshots for a cylinder at `Re_D = 3900`. The source snapshots were linearly interpolated from a 200 × 200 grid to the 64 × 64 working grid. The included snapshots cover 0.00–14.85 s at 0.15 s intervals.

| Key | Contents |
| --- | --- |
| `fields` | Float32 array with shape `[100, 3, 64, 64]` in time, channel, y, x order. Channels are streamwise velocity `u`, transverse velocity `v`, and pressure `p`, in source units. |
| `x`, `y` | Working-grid coordinates in source units, each with length 64. |
| `time_s`, `dt_s` | Relative snapshot times and the sampling interval, in seconds. |

The demo uses chronological intervals `[0, 45)`, `[45, 65)`, and `[65, 100)` for training, validation, and test. Each temporal window stays within its own interval. The short record and training budget are intended to demonstrate the core workflow.

## Core modules

- `pscarf/model.py` contains point sampling, nearest-sensor lifting, sensor-consistent reconstruction, correlation-based support selection, and direct evolution. Its `predict` function accepts sparse history in source units with shape `[history, channels, sensor_rows, sensor_columns]` and returns dense history and future fields in source units. Use the sensor layout, normalization statistics, and evaluation-mode model parameters from the same training run.
- `pscarf/physics.py` contains the shared physical-feature loss for both stages.
- `demo.py` demonstrates the two-stage training and sparse-input inference workflow on the bundled cylinder wake.
