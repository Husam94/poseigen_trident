# Trident

Trident is the neural-network design and training package in the [Poseigen ecosystem](https://github.com/Husam94/poseigen). It provides composable architecture generators, ready-to-use models, and tools for training and evaluating neural networks on sequence, signal, and other data.

## Installation

Requires Python 3.12 or newer. From the Helix repository root, install the local fork:

```bash
python -m pip install -e ./trident_x
```

This installs the `trident-x` distribution, imported as `trident_x`, separately
from the upstream `poseigen_trident` and `poseigen_mimic` packages. Other
projects can install the same checkout with
`python -m pip install -e /path/to/Helix/trident_x`.

## Package

Trident is organized into these modules:

- **`prongs`** provides the `Prong_X`, `Prong_Y`, `Prong_Z`, and `Prong_W` generators for building configurable neural-network modules.
- **`preass`** provides pre-assembled architectures, including `SimpNet`, `StandardNN`, `RegularNN`, `ChampionNN`, and `CycleNN`, as well as truncated and dual-input variants.
- **`mimic`** provides the `Mimic` and `Dual_Mimic` sequence models.
- **`custom_metrics`** provides `BoundedConfAError`, a confidence-weighted
  regression loss with a wrong-sign penalty for `(prediction, confidence)`
  model outputs.
- **`recur`** provides the per-track recurrent `Recur` model.
- **`utils`** provides training, prediction, feature extraction, evaluation, and data utilities, including:
  - `TridentTrainer` for training with validation, optional batch flipping, weighting, grouped time-ordered one-in-N sampling, and mirror augmentation.
  - `TridentTrainer_BW` for bin-aware training with weighting and epoch sampling.
  - `TridentTrainer_X` for bin-aware training with optional per-group, time-ordered one-in-N sampling. Pass aligned `OEN_groups` and `OEN_times` arrays when using `OEN_train` or `OEN_eval`.
  - `TridentPredictor`, attention-pooling layers, and binned loss functions.
  - `TridentCanScorer` and `TridentCanRepeater` for evaluation workflows with [poseigen_compass](https://github.com/Husam94/poseigen_compass).
  - Synthetic data generation and other model utilities.

For background on binning and epoch sampling, see the [Binning Methods preprint](https://www.biorxiv.org/content/10.1101/2025.06.26.66188).

## Integrations

- [poseigen_seaside](https://github.com/Husam94/poseigen_seaside) provides shared utilities and metrics.
- [poseigen_binmeths](https://github.com/Husam94/poseigen_binmeths) provides binning and sampling utilities used by Trident's training workflows.
- [poseigen_compass](https://github.com/Husam94/poseigen_compass) supports candidate search and evaluation.
- [poseigen_oyster](https://github.com/Husam94/poseigen_oyster) builds additional sequence models using Trident.

## Usage

Import the architecture and training utilities you need:

```python
import trident_x.preass as preass
import trident_x.prongs as prongs
import trident_x.utils as tu
```

After preparing a model, inputs, targets, and train/validation indices, train with `TridentTrainer`:

```python
metrics = tu.TridentTrainer(
    model,
    inps,
    out,
    Split=[train_indices, validation_indices],
    maxepochs=100,
)
```

`TridentTrainer` and `TridentTrainer_BW` also accept `mirror=True` to negate every
input track, or `mirror=[...]` to negate selected zero-based input track indices.
Each mirrored example has all output tracks negated. Training mirrors are shuffled
with the epoch's selected examples; validation metrics include both original and
mirrored examples.

`TridentTrainer` accepts `OEN_train=N` with aligned `OEN_groups` and `OEN_times`
to select one randomly chosen sample from each consecutive time-ordered chunk of
N samples within each group on every training epoch.