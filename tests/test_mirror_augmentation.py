import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

import poseigen_seaside.metrics as mex
import trident_x.utils as tu
from trident_x.utils import _mirror_inputs, _normalize_mirror


class FirstTrackModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        return inputs[:, 0, :] * self.scale


class ScalarTrackModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        return (
            inputs[:, 0, :]
            .unsqueeze(-1)
            .unsqueeze(-1)
            * self.scale
        )


def _torch_mse(prediction, actuals, **kwargs):
    return (prediction - actuals).square().mean()


def _numpy_mse(prediction, actuals, **kwargs):
    return float(np.mean(np.square(prediction - actuals)))


class MirrorInputTests(unittest.TestCase):
    def test_mirrors_all_tracks_or_selected_track(self):
        inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

        all_mirrored = _mirror_inputs([inputs], _normalize_mirror(True, [inputs]))[0]
        selected_mirrored = _mirror_inputs(
            [inputs], _normalize_mirror([1], [inputs])
        )[0]

        torch.testing.assert_close(all_mirrored, -inputs)
        expected = inputs.clone()
        expected[:, 1] *= -1
        torch.testing.assert_close(selected_mirrored, expected)

    def test_rejects_invalid_track_indices(self):
        inputs = torch.zeros((2, 3, 4))

        with self.assertRaises(ValueError):
            _normalize_mirror([3], [inputs])
        with self.assertRaises(ValueError):
            _normalize_mirror([1, 1], [inputs])
        with self.assertRaises(TypeError):
            _normalize_mirror((1,), [inputs])


class TrainerMirrorTests(unittest.TestCase):
    def setUp(self):
        self.inputs = np.arange(36, dtype=np.float32).reshape(6, 2, 3) / 10
        self.outputs = self.inputs[:, 0, :].copy()
        self.split = [np.arange(4), np.arange(4, 6)]

    def test_trident_trainer_mirrors_validation_with_flip_augmentation(self):
        validation_batch_sizes = []
        validation_targets = []
        training_targets = []

        def metric(prediction, actuals):
            validation_batch_sizes.append(prediction.shape[0])
            validation_targets.append(actuals.copy())
            return _numpy_mse(prediction, actuals)

        def loss(prediction, actuals):
            training_targets.append(actuals.detach().cpu().numpy())
            return _torch_mse(prediction, actuals)

        with tempfile.TemporaryDirectory() as directory:
            metrics = tu.TridentTrainer(
                FirstTrackModel(),
                [self.inputs],
                self.outputs,
                Split=self.split,
                flips=[(2,)],
                mirror=[0],
                loss_mode=[loss, {}],
                metrics_mode=[metric, {}],
                smallest=True,
                batchsize=2,
                batchsize_infer=2,
                maxepochs=2,
                patience=2,
                trainmetrics=False,
                pathname=str(Path(directory) / "standard"),
                statusprints=False,
            )

        self.assertEqual(validation_batch_sizes, [4 * len(self.split[1])])
        self.assertTrue(np.isfinite(metrics["Validation"][-1]))
        augmented_validation_targets = validation_targets[-1].reshape(-1)
        np.testing.assert_array_equal(
            np.sort(augmented_validation_targets),
            np.sort(-augmented_validation_targets),
        )
        augmented_targets = np.concatenate(training_targets, axis=0)
        np.testing.assert_array_equal(
            np.sort(augmented_targets.reshape(-1)),
            np.sort(-augmented_targets.reshape(-1)),
        )

    def test_trident_trainer_bw_mirrors_validation_with_flip_augmentation(self):
        validation_batch_sizes = []
        validation_targets = []
        training_targets = []

        def metric(prediction, actuals, weights=None):
            validation_batch_sizes.append(prediction.shape[0])
            validation_targets.append(actuals.detach().cpu().numpy())
            return (prediction - actuals).square().mean()

        def loss(prediction, actuals, **kwargs):
            training_targets.append(actuals.detach().cpu().numpy())
            return _torch_mse(prediction, actuals)

        out_bind = np.zeros((len(self.outputs), 1), dtype=np.int64)
        with tempfile.TemporaryDirectory() as directory:
            metrics = tu.TridentTrainer_BW(
                FirstTrackModel(),
                [self.inputs],
                self.outputs,
                out_bind=out_bind,
                Split=self.split,
                flips=[(2,)],
                mirror=[0],
                loss_mode=[loss, {}],
                metrics_mode=[metric, {}],
                smallest=True,
                batchsize=2,
                batchsize_infer=2,
                maxepochs=2,
                patience=2,
                trainmetrics=False,
                pathname=str(Path(directory) / "bin-aware"),
                statusprints=False,
            )

        self.assertEqual(validation_batch_sizes, [4 * len(self.split[1])])
        self.assertTrue(np.isfinite(metrics["Validation"][-1]))
        augmented_validation_targets = validation_targets[-1].reshape(-1)
        np.testing.assert_array_equal(
            np.sort(augmented_validation_targets),
            np.sort(-augmented_validation_targets),
        )
        augmented_targets = np.concatenate(training_targets, axis=0)
        np.testing.assert_array_equal(
            np.sort(augmented_targets.reshape(-1)),
            np.sort(-augmented_targets.reshape(-1)),
        )

    def test_trident_trainer_x_mirrors_with_unchanged_bin_bindings(self):
        targets = np.asarray(
            [1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5],
            dtype=np.float32,
        ).reshape(-1, 1, 1, 1)
        inputs = np.zeros((len(targets), 2, 1), dtype=np.float32)
        inputs[:, 0, 0] = targets[:, 0, 0, 0]
        inputs[:, 1, 0] = np.arange(len(targets), dtype=np.float32)
        out_bind = np.asarray([0, 0, 0, 1, 0, 0, 1], dtype=np.int64).reshape(
            -1, 1, 1, 1
        )
        split = [np.arange(4), np.arange(4, len(targets))]
        train_batches = []
        validation_batches = []

        def loss(prediction, actuals, weights=None, **kwargs):
            train_batches.append((
                actuals.detach().cpu().numpy(),
                weights.detach().cpu().numpy(),
            ))
            return mex.AError(prediction, actuals, weights=weights, expo=2)

        def metric(prediction, actuals, weights=None, **kwargs):
            validation_batches.append((
                actuals.detach().cpu().numpy(),
                weights.detach().cpu().numpy(),
            ))
            return mex.AError(prediction, actuals, weights=weights, expo=2)

        with tempfile.TemporaryDirectory() as directory:
            metrics = tu.TridentTrainer_X(
                ScalarTrackModel(),
                [inputs],
                targets,
                out_bind=out_bind,
                Split=split,
                mirror=[0],
                loss_mode=[loss, {}],
                metrics_mode=[metric, {}],
                smallest=True,
                batchsize=8,
                batchsize_infer=3,
                maxepochs=2,
                patience=2,
                trainmetrics=False,
                pathname=str(Path(directory) / "bin-aware-mirror"),
                statusprints=False,
                seed=7,
            )

        self.assertTrue(np.isfinite(metrics["Validation"][-1]))
        self.assertEqual(len(train_batches), 1)
        training_targets, training_weights = train_batches[0]
        np.testing.assert_array_equal(
            np.sort(training_targets[:, 0, 0, 0]),
            np.sort(np.concatenate((targets[:4, 0, 0, 0], -targets[:4, 0, 0, 0]))),
        )
        for value in np.abs(targets[:4, 0, 0, 0]):
            matched_weights = training_weights[
                np.isclose(np.abs(training_targets[:, 0, 0, 0]), value),
                0,
                0,
                0,
            ]
            self.assertEqual(matched_weights.size, 2)
            self.assertAlmostEqual(float(matched_weights[0]), float(matched_weights[1]))

        self.assertEqual(len(validation_batches), 1)
        validation_targets, validation_weights = validation_batches[0]
        np.testing.assert_array_equal(
            validation_targets[3:, 0, 0, 0],
            -validation_targets[:3, 0, 0, 0],
        )
        np.testing.assert_array_equal(validation_weights[3:], validation_weights[:3])


if __name__ == "__main__":
    unittest.main()
