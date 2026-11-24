import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

import trident_x.utils as tu
from trident_x.utils import _sample_one_per_grouped_chunk


class FirstTrackModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        return inputs[:, 0, :] * self.scale


def _torch_mse(prediction, actuals, **kwargs):
    return (prediction - actuals).square().mean()


def _numpy_mse(prediction, actuals, **kwargs):
    return float(np.mean(np.square(prediction - actuals)))


class GroupedChunkSamplingTests(unittest.TestCase):
    def test_selects_one_from_each_time_chunk_per_group_including_remainder(self):
        indices = np.arange(11)
        groups = np.array(["A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "B"])
        times = np.array([5, 6, 1, 2, 3, 4, 2, 1, 4, 3, 5])

        np.random.seed(17)
        selected = _sample_one_per_grouped_chunk(
            indices, groups, times, chunk_size=2
        )

        self.assertEqual(selected.size, 6)
        for group in np.unique(groups):
            group_indices = indices[groups == group]
            ordered = group_indices[np.argsort(times[group_indices], kind="stable")]
            selected_for_group = selected[groups[selected] == group]
            for start in range(0, ordered.size, 2):
                chunk = ordered[start:start + 2]
                self.assertEqual(np.isin(selected_for_group, chunk).sum(), 1)

    def test_chunk_size_one_returns_every_index(self):
        indices = np.array([3, 0, 2, 1])
        groups = np.array(["A", "B", "A", "B"])
        times = np.array([2, 1, 1, 2])

        selected = _sample_one_per_grouped_chunk(
            indices, groups, times, chunk_size=1
        )

        np.testing.assert_array_equal(np.sort(selected), np.sort(indices))

    def test_rejects_nonpositive_chunk_size(self):
        with self.assertRaises(ValueError):
            _sample_one_per_grouped_chunk(
                np.array([0]), np.array(["A"]), np.array([0]), chunk_size=0
            )


class StandardTrainerOENTests(unittest.TestCase):
    def test_grouped_oen_selection_composes_with_mirror_augmentation(self):
        sample_ids = np.arange(1, 11, dtype=np.float32)
        inputs = np.zeros((10, 1, 2), dtype=np.float32)
        inputs[:, 0, 0] = sample_ids
        outputs = np.repeat(sample_ids[:, None], 2, axis=1)
        groups = np.array(["A", "B"] * 4 + ["validation"] * 2)
        times = np.arange(10)
        split = [np.arange(8), np.arange(8, 10)]
        observed_targets = []

        def loss(prediction, actuals, **kwargs):
            observed_targets.append(actuals.detach().cpu().numpy())
            return _torch_mse(prediction, actuals)

        with tempfile.TemporaryDirectory() as directory:
            tu.TridentTrainer(
                FirstTrackModel(),
                [inputs],
                outputs,
                Split=split,
                OEN_train=2,
                OEN_groups=groups,
                OEN_times=times,
                mirror=[0],
                loss_mode=[loss, {}],
                metrics_mode=[_numpy_mse, {}],
                smallest=True,
                batchsize=4,
                batchsize_infer=4,
                maxepochs=2,
                patience=2,
                pathname=str(Path(directory) / "oen-mirror"),
                statusprints=False,
            )

        selected_ids = np.unique(
            np.abs(np.concatenate(observed_targets, axis=0)[:, 0])
        ).astype(int)
        self.assertEqual(selected_ids.size, 4)
        selected_indices = selected_ids - 1
        for group in np.unique(groups[split[0]]):
            group_indices = split[0][groups[split[0]] == group]
            ordered = group_indices[np.argsort(times[group_indices], kind="stable")]
            selected_for_group = selected_indices[groups[selected_indices] == group]
            for start in range(0, ordered.size, 2):
                chunk = ordered[start:start + 2]
                self.assertEqual(np.isin(selected_for_group, chunk).sum(), 1)


if __name__ == "__main__":
    unittest.main()
