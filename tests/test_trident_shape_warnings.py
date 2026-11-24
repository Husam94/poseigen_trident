import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

import trident_x.utils as tu


class ShapeMismatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = nn.Linear(2, 2)

    def forward(self, inputs):
        return self.output(inputs[:, 0, :]).unsqueeze(1)


def _loss(prediction, actuals, **kwargs):
    return (prediction[..., 0] - actuals[..., 0]).square().mean()


def _metric(prediction, actuals, **kwargs):
    if torch.is_tensor(prediction):
        return (prediction[..., 0] - actuals[..., 0]).square().mean()
    return float(np.mean(np.square(prediction[..., 0] - actuals[..., 0])))


class TrainerShapeWarningTests(unittest.TestCase):
    def setUp(self):
        self.inputs = np.ones((8, 1, 2), dtype=np.float32)
        self.outputs = np.ones((8, 1, 1), dtype=np.float32)
        self.split = [np.arange(6), np.arange(6, 8)]
        self.out_bind = np.zeros((8, 1), dtype=np.int64)

    def assert_warns_once(self, trainer, **trainer_kwargs):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                trainer(
                    ShapeMismatchModel(),
                    [self.inputs],
                    self.outputs,
                    Split=self.split,
                    loss_mode=[_loss, {}],
                    metrics_mode=[_metric, {}],
                    smallest=True,
                    batchsize=2,
                    batchsize_infer=2,
                    maxepochs=3,
                    patience=3,
                    trainmetrics=False,
                    pathname=str(Path(directory) / 'shape-warning'),
                    statusprints=False,
                    **trainer_kwargs,
                )

        warning = 'WARNING: SHAPES DONT MATCH!'
        self.assertEqual(output.getvalue().count(warning), 1)
        self.assertIn(
            'Actual torch.Size([2, 1, 1]), Pred torch.Size([2, 1, 2])',
            output.getvalue(),
        )

    def test_trident_trainer_warns_once_per_call(self):
        self.assert_warns_once(tu.TridentTrainer)

    def test_bin_aware_trainer_warns_once_per_call(self):
        self.assert_warns_once(tu.TridentTrainer_BW, out_bind=self.out_bind)

    def test_trident_trainer_x_warns_once_per_call(self):
        self.assert_warns_once(
            tu.TridentTrainer_X,
            out_weights=np.ones((8, 1), dtype=np.float32),
        )


if __name__ == '__main__':
    unittest.main()
