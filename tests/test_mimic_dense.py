import unittest

import torch
from torch import nn

from trident_x.mimic import Mimic, MimicDense


class MimicDenseTests(unittest.TestCase):
    def test_none_output_channel_multiplier_uses_automatic_interpolation(self):
        mimic = Mimic(
            dim_i=(1, 12, 1),
            dim_f=(1, 1, 1),
            kE_k=3,
            kE_cf_m=8,
            P_ck=None,
            PR_layer=nn.GRU,
            PR_cf_m=1,
            PR_bi=False,
            O_mods=2,
            O_cf_pu_m=None,
            O_dropout=0,
            norm=None,
        )
        mimic_dense = MimicDense(
            dim_i=(16, 1, 1),
            dim_f=(1, 1, 1),
            O_mods=2,
            O_cf_pu_m=None,
            O_dropout=0,
            norm=None,
        )

        def convolution_channels(module):
            return [
                (layer.in_channels, layer.out_channels)
                for layer in module.modules()
                if isinstance(layer, nn.Conv2d)
            ]

        self.assertEqual(convolution_channels(mimic.O), [(8, 4), (4, 1)])
        self.assertEqual(convolution_channels(mimic_dense.O), [(16, 8), (8, 1)])

    def test_bottleneck_reduces_embedding_and_output_head_dimensions(self):
        model = Mimic(
            dim_i=(1, 12, 1),
            kE_k=3,
            kE_cf_m=123,
            P_ck=None,
            PR_layer=nn.GRU,
            PR_cf_m=1,
            PR_bi=False,
            O_mods=2,
            O_dropout=0,
            B_num=5,
            norm=None,
        )

        bottleneck_convolutions = [
            layer for layer in model.B.modules()
            if isinstance(layer, nn.Conv2d)
        ]
        output_convolutions = [
            layer for layer in model.O.modules()
            if isinstance(layer, nn.Conv2d)
        ]
        self.assertEqual(
            [(layer.in_channels, layer.out_channels)
             for layer in bottleneck_convolutions],
            [(123, 64), (64, 5)],
        )
        self.assertEqual(
            sum(isinstance(layer, nn.ReLU) for layer in model.B),
            2,
        )
        self.assertEqual(output_convolutions[0].in_channels, 5)

        output = model(torch.randn(4, 1, 12, 1))
        self.assertEqual(tuple(output.shape), (4, 1, 1, 1))
        self.assertTrue(torch.isfinite(output).all())

    def test_bottleneck_width_must_be_a_positive_integer(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            Mimic(B_num=0)
        with self.assertRaisesRegex(TypeError, "positive integer"):
            Mimic(B_num=2.5)
        with self.assertRaisesRegex(TypeError, "positive integer"):
            Mimic(B_num=True)

        model = Mimic(
            dim_i=(1, 12, 1),
            kE_k=3,
            kE_cf_m=8,
            P_ck=None,
            PR_layer=nn.GRU,
            PR_cf_m=1,
            PR_bi=False,
            O_mods=1,
            O_dropout=0,
            norm=None,
            B_num=1,
        )
        bottleneck_convolutions = [
            layer for layer in model.B.modules()
            if isinstance(layer, nn.Conv2d)
        ]
        self.assertEqual(bottleneck_convolutions[-1].out_channels, 1)

    def test_external_dropout_regularizes_embedding_only_during_training(self):
        model = Mimic(
            dim_i=(1, 12, 1),
            kE_k=3,
            kE_cf_m=4,
            P_ck=None,
            PR_layer=nn.GRU,
            PR_cf_m=1,
            PR_bi=False,
            O_mods=1,
            O_dropout=0.5,
            dropout_ext=True,
            norm=None,
        )
        self.assertIsInstance(model.dropout_ext, nn.Dropout)
        self.assertEqual(model.dropout_ext.p, 0.5)

        embeddings = []
        model.O.register_forward_pre_hook(
            lambda _module, args: embeddings.append(args[0].detach())
        )
        inputs = torch.randn(256, 1, 12, 1)

        model.train()
        model(inputs)
        self.assertTrue(torch.any(embeddings[-1] == 0))

        model.eval()
        model(inputs)
        first_eval_embedding = embeddings[-1].clone()
        model(inputs)
        torch.testing.assert_close(embeddings[-1], first_eval_embedding)

    def test_builds_scalar_output_head_for_post_pr_embeddings(self):
        model = MimicDense(
            dim_i=(16, 1, 1),
            dim_f=(1, 1, 1),
            O_mods=3,
            norm=None,
            O_dropout=0,
        ).eval()

        convolutions = [
            layer for layer in model.O.modules()
            if isinstance(layer, nn.Conv2d)
        ]
        self.assertEqual(
            [(layer.in_channels, layer.out_channels) for layer in convolutions],
            [(16, 16), (16, 16), (16, 1)],
        )
        with torch.no_grad():
            output = model(torch.randn(4, 16, 1, 1))

        self.assertEqual(tuple(output.shape), (4, 1, 1, 1))
        self.assertTrue(torch.isfinite(output).all())

    def test_rejects_non_dense_embedding_shapes(self):
        with self.assertRaisesRegex(ValueError, 'inputs must have shape'):
            MimicDense(dim_i=(16, 2, 1), norm=None)


if __name__ == '__main__':
    unittest.main()
