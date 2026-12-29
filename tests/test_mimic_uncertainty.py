import unittest

import torch
from torch import nn

from trident_x.mimic import Mimic


class MimicUncertaintyModeTests(unittest.TestCase):
    def make_model(self, length, multi_out, uncertainty_mode=True, **kwargs):
        return Mimic(
            dim_i=(1, 24, 1),
            dim_f=(2, length, 1),
            kE_k=5,
            kE_cf_m=2,
            kE_ck_base=2,
            P_ck=None,
            PR_layer=None,
            O_mods=0,
            O_dropout=0,
            multi_out=multi_out,
            uncertainty_mode=uncertainty_mode,
            norm=None,
            **kwargs,
        )

    def test_uncertainty_mode_doubles_each_output_head_for_any_length(self):
        inputs = torch.randn(2, 1, 24, 1)

        for multi_out in (False, True):
            for length in (1, 4):
                with self.subTest(multi_out=multi_out, length=length):
                    model = self.make_model(length, multi_out).eval()
                    with torch.no_grad():
                        output = model(inputs)

                    self.assertEqual(tuple(output.shape), (2, 2, length, 2))
                    self.assertTrue(torch.isfinite(output).all())
                    self.assertTrue(torch.all(output[..., 1] > 0))

                    heads = list(model.O) if isinstance(model.O, nn.ModuleList) else [model.O]
                    expected_nodes = length * 2 if multi_out else 2 * length * 2
                    for head in heads:
                        final_conv = next(
                            layer for layer in reversed(head)
                            if isinstance(layer, nn.Conv2d)
                        )
                        self.assertEqual(final_conv.out_channels, expected_nodes)

    def test_default_mode_preserves_output_shape(self):
        model = self.make_model(4, multi_out=True, uncertainty_mode=False).eval()
        with torch.no_grad():
            output = model(torch.randn(2, 1, 24, 1))

        self.assertEqual(tuple(output.shape), (2, 2, 4, 1))

    def test_tau_mode_returns_sigmoid_long_short_weights(self):
        model = Mimic(
            dim_i=(1, 24, 1),
            dim_f=(1, 2, 1),
            kE_k=5,
            kE_cf_m=2,
            kE_ck_base=2,
            P_ck=None,
            PR_layer=None,
            O_mods=0,
            O_dropout=0,
            uncertainty_mode=True,
            tau_mode=True,
            activation_f=nn.Tanh(),
            norm=None,
        ).eval()
        final_conv = next(
            layer for layer in reversed(model.O) if isinstance(layer, nn.Conv2d)
        )
        raw_output = torch.tensor(-2.0)

        with torch.no_grad():
            final_conv.weight.zero_()
            final_conv.bias.copy_(raw_output)
            output = model(torch.randn(2, 1, 24, 1))

        expected = torch.sigmoid(raw_output).reshape(1, 1, 1, 1).expand(2, 1, 2, 1)
        self.assertEqual(tuple(output.shape), (2, 1, 2, 1))
        self.assertFalse(model.uncertainty_mode)
        torch.testing.assert_close(output, expected)

    def test_tau_output_head_keeps_actions_in_channels_after_recurrent_embedding(self):
        for tau_count, multi_out in ((1, False), (3, True)):
            with self.subTest(tau_count=tau_count, multi_out=multi_out):
                model = Mimic(
                    dim_i=(1, 24, 1),
                    dim_f=(tau_count, 2, 1),
                    kE_k=5,
                    kE_cf_m=2,
                    kE_ck_base=2,
                    P_ck=None,
                    PR_layer=nn.GRU,
                    PR_num_layers=1,
                    PR_cf_m=1,
                    PR_bi=False,
                    O_mods=1,
                    O_cf_pu_m=1,
                    O_dropout=0,
                    multi_out=multi_out,
                    tau_mode=True,
                    norm=None,
                ).eval()

                with torch.no_grad():
                    output = model(torch.randn(2, 1, 24, 1))

                self.assertEqual(tuple(output.shape), (2, tau_count, 2, 1))
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue(torch.all((output >= 0) & (output <= 1)))
                heads = (
                    list(model.O)
                    if isinstance(model.O, nn.ModuleList)
                    else [model.O]
                )
                for head in heads:
                    final_conv = next(
                        layer for layer in reversed(head)
                        if isinstance(layer, nn.Conv2d)
                    )
                    self.assertEqual(final_conv.kernel_size, (1, 1))

    def test_tau_mode_supports_multiple_tau_heads(self):
        model = Mimic(
            dim_i=(1, 24, 1),
            dim_f=(3, 2, 1),
            kE_k=5,
            kE_cf_m=2,
            kE_ck_base=2,
            P_ck=None,
            PR_layer=None,
            O_mods=0,
            O_dropout=0,
            multi_out=True,
            tau_mode=True,
            norm=None,
        ).eval()

        with torch.no_grad():
            output = model(torch.randn(2, 1, 24, 1))

        self.assertEqual(tuple(output.shape), (2, 3, 2, 1))
        self.assertTrue(torch.all((output >= 0) & (output <= 1)))

    def test_activation_f_only_applies_to_values_and_sigmoid_to_uncertainty(self):
        model = self.make_model(
            1, multi_out=False, activation_f=nn.Tanh()
        ).eval()
        final_conv = next(
            layer for layer in reversed(model.O) if isinstance(layer, nn.Conv2d)
        )
        raw_output = torch.tensor([-2.0, 1.0, 0.5, -1.0]).reshape(1, 4, 1, 1)

        with torch.no_grad():
            final_conv.weight.zero_()
            final_conv.bias.copy_(raw_output.flatten())
            output = model(torch.randn(1, 1, 24, 1))

        raw_pairs = raw_output.reshape(1, 2, 1, 2)
        expected = torch.stack(
            (torch.tanh(raw_pairs[..., 0]), torch.sigmoid(raw_pairs[..., 1])),
            dim=-1,
        )
        torch.testing.assert_close(output, expected)

    def test_uncertainty_mode_rejects_trajectory_heads_and_width(self):
        with self.assertRaisesRegex(ValueError, "out_len"):
            self.make_model(4, multi_out=True, out_len=2)

        with self.assertRaisesRegex(ValueError, "dim_f\\[2\\]"):
            Mimic(
                dim_i=(1, 24, 1),
                dim_f=(2, 4, 2),
                uncertainty_mode=True,
                O_mods=0,
            )


if __name__ == "__main__":
    unittest.main()
