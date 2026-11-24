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
