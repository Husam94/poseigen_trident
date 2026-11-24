import unittest

import torch
from torch import nn

from trident_x.mimic import Mimic


class MimicKmerSkipTests(unittest.TestCase):
    def make_model(self, **kwargs):
        options = {
            "dim_i": (1, 9, 1),
            "dim_f": (1, 1, 1),
            "trunc": True,
            "kE_k": 1,
            "kE_cf_m": 1,
            "kE_ck_base": 1,
            "P_ck": None,
            "O_mods": 0,
            "norm": None,
        }
        options.update(kwargs)
        return Mimic(**options)

    def test_default_pool_keeps_first_of_reverse_aligned_windows(self):
        model = self.make_model(dim_i=(1, 10, 1), skip_n=2)
        model.kE = nn.Identity()
        inputs = torch.arange(10, dtype=torch.float32).reshape(1, 1, 10, 1)

        output = model(inputs)

        expected = torch.tensor([1, 3, 5, 7, 9], dtype=torch.float32)
        self.assertTrue(torch.equal(output.flatten(), expected))

    def test_custom_pool_function_is_used(self):
        model = self.make_model(
            dim_i=(1, 10, 1),
            skip_n=2,
            skip_pool_func=nn.MaxPool2d,
        )
        model.kE = nn.Identity()
        inputs = torch.arange(9, -1, -1, dtype=torch.float32).reshape(1, 1, 10, 1)

        output = model(inputs)

        expected = torch.tensor([9, 7, 5, 3, 1], dtype=torch.float32)
        self.assertTrue(torch.equal(output.flatten(), expected))

    def test_reverse_pooling_keeps_final_position_with_partial_window(self):
        model = self.make_model(dim_i=(1, 9, 1), skip_n=2)
        model.kE = nn.Identity()
        inputs = torch.arange(9, dtype=torch.float32).reshape(1, 1, 9, 1)

        output = model(inputs)

        expected = torch.tensor([0, 2, 4, 6, 8], dtype=torch.float32)
        self.assertTrue(torch.equal(output.flatten(), expected))

    def test_skip_recalculates_downstream_sequence_length(self):
        model = self.make_model(
            skip_n=3,
            P_ck=2,
            O_mods=1,
            PR_layer=nn.Conv2d,
        ).eval()
        model.kE = nn.Identity()

        with torch.no_grad():
            output = model(torch.randn(2, 1, 9, 1))

        self.assertEqual(tuple(output.shape), (2, 2, 1, 1))
        self.assertTrue(torch.isfinite(output).all())

    def test_multi_input_branches_apply_the_skip(self):
        model = self.make_model(
            dim_i=(2, 9, 1),
            multi_in=True,
            skip_n=3,
        )
        for sub_mimic in model.sub_mimics:
            sub_mimic.kE = nn.Identity()
            sub_mimic.P = nn.Identity()
            sub_mimic.PR = nn.Identity()
        inputs = torch.arange(18, dtype=torch.float32).reshape(1, 2, 9, 1)

        output = model(inputs)

        self.assertTrue(torch.equal(output, inputs[:, :, [2, 5, 8], :]))

    def test_skip_n_must_be_false_or_an_integer_greater_than_one(self):
        for value in (True, 1, 0, -2, 1.5, "3"):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    self.make_model(skip_n=value)


if __name__ == "__main__":
    unittest.main()
