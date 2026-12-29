import unittest

import torch
from torch import nn

from trident_x.mimic import Mimic


class MimicInputLengthTests(unittest.TestCase):
    def make_model(self, sequence_length):
        model = Mimic(
            dim_i=(1, sequence_length, 1),
            dim_f=(1, 1, 1),
            trunc=True,
            kE_k=1,
            kE_cf_m=1,
            kE_ck_base=1,
            P_ck=None,
            O_mods=0,
            norm=None,
        )
        model.kE = nn.Identity()
        return model

    def test_longer_input_is_cropped_to_configured_sequence_length(self):
        model = self.make_model(sequence_length=60)
        inputs = torch.arange(120, dtype=torch.float32).reshape(1, 1, 120, 1)

        output = model(inputs)

        self.assertTrue(torch.equal(output, inputs[:, :, -60:, :]))

    def test_shorter_input_than_configured_sequence_length_is_rejected(self):
        model = self.make_model(sequence_length=120)
        inputs = torch.zeros(1, 1, 60, 1)

        with self.assertRaisesRegex(ValueError, "shorter than configured"):
            model(inputs)

    def test_pr_pool_func_is_used_by_cpm_layers(self):
        model = Mimic(
            dim_i=(1, 12, 1),
            dim_f=(1, 1, 1),
            kE_k=1,
            kE_cf_m=1,
            kE_ck_base=1,
            PR_cf_m=1,
            PR_ck_base=3,
            PR_pk_base=2,
            PR_pool_func=nn.AvgPool2d,
            P_ck=None,
            O_mods=1,
            norm=None,
        )

        self.assertTrue(
            any(isinstance(layer, nn.AvgPool2d) for layer in model.PR.modules())
        )
        self.assertFalse(
            any(isinstance(layer, nn.MaxPool2d) for layer in model.PR.modules())
        )


if __name__ == "__main__":
    unittest.main()
