import unittest

import torch

from trident_x.custom_metrics import (
    BoundedConfAError,
    NegativeMeanReward,
    NegativeMeanRewardWithMagnitudeCalibration,
    NegativeMeanRewardWithMagnitudeError,
)


class BoundedConfAErrorTests(unittest.TestCase):
    def test_accepts_targets_with_or_without_trailing_singleton(self):
        prediction = torch.tensor([[[[0.25, 0.6], [0.75, 0.8]]]])
        target = torch.tensor([[[0.5, 1.0]]])

        loss_without_singleton = BoundedConfAError(prediction, target)
        loss_with_singleton = BoundedConfAError(prediction, target.unsqueeze(-1))

        torch.testing.assert_close(loss_without_singleton, loss_with_singleton)

    def test_wrong_sign_prediction_receives_larger_penalty(self):
        confidence = torch.tensor([0.6])
        correct_sign = torch.tensor([[[[0.25, confidence.item()]]]])
        wrong_sign = torch.tensor([[[[-0.25, confidence.item()]]]])
        correct_target = torch.tensor([[[0.75]]])
        wrong_target = torch.tensor([[[0.25]]])

        correct_loss = BoundedConfAError(correct_sign, correct_target)
        wrong_loss = BoundedConfAError(wrong_sign, wrong_target)

        self.assertGreater(wrong_loss.item(), correct_loss.item())

    def test_sample_weights_align_with_batch_dimension(self):
        prediction = torch.tensor(
            [
                [[[0.2, 0.6]]],
                [[[0.7, 0.8]]],
                [[[-0.3, 0.4]]],
            ]
        )
        target = torch.tensor([[[[0.1]]], [[[0.6]]], [[[0.2]]]])
        weights = torch.tensor([0.2, 0.3, 0.5])
        per_sample_losses = torch.stack(
            [
                BoundedConfAError(prediction[index:index + 1], target[index:index + 1])
                for index in range(prediction.shape[0])
            ]
        )
        expected = (per_sample_losses * weights).sum() / weights.sum()

        for weight_shape in ((3,), (3, 1, 1, 1)):
            with self.subTest(weight_shape=weight_shape):
                actual = BoundedConfAError(
                    prediction,
                    target,
                    weights=weights.reshape(weight_shape),
                )
                torch.testing.assert_close(actual, expected)


class NegativeMeanRewardTests(unittest.TestCase):
    def test_loss_is_negative_mean_of_weighted_signed_returns(self):
        prediction = torch.tensor(
            [[[[0.2], [0.6]]], [[[0.8], [0.4]]]],
            requires_grad=True,
        )
        actual = torch.tensor(
            [[[[1.0], [-1.0]]], [[[-2.0], [3.0]]]]
        )

        loss = NegativeMeanReward(prediction, actual)

        torch.testing.assert_close(loss, -(prediction * actual).mean())
        loss.backward()
        torch.testing.assert_close(
            prediction.grad,
            -actual / actual.numel(),
        )

    def test_per_sample_weights_normalize_over_each_output(self):
        prediction = torch.tensor(
            [[[[0.2], [0.6]]], [[[0.8], [0.4]]]]
        )
        actual = torch.tensor(
            [[[[1.0], [-1.0]]], [[[-2.0], [3.0]]]]
        )
        weights = torch.tensor([1.0, 3.0])
        expanded_weights = weights.reshape(2, 1, 1, 1).expand_as(prediction)
        expected = -(expanded_weights * prediction * actual).sum() / expanded_weights.sum()

        actual_loss = NegativeMeanReward(prediction, actual, weights=weights)

        torch.testing.assert_close(actual_loss, expected)

    def test_accepts_targets_without_trailing_singleton(self):
        prediction = torch.tensor([[[[0.4], [0.8]]]])
        actual = torch.tensor([[[0.5, -0.25]]])

        loss = NegativeMeanReward(prediction, actual)

        torch.testing.assert_close(loss, -(prediction * actual.unsqueeze(-1)).mean())

    def test_rejects_misaligned_shapes_and_invalid_weights(self):
        prediction = torch.ones(2, 1, 2, 1)
        actual = torch.ones(2, 1, 3, 1)
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            NegativeMeanReward(prediction, actual)
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            NegativeMeanReward(prediction, prediction, weights=torch.tensor([-1.0, 1.0]))


class NegativeMeanRewardWithMagnitudeCalibrationTests(unittest.TestCase):
    def test_combines_reward_and_absolute_magnitude_calibration(self):
        prediction = torch.tensor([[[[0.8]]], [[[-0.5]]]])
        actual = torch.tensor([[[[0.25]]], [[[-0.6]]]])
        magnitude_weight = 0.7

        loss = NegativeMeanRewardWithMagnitudeCalibration(
            prediction,
            actual,
            magnitude_weight=magnitude_weight,
        )
        expected = -(prediction * actual) + magnitude_weight * (
            torch.abs(prediction) - torch.abs(actual)
        ).square()

        torch.testing.assert_close(loss, expected.mean())

    def test_sample_weights_normalize_over_observations(self):
        prediction = torch.tensor([[[[0.2]]], [[[-0.7]]], [[[0.4]]]])
        actual = torch.tensor([[[[0.3]]], [[[-0.1]]], [[[0.8]]]])
        weights = torch.tensor([1.0, 2.0, 3.0])
        element_losses = -(prediction * actual) + 0.1 * (
            torch.abs(prediction) - torch.abs(actual)
        ).square()
        expected = (
            element_losses * weights.reshape(3, 1, 1, 1)
        ).sum() / weights.sum()

        actual_loss = NegativeMeanRewardWithMagnitudeCalibration(
            prediction,
            actual,
            weights=weights,
        )

        torch.testing.assert_close(actual_loss, expected)

    def test_rejects_invalid_magnitude_weight_and_misaligned_shapes(self):
        prediction = torch.tensor([0.2, -0.3])
        target = torch.tensor([0.5, -0.1])
        with self.assertRaisesRegex(ValueError, "magnitude_weight"):
            NegativeMeanRewardWithMagnitudeCalibration(
                prediction,
                target,
                magnitude_weight=-0.1,
            )
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            NegativeMeanRewardWithMagnitudeCalibration(
                torch.ones(2),
                torch.ones(3),
            )


class NegativeMeanRewardWithMagnitudeErrorTests(unittest.TestCase):
    def test_combines_negative_reward_and_signed_magnitude_error(self):
        prediction = torch.tensor(
            [
                [[0.8, 0.4], [-0.5, 0.3]],
            ]
        )
        actual = torch.tensor([[0.25, -0.6]])
        error_weight = 0.7

        loss = NegativeMeanRewardWithMagnitudeError(
            prediction,
            actual,
            error_weight=error_weight,
        )
        decision = prediction[..., 0]
        magnitude = prediction[..., 1]
        expected = -(decision * actual).mean() + error_weight * (
            torch.sign(decision) * magnitude - actual
        ).square().mean()

        torch.testing.assert_close(loss, expected)

    def test_sample_weights_normalize_over_output_elements(self):
        prediction = torch.tensor(
            [
                [[0.8, 0.4], [-0.5, 0.3]],
                [[0.2, 0.7], [0.6, 0.1]],
            ]
        )
        actual = torch.tensor([[0.25, -0.6], [0.3, -0.2]])
        weights = torch.tensor([1.0, 3.0])
        error_weight = 0.5
        decision = prediction[..., 0]
        magnitude = prediction[..., 1]
        element_losses = -(decision * actual) + error_weight * (
            torch.sign(decision) * magnitude - actual
        ).square()
        expanded_weights = weights.reshape(2, 1).expand_as(element_losses)
        expected = (expanded_weights * element_losses).sum() / expanded_weights.sum()

        actual_loss = NegativeMeanRewardWithMagnitudeError(
            prediction,
            actual.unsqueeze(-1),
            error_weight=error_weight,
            weights=weights,
        )

        torch.testing.assert_close(actual_loss, expected)

    def test_rejects_invalid_error_weight_and_output_shape(self):
        actual = torch.tensor([0.5])
        with self.assertRaisesRegex(ValueError, "error_weight"):
            NegativeMeanRewardWithMagnitudeError(
                torch.tensor([[0.2, 0.3]]),
                actual,
                error_weight=-1.0,
            )
        with self.assertRaisesRegex(ValueError, "final dimension of size 2"):
            NegativeMeanRewardWithMagnitudeError(torch.tensor([0.2]), actual)


if __name__ == "__main__":
    unittest.main()
