import math

import torch
import torch.nn.functional as F

from poseigen_seaside.metrics import WeightsAdjuster


def NegativeMeanReward(
    inp1,
    inp2,
    weights=None,
    mean=True,
    weightsum=True,
    use_weights=True,
):
    """Negative weighted average of predictions multiplied by actual returns.

    Args:
        inp1: Model action weights, typically shaped (N, T, 2, 1).
        inp2: Actual signed returns with the same shape as inp1, or without
            inp1's trailing singleton dimension.
        weights: Optional nonnegative weights broadcastable to the outputs.
        mean: Return a reduced scalar when True, otherwise return elementwise
            weighted negative rewards.
        weightsum: Normalize by the expanded weight sum when mean is True.
        use_weights: Ignore weights when False.
    """
    if not use_weights:
        weights = None

    if (
        inp1.ndim == inp2.ndim + 1
        and inp1.shape[-1] == 1
        and inp1.shape[:-1] == inp2.shape
    ):
        inp2 = inp2.unsqueeze(-1)
    if inp1.shape != inp2.shape:
        raise ValueError(
            "predictions and actual returns must have matching shapes; "
            f"got {tuple(inp1.shape)} and {tuple(inp2.shape)}."
        )

    negative_reward = -(inp1 * inp2)
    expanded_weights = None
    if weights is not None:
        weight_tensor = torch.as_tensor(
            weights,
            device=negative_reward.device,
            dtype=negative_reward.dtype,
        )
        while weight_tensor.ndim > negative_reward.ndim and weight_tensor.shape[-1] == 1:
            weight_tensor = weight_tensor.squeeze(-1)
        if (
            weight_tensor.ndim == 1
            and negative_reward.ndim > 1
            and weight_tensor.shape[0] == negative_reward.shape[0]
        ):
            weight_tensor = weight_tensor.reshape(
                (weight_tensor.shape[0],)
                + (1,) * (negative_reward.ndim - 1)
            )
        try:
            expanded_weights = torch.broadcast_to(
                weight_tensor,
                negative_reward.shape,
            )
        except RuntimeError as exc:
            raise ValueError(
                f"weights with shape {tuple(weight_tensor.shape)} cannot be "
                f"broadcast to the output shape {tuple(negative_reward.shape)}."
            ) from exc
        if not torch.isfinite(expanded_weights).all() or torch.any(
            expanded_weights < 0
        ):
            raise ValueError("weights must be finite and nonnegative.")
        negative_reward = expanded_weights * negative_reward

    if mean:
        if expanded_weights is None:
            return negative_reward.mean()
        denominator = expanded_weights.sum() if weightsum else 1.0
        if weightsum and denominator <= 0:
            raise ValueError("weights must have a positive sum.")
        return negative_reward.sum() / denominator
    return negative_reward


def NegativeMeanRewardWithMagnitudeCalibration(
    inp1,
    inp2,
    magnitude_weight=0.1,
    weights=None,
    mean=True,
    weightsum=True,
    use_weights=True,
):
    """Negative reward plus a single-output magnitude calibration penalty.

    The per-element loss is ``-prediction * target`` plus
    ``magnitude_weight * (abs(prediction) - abs(target)) ** 2``.
    """
    try:
        magnitude_weight = float(magnitude_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "magnitude_weight must be a finite nonnegative scalar."
        ) from exc
    if not math.isfinite(magnitude_weight) or magnitude_weight < 0:
        raise ValueError("magnitude_weight must be a finite nonnegative scalar.")

    if not use_weights:
        weights = None

    if (
        inp1.ndim == inp2.ndim + 1
        and inp1.shape[-1] == 1
        and inp1.shape[:-1] == inp2.shape
    ):
        inp2 = inp2.unsqueeze(-1)
    if inp1.shape != inp2.shape:
        raise ValueError(
            "predictions and actual returns must have matching shapes; "
            f"got {tuple(inp1.shape)} and {tuple(inp2.shape)}."
        )

    loss = -(inp1 * inp2) + magnitude_weight * (
        torch.abs(inp1) - torch.abs(inp2)
    ).square()
    expanded_weights = None
    if weights is not None:
        weight_tensor = torch.as_tensor(
            weights,
            device=loss.device,
            dtype=loss.dtype,
        )
        while weight_tensor.ndim > loss.ndim and weight_tensor.shape[-1] == 1:
            weight_tensor = weight_tensor.squeeze(-1)
        if (
            weight_tensor.ndim == 1
            and loss.ndim > 1
            and weight_tensor.shape[0] == loss.shape[0]
        ):
            weight_tensor = weight_tensor.reshape(
                (weight_tensor.shape[0],) + (1,) * (loss.ndim - 1)
            )
        try:
            expanded_weights = torch.broadcast_to(weight_tensor, loss.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"weights with shape {tuple(weight_tensor.shape)} cannot be "
                f"broadcast to the loss shape {tuple(loss.shape)}."
            ) from exc
        if not torch.isfinite(expanded_weights).all() or torch.any(
            expanded_weights < 0
        ):
            raise ValueError("weights must be finite and nonnegative.")
        loss = expanded_weights * loss

    if mean:
        if expanded_weights is None:
            return loss.mean()
        denominator = expanded_weights.sum() if weightsum else 1.0
        if weightsum and denominator <= 0:
            raise ValueError("weights must have a positive sum.")
        return loss.sum() / denominator
    return loss


def NegativeMeanRewardWithMagnitudeError(
    inp1,
    inp2,
    error_weight=0.1,
    weights=None,
    mean=True,
    weightsum=True,
    use_weights=True,
):
    """Negative mean reward with an auxiliary return-magnitude prediction loss.

    Args:
        inp1: Model output shaped (..., 2). The final dimension contains the
            signed decision followed by the nonnegative return magnitude.
        inp2: Actual signed returns shaped like inp1 without its final
            dimension, or with a trailing singleton dimension.
        error_weight: Nonnegative coefficient for the squared return error.
        weights: Optional nonnegative weights broadcastable to the outputs.
        mean: Return a reduced scalar when True, otherwise return elementwise
            weighted losses.
        weightsum: Normalize by the expanded weight sum when mean is True.
        use_weights: Ignore weights when False.
    """
    try:
        error_weight = float(error_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError("error_weight must be a finite nonnegative scalar.") from exc
    if not math.isfinite(error_weight) or error_weight < 0:
        raise ValueError("error_weight must be a finite nonnegative scalar.")

    if inp1.ndim == 0 or inp1.shape[-1] != 2:
        raise ValueError(
            "predictions must have a final dimension of size 2 containing "
            "the decision and return magnitude."
        )

    decision = inp1[..., 0]
    return_magnitude = inp1[..., 1]
    if inp2.ndim == decision.ndim + 1 and inp2.shape[-1] == 1:
        inp2 = inp2.squeeze(-1)
    if decision.shape != inp2.shape:
        raise ValueError(
            "predictions and actual returns must have matching shapes; "
            f"got {tuple(decision.shape)} and {tuple(inp2.shape)}."
        )

    predicted_return = torch.sign(decision) * return_magnitude
    loss = -(decision * inp2) + error_weight * (predicted_return - inp2).square()
    expanded_weights = None

    if not use_weights:
        weights = None
    if weights is not None:
        weight_tensor = torch.as_tensor(
            weights,
            device=loss.device,
            dtype=loss.dtype,
        )
        while weight_tensor.ndim > loss.ndim and weight_tensor.shape[-1] == 1:
            weight_tensor = weight_tensor.squeeze(-1)
        if (
            weight_tensor.ndim == 1
            and loss.ndim > 1
            and weight_tensor.shape[0] == loss.shape[0]
        ):
            weight_tensor = weight_tensor.reshape(
                (weight_tensor.shape[0],) + (1,) * (loss.ndim - 1)
            )
        try:
            expanded_weights = torch.broadcast_to(weight_tensor, loss.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"weights with shape {tuple(weight_tensor.shape)} cannot be "
                f"broadcast to the loss shape {tuple(loss.shape)}."
            ) from exc
        if not torch.isfinite(expanded_weights).all() or torch.any(
            expanded_weights < 0
        ):
            raise ValueError("weights must be finite and nonnegative.")
        loss = expanded_weights * loss

    if mean:
        if expanded_weights is None:
            return loss.mean()
        denominator = expanded_weights.sum() if weightsum else 1.0
        if weightsum and denominator <= 0:
            raise ValueError("weights must have a positive sum.")
        return loss.sum() / denominator
    return loss


def BoundedConfAError(
    inp1,
    inp2,
    weights=None,
    mean=True,
    revbase=None,
    revpseudo=False,
    revsqrt=None,
    rel=False,
    expo=2,
    root=False,
    weightbefore=False,
    weightsum=True,
    use_weights=True,
    scale_invariant_sign=True,
    eps=1e-6,
):
    """Bounded confidence-weighted regression loss with a wrong-sign penalty.

    Args:
        inp1: Model output shaped (N, D, L, 2). The final dimension contains
            the point prediction followed by a sigmoid confidence score.
        inp2: Target shaped (N, D, L) or (N, D, L, 1).
    """
    if not use_weights:
        weights = None

    pred = inp1[..., 0]
    conf = inp1[..., 1]

    if inp2.ndim == inp1.ndim and inp2.shape[-1] == 1:
        inp2 = inp2[..., 0]

    if revbase is not None:
        pred, inp2 = [(revbase**x) - revpseudo for x in (pred, inp2)]
    elif revsqrt is not None:
        pred, inp2 = [(x**revsqrt) - revpseudo for x in (pred, inp2)]

    if expo != 2:
        root = False
    w = WeightsAdjuster(pred, weights)

    rr = inp2 if rel else 1
    error = torch.abs((pred - inp2) / rr)

    sign_prod = -inp2 * pred
    if scale_invariant_sign:
        denom = (torch.abs(inp2) * torch.abs(pred)) + eps
        sign_penalty = F.softplus(sign_prod / denom)
    else:
        sign_penalty = F.softplus(sign_prod)
    sign_weight = 1.0 + sign_penalty

    conf = torch.clamp(conf, min=eps, max=1.0 - eps)
    odds = conf / (1.0 - conf)

    base_error = sign_weight * (error**expo)
    loss = (odds * base_error - torch.log(odds)) / expo

    if weightbefore:
        w = w**expo

    if isinstance(w, int):
        loss = w * loss
        expanded_weights = None
    else:
        w = torch.as_tensor(w, device=loss.device, dtype=loss.dtype)
        while w.ndim > loss.ndim and w.shape[-1] == 1:
            w = w.squeeze(-1)
        if w.ndim == 1 and loss.ndim > 1 and w.shape[0] == loss.shape[0]:
            w = w.reshape((w.shape[0],) + (1,) * (loss.ndim - 1))
        try:
            expanded_weights = torch.broadcast_to(w, loss.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"weights with shape {tuple(w.shape)} cannot be broadcast to "
                f"the loss shape {tuple(loss.shape)}."
            ) from exc
        loss = expanded_weights * loss

    if mean:
        if not isinstance(w, int):
            weight_sum = expanded_weights.sum() if weightsum else 1
            loss = loss.sum() / weight_sum
        else:
            loss = loss.mean()

        if root:
            loss = loss ** (1 / 2)

    return loss



