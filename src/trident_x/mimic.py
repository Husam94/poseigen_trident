"""Unified sequence-embedding architectures for the Poseigen suite."""

import math
import numbers
import numpy as np

import torch
import torch.nn as nn

import trident_x.prongs as tp
from trident_x.utils import take_first_pool


def _geometric_segment_lengths(horizon, segments, ratio):
    if horizon < segments:
        raise ValueError(
            f"out_len ({segments}) cannot exceed output horizon ({horizon})."
        )

    if ratio == 1:
        raw_lengths = torch.full(
            (segments,), horizon / segments, dtype=torch.float64
        )
    else:
        powers = ratio ** torch.arange(segments, dtype=torch.float64)
        raw_lengths = horizon * powers * (ratio - 1) / (ratio**segments - 1)

    knots = torch.round(torch.cumsum(raw_lengths, dim=0)).to(torch.long)
    knots[-1] = horizon
    previous_knots = torch.cat([torch.zeros(1, dtype=torch.long), knots[:-1]])
    lengths = knots - previous_knots
    if torch.any(lengths <= 0):
        raise ValueError(
            "out_geom and out_len produce a zero-length segment; "
            "use a smaller out_geom or fewer segments."
        )
    return lengths


def _integrate_piecewise_slopes(slopes, segment_lengths, horizon):
    deltas = torch.repeat_interleave(
        slopes, segment_lengths, dim=2, output_size=horizon
    )
    return torch.cumsum(deltas, dim=2)


def _initialize_trajectory_head(head):
    final_conv = next(
        layer for layer in reversed(head) if isinstance(layer, nn.Conv2d)
    )
    nn.init.normal_(final_conv.weight, mean=0.0, std=1e-3)
    if final_conv.bias is not None:
        nn.init.zeros_(final_conv.bias)


def _reset_pr_module(module):
    if isinstance(module, (nn.GRU, nn.LSTM, nn.Conv2d)):
        module.reset_parameters()
    elif isinstance(module, nn.Sequential):
        for layer in module.modules():
            if isinstance(layer, nn.Conv2d):
                layer.reset_parameters()


def _run_sub_mimic(
    x, kE, P, PR, rnn, PR_bi=False, skip_n=False, skip_pool=None
):
    x = kE(x)
    if skip_n:
        x = torch.flip(x, dims=(2,))
        x = skip_pool(x)
        x = torch.flip(x, dims=(2,))
    x = P(x)

    if rnn:
        x = x.squeeze(-1).permute(0, 2, 1)

        if isinstance(PR, nn.LSTM):
            _, (h_n, _) = PR(x)
        else:
            _, h_n = PR(x)

        num_directions = 2 if PR_bi else 1
        if num_directions == 1:
            x = h_n[-1]
        else:
            x = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return x.unsqueeze(-1).unsqueeze(-1)

    return PR(x)


class _SubMimic(nn.Module):
    """Runs one input channel through the shared Mimic feature-extraction stages."""

    def __init__(
        self,
        dim_i,
        dim_f,
        kE_k,
        skip_n,
        skip_pool_func,
        kE_cf_m,
        kE_ck_base,
        kE_OneByOne,
        kE_ck_grouped,
        kE_freeze,
        PR_cf_m,
        PR_ck_base,
        PR_pool_func,
        PR_pk_base,
        PR_pk_s,
        P_ck,
        PR_layer,
        PR_num_layers,
        PR_bi,
        O_mods,
        cf_ns,
        activations,
        norm,
        order,
    ):
        super().__init__()

        kE_cf_f = kE_cf_m * dim_i[0]

        if (dim_i[1] - kE_k + 1) < dim_f[1]:
            kE_k = dim_i[1] - dim_f[1] + 1

        dim_i_ref = dim_i
        dim_kE_width = 1
        dim_kE_length = dim_i[1] - kE_k + 1
        dim_kE = (kE_cf_f, dim_kE_length, dim_kE_width)

        kE_Prong_args = {
            "dim_i": dim_i_ref,
            "dim_f": dim_kE,
            "mods": 0,
            "mods_ns": 0,
            "cf_i": None,
            "cf_ns": cf_ns,
            "ck_base": kE_ck_base,
            "doublestranded": False,
            "OneByOne": kE_OneByOne,
            "ck_grouped": kE_ck_grouped,
            "activations": activations,
            "activation_f": None,
            "norm": norm,
            "order": order,
            "dropout": None,
            "bias": True,
            "out": False,
        }

        self.kE = nn.Sequential(*tp.Prong_X(**kE_Prong_args))
        self.skip_n = skip_n

        if skip_n:
            self.skip_pool = skip_pool_func(
                (skip_n, 1),
                stride=(skip_n, 1),
                padding=(0, 0),
                ceil_mode=True,
            )
            dim_kE_length = (dim_kE_length + skip_n - 1) // skip_n
        else:
            self.skip_pool = nn.Identity()
        dim_kE = (kE_cf_f, dim_kE_length, dim_kE_width)

        if kE_freeze:
            for param in self.kE.parameters():
                param.requires_grad = False

        if P_ck is None:
            P_ck = 0
        if P_ck == 0:
            self.P, P_length = (nn.Identity(), dim_kE_length)
        elif P_ck > 1:
            self.P = PR_pool_func(
                (P_ck, 1),
                stride=(P_ck, 1),
                padding=(0, 0),
                ceil_mode=True,
            )
            P_length = int(np.ceil(dim_kE_length / P_ck))
        else:
            self.P = PR_pool_func(
                (dim_kE_length, 1),
                stride=(1, 1),
                padding=(0, 0),
                ceil_mode=True,
            )
            P_length = 1

        self.rnn = False

        mid_f = int(PR_cf_m * dim_kE[0])
        dim_mid = (mid_f, 1, 1)

        if O_mods == 0:
            self.PR = nn.Identity()
            dim_mid = (dim_kE[0], P_length, 1)
            mid_f = dim_kE[0]

        elif PR_layer is None:
            skip_first_conv = P_length == dim_kE[1]
            dim_kE = (dim_kE[0], P_length, 1)

            PR_args = {
                "dim_i": dim_kE,
                "dim_f": dim_mid,
                "cf_ns": cf_ns,
                "ck_i": None,
                "skip_first_conv": skip_first_conv,
                "ck_base": PR_ck_base,
                "pool_func": PR_pool_func,
                "pk_base": PR_pk_base,
                "pk_s": PR_pk_s,
                "activations": activations,
                "norm": norm,
                "order": order,
            }
            self.PR = nn.Sequential(*tp.Prong_W(**PR_args))

        elif PR_layer in [nn.GRU, nn.LSTM]:
            self.rnn = True
            hid_f = mid_f
            if PR_bi:
                hid_f = mid_f // 2
                mid_f = hid_f * 2
            dim_mid = (mid_f, 1, 1)
            self.PR_bi = PR_bi
            self.PR = PR_layer(
                input_size=dim_kE[0],
                hidden_size=int(hid_f),
                num_layers=PR_num_layers,
                bidirectional=PR_bi,
                batch_first=True,
            )
        elif PR_layer in [nn.Conv2d]:
            self.PR = nn.Conv2d(
                dim_kE[0],
                mid_f,
                kernel_size=(P_length, 1),
                bias=True,
                stride=(1, 1),
                padding=0,
            )

        else:
            dim_mid = (dim_kE[0], 1, 1)
            self.PR = PR_layer(embed_dim=dim_kE[0])
            mid_f = dim_kE[0]

        self.dim_mid = dim_mid
        self.mid_f = mid_f

    def forward(self, x):
        return _run_sub_mimic(
            x,
            self.kE,
            self.P,
            self.PR,
            self.rnn,
            getattr(self, "PR_bi", False),
            self.skip_n,
            self.skip_pool,
        )


class Mimic(nn.Module):
    """Combines sequence embeddings with optional multi-input and output heads.

    With uncertainty_mode=True, output heads return values and sigmoid-bounded
    confidence scores with shape (batch, output_tracks, length, 2).
    With tau_mode=True, output heads return sigmoid-bounded long/short action
    weights with shape (batch, tau_count, 2, 1).
    Set B_num to a positive integer to use that exact bottleneck width; None
    disables the bottleneck.
    Set skip_n to an integer greater than one to pool reverse-aligned k-mer
    windows. By default, the first position of each window is retained.
    """

    def __init__(
        self,
        dim_i=(1, 249, 4),
        dim_f=(1, 1, 1),
        trunc=False,
        kE_k=15,
        kE_cf_m=100,
        kE_ck_base=4,
        kE_OneByOne=False,
        kE_ck_grouped=False,
        kE_freeze=False,
        PR_cf_m=2,
        PR_ck_base=5,
        PR_pool_func=nn.AvgPool2d,
        PR_pk_base=2,
        PR_pk_s=2,
        P_ck=50,
        PR_layer=None,
        PR_num_layers=1,
        PR_bi=True,
        O_mods=3,
        O_cf_pu_m=1,
        O_dropout=0.2,
        cf_ns=1,
        activations=nn.ReLU(),
        activation_f=None,
        norm="batch",
        order="before",
        multi_out=False,
        multi_in=False,
        out_len=None,
        out_geom=2.0,
        uncertainty_mode=False,
        tau_mode=False,
        skip_n=False,
        skip_pool_func=take_first_pool,
        dropout_ext=False,
        B_num=None,
    ):
        super(Mimic, self).__init__()

        if not isinstance(dropout_ext, bool):
            raise TypeError("dropout_ext must be a bool.")
        if B_num is not None and (
            isinstance(B_num, bool)
            or not isinstance(B_num, (int, np.integer))
        ):
            raise TypeError("B_num must be None or a positive integer.")
        if B_num is not None and B_num <= 0:
            raise ValueError("B_num must be None or a positive integer.")
        if not isinstance(skip_n, (bool, int, np.integer)):
            raise TypeError("skip_n must be False or an integer greater than 1.")
        if isinstance(skip_n, bool):
            if skip_n:
                raise ValueError("skip_n must be False or an integer greater than 1.")
        elif skip_n <= 1:
            raise ValueError("skip_n must be False or an integer greater than 1.")

        if not isinstance(uncertainty_mode, bool):
            raise TypeError("uncertainty_mode must be a bool.")
        if not isinstance(tau_mode, bool):
            raise TypeError("tau_mode must be a bool.")
        if tau_mode:
            uncertainty_mode = False
        if uncertainty_mode:
            if trunc:
                raise ValueError("uncertainty_mode requires trunc=False.")
            if out_len is not None:
                raise ValueError("uncertainty_mode cannot be combined with out_len.")
            if dim_f[2] != 1:
                raise ValueError("uncertainty_mode requires dim_f[2] == 1.")
        if tau_mode:
            if trunc:
                raise ValueError("tau_mode requires trunc=False.")
            if out_len is not None:
                raise ValueError("tau_mode cannot be combined with out_len.")
            if len(dim_f) != 3 or dim_f[1] != 2 or dim_f[2] != 1:
                raise ValueError("tau_mode requires dim_f=(T, 2, 1).")
            if dim_f[0] <= 0:
                raise ValueError("tau_mode requires at least one tau output.")

        if out_len is not None:
            if trunc:
                raise ValueError("out_len requires trunc=False.")
            if isinstance(out_len, bool) or not isinstance(
                out_len, (int, np.integer)
            ):
                raise TypeError("out_len must be a positive integer or None.")
            if out_len <= 0:
                raise ValueError("out_len must be a positive integer.")
            if isinstance(out_geom, bool) or not isinstance(out_geom, numbers.Real):
                raise TypeError("out_geom must be a positive finite number.")
            if not math.isfinite(float(out_geom)) or out_geom <= 0:
                raise ValueError("out_geom must be finite and greater than zero.")
            if dim_f[1] <= 0 or dim_f[2] <= 0:
                raise ValueError("dim_f[1] and dim_f[2] must be positive.")
            self.out_len = int(out_len)
            self.out_horizon = int(dim_f[1])
            self.out_width = int(dim_f[2])
            self.out_outputs = int(dim_f[0])
            self.out_geom = float(out_geom)
            self.register_buffer(
                "out_segment_lengths",
                _geometric_segment_lengths(
                    self.out_horizon, self.out_len, self.out_geom
                ),
            )
        else:
            self.out_len = None
            self.out_horizon = None
            self.out_width = None
            self.out_outputs = None
            self.out_geom = out_geom
            self.register_buffer("out_segment_lengths", None)

        self.trunc = trunc
        self.multi_in = multi_in
        self.dim_i = tuple(dim_i)
        self.skip_n = int(skip_n) if skip_n else False
        self.uncertainty_mode = uncertainty_mode
        self.tau_mode = tau_mode
        self.tau_shape = tuple(dim_f) if tau_mode else None
        self.uncertainty_outputs = int(dim_f[0]) if uncertainty_mode else None
        self.uncertainty_length = int(dim_f[1]) if uncertainty_mode else None
        if uncertainty_mode:
            self.uncertainty_activation = (
                activation_f if activation_f is not None else nn.Identity()
            )
        self.dropout_ext = (
            nn.Dropout(p=0 if O_dropout is None else O_dropout)
            if dropout_ext
            else nn.Identity()
        )

        sub_mimic_args = {
            "dim_f": dim_f,
            "kE_k": kE_k,
            "skip_n": self.skip_n,
            "skip_pool_func": skip_pool_func,
            "kE_cf_m": kE_cf_m,
            "kE_ck_base": kE_ck_base,
            "kE_OneByOne": kE_OneByOne,
            "kE_ck_grouped": kE_ck_grouped,
            "kE_freeze": kE_freeze,
            "PR_cf_m": PR_cf_m,
            "PR_ck_base": PR_ck_base,
            "PR_pool_func": PR_pool_func,
            "PR_pk_base": PR_pk_base,
            "PR_pk_s": PR_pk_s,
            "P_ck": P_ck,
            "PR_layer": PR_layer,
            "PR_num_layers": PR_num_layers,
            "PR_bi": PR_bi,
            "O_mods": O_mods,
            "cf_ns": cf_ns,
            "activations": activations,
            "norm": norm,
            "order": order,
        }

        if multi_in:
            self.sub_mimics = nn.ModuleList(
                _SubMimic(dim_i=(1, dim_i[1], dim_i[2]), **sub_mimic_args)
                for _ in range(dim_i[0])
            )
            sub_mimic = self.sub_mimics[0]
            dim_mid = (
                sub_mimic.dim_mid[0] * dim_i[0],
                sub_mimic.dim_mid[1],
                sub_mimic.dim_mid[2],
            )
            mid_f = sub_mimic.mid_f * dim_i[0]
            self.rnn = sub_mimic.rnn
        else:
            sub_mimic = _SubMimic(dim_i=dim_i, **sub_mimic_args)
            self.kE = sub_mimic.kE
            self.skip_pool = sub_mimic.skip_pool
            self.P = sub_mimic.P
            self.PR = sub_mimic.PR
            self.rnn = sub_mimic.rnn
            if self.rnn:
                self.PR_bi = sub_mimic.PR_bi
            dim_mid = sub_mimic.dim_mid
            mid_f = sub_mimic.mid_f

        if B_num is None:
            self.B = nn.Identity()
        else:
            if dim_mid[1:] != (1, 1):
                raise ValueError(
                    "B_num requires a sequence embedding with shape (S, 1, 1)."
                )
            bottleneck_filters = int(B_num)
            self.B = nn.Sequential(
                *tp.Prong_X(
                    dim_i=dim_mid,
                    dim_f=(bottleneck_filters, 1, 1),
                    mods=2,
                    cf_ns=cf_ns,
                    activations=activations,
                    norm=norm,
                    order=order,
                    dropout=O_dropout,
                    activation_f=activations,
                    out=True,
                )
            )
            dim_mid = (bottleneck_filters, 1, 1)
            mid_f = bottleneck_filters

        self.multi_out_shape = None
        if trunc:
            self.O = nn.Identity()
        else:
            O_args = {
                "dim_i": dim_mid,
                "dim_f": dim_f,
                "mods": O_mods,
                "cf_ns": cf_ns,
                "cf_pu": (
                    None if O_cf_pu_m is None else O_cf_pu_m * mid_f
                ),
                "activations": activations,
                "activation_f": (
                    None
                    if uncertainty_mode or tau_mode
                    else activation_f
                ),
                "norm": norm,
                "order": order,
                "dropout": O_dropout,
                "out": True,
            }
            if out_len is not None:
                self.multi_out_shape = (dim_f[1], dim_f[2])
                if multi_out:
                    O_args["dim_f"] = (
                        self.out_len * self.out_width,
                        1,
                        1,
                    )
                    self.O = nn.ModuleList(
                        nn.Sequential(*tp.Prong_X(**O_args))
                        for _ in range(dim_f[0])
                    )
                    trajectory_heads = self.O
                else:
                    O_args["dim_f"] = (
                        dim_f[0] * self.out_len * self.out_width,
                        1,
                        1,
                    )
                    self.O = nn.Sequential(*tp.Prong_X(**O_args))
                    trajectory_heads = [self.O]
                for head in trajectory_heads:
                    _initialize_trajectory_head(head)
            elif multi_out and dim_f[0] > 1:
                self.multi_out_shape = (dim_f[1], dim_f[2])
                output_multiplier = 2 if uncertainty_mode else 1
                O_args["dim_f"] = (
                    dim_f[1] * dim_f[2] * output_multiplier,
                    1,
                    1,
                )
                self.O = nn.ModuleList(
                    nn.Sequential(*tp.Prong_X(**O_args))
                    for _ in range(dim_f[0])
                )
            else:
                if uncertainty_mode:
                    O_args["dim_f"] = (
                        dim_f[0] * dim_f[1] * dim_f[2] * 2,
                        1,
                        1,
                    )
                elif tau_mode:
                    O_args["dim_f"] = (
                        dim_f[0] * dim_f[1] * dim_f[2],
                        1,
                        1,
                    )
                self.O = nn.Sequential(*tp.Prong_X(**O_args))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D input tensor, got shape {tuple(x.shape)}."
            )
        input_length = self.dim_i[1]
        if x.shape[2] < input_length:
            raise ValueError(
                f"Input sequence length {x.shape[2]} is shorter than "
                f"configured dim_i sequence length {input_length}."
            )
        if x.shape[2] > input_length:
            x = x[:, :, -input_length:, :]

        if self.multi_in:
            x = torch.cat(
                [
                    sub_mimic(x[:, i : i + 1])
                    for i, sub_mimic in enumerate(self.sub_mimics)
                ],
                dim=1,
            )
        else:
            x = _run_sub_mimic(
                x,
                self.kE,
                self.P,
                self.PR,
                self.rnn,
                getattr(self, "PR_bi", False),
                self.skip_n,
                self.skip_pool,
            )

        x = self.B(x)
        x = self.dropout_ext(x)

        if self.out_len is not None:
            if isinstance(self.O, nn.ModuleList):
                slopes = torch.cat(
                    [
                        head(x).reshape(
                            x.shape[0], 1, self.out_len, self.out_width
                        )
                        for head in self.O
                    ],
                    dim=1,
                )
            else:
                slopes = self.O(x).reshape(
                    x.shape[0],
                    self.out_outputs,
                    self.out_len,
                    self.out_width,
                )
            return _integrate_piecewise_slopes(
                slopes, self.out_segment_lengths, self.out_horizon
            )

        if self.uncertainty_mode:
            if isinstance(self.O, nn.ModuleList):
                raw_output = torch.cat(
                    [
                        head(x).reshape(
                            x.shape[0], 1, self.uncertainty_length, 2
                        )
                        for head in self.O
                    ],
                    dim=1,
                )
            else:
                raw_output = self.O(x).reshape(
                    x.shape[0],
                    self.uncertainty_outputs,
                    self.uncertainty_length,
                    2,
                )
            values = self.uncertainty_activation(raw_output[..., 0])
            confidence = torch.sigmoid(raw_output[..., 1])
            return torch.stack((values, confidence), dim=-1)

        if self.tau_mode:
            if isinstance(self.O, nn.ModuleList):
                output = torch.cat(
                    [
                        head(x).reshape(x.shape[0], 1, *self.tau_shape[1:])
                        for head in self.O
                    ],
                    dim=1,
                )
            else:
                output = self.O(x).reshape(x.shape[0], *self.tau_shape)
            return torch.sigmoid(output)

        if isinstance(self.O, nn.ModuleList):
            output = torch.cat(
                [
                    head(x).reshape(x.shape[0], 1, *self.multi_out_shape)
                    for head in self.O
                ],
                dim=1,
            )
        else:
            output = self.O(x)
        return output


class MimicDense(nn.Module):
    """Apply a Mimic output-head stack to post-PR embeddings."""

    def __init__(
        self,
        dim_i,
        dim_f=(1, 1, 1),
        O_mods=3,
        O_cf_pu_m=1,
        cf_ns=1,
        activations=nn.ReLU(),
        activation_f=None,
        norm="batch",
        order="before",
        O_dropout=0.2,
    ):
        super().__init__()
        dim_i = tuple(dim_i)
        dim_f = tuple(dim_f)
        if len(dim_i) != 3 or dim_i[1:] != (1, 1):
            raise ValueError("MimicDense inputs must have shape (channels, 1, 1).")
        if len(dim_f) != 3 or dim_f[1:] != (1, 1):
            raise ValueError("MimicDense outputs must have shape (outputs, 1, 1).")
        if dim_i[0] <= 0 or dim_f[0] <= 0:
            raise ValueError("MimicDense channel counts must be positive.")
        if O_mods <= 0:
            raise ValueError("O_mods must be positive.")
        if O_cf_pu_m is not None and O_cf_pu_m <= 0:
            raise ValueError("O_cf_pu_m must be positive.")

        self.dim_i = dim_i
        self.dim_f = dim_f
        self.O = nn.Sequential(
            *tp.Prong_X(
                dim_i=dim_i,
                dim_f=dim_f,
                mods=O_mods,
                cf_ns=cf_ns,
                cf_pu=(
                    None
                    if O_cf_pu_m is None
                    else O_cf_pu_m * dim_i[0]
                ),
                activations=activations,
                activation_f=activation_f,
                norm=norm,
                order=order,
                dropout=O_dropout,
                out=True,
            )
        )

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != self.dim_i:
            raise ValueError(
                f"Expected input shape (observations, {self.dim_i}), "
                f"got {tuple(x.shape)}."
            )
        return self.O(x)


def Reset_Mimic(mimic):
    if mimic.multi_in:
        for sub_mimic in mimic.sub_mimics:
            for layer in sub_mimic.kE.modules():
                if isinstance(layer, nn.Conv2d):
                    layer.reset_parameters()
            _reset_pr_module(sub_mimic.PR)
    else:
        for layer in mimic.kE.modules():
            if isinstance(layer, nn.Conv2d):
                layer.reset_parameters()
        _reset_pr_module(mimic.PR)

    if isinstance(mimic.O, nn.ModuleList):
        for head in mimic.O:
            for layer in head.modules():
                if isinstance(layer, nn.Conv2d):
                    layer.reset_parameters()
    elif isinstance(mimic.O, nn.Sequential):
        if len(mimic.O) > 1 or mimic.out_len is not None:
            for layer in mimic.O.modules():
                if isinstance(layer, nn.Conv2d):
                    layer.reset_parameters()

    if mimic.out_len is not None:
        trajectory_heads = (
            mimic.O if isinstance(mimic.O, nn.ModuleList) else [mimic.O]
        )
        for head in trajectory_heads:
            _initialize_trajectory_head(head)

    return mimic


class Dual_Mimic(nn.Module):
    def __init__(
        self,
        dim_f=(1, 1, 1),
        late_comb=True,
        A_dim_i=(1, 249, 4),
        A_kE_k=15,
        A_kE_cf_m=100,
        A_kE_ck_base=4,
        A_PR_ck_base=5,
        A_PR_pk_base=2,
        A_PR_pk_s=2,
        A_P_ck=None,
        B_dim_i=(1, 249, 4),
        B_kE_k=15,
        B_kE_cf_m=100,
        B_kE_ck_base=4,
        B_PR_ck_base=5,
        B_PR_pk_base=2,
        B_PR_pk_s=2,
        B_P_ck=None,
        PR_layer=None,
        PR_num_layers=1,
        PR_bi=True,
        cf_ns=1,
        kE_freeze=False,
        kE_OneByOne=False,
        PR_pool_func=nn.MaxPool2d,
        PR_cf_m=2,
        O_mods=3,
        O_cf_pu_m=2,
        O_dropout=0,
        activations=nn.ReLU(),
        activation_f=None,
        norm="batch",
        order="before",
        skip_n=False,
        skip_pool_func=take_first_pool,
    ):
        super(Dual_Mimic, self).__init__()

        trunc = not late_comb
        kE_ck_grouped = False

        mimic_shared_args = {
            "dim_f": dim_f,
            "trunc": trunc,
            "PR_layer": PR_layer,
            "PR_num_layers": PR_num_layers,
            "PR_bi": PR_bi,
            "cf_ns": cf_ns,
            "kE_freeze": kE_freeze,
            "skip_n": skip_n,
            "skip_pool_func": skip_pool_func,
            "kE_ck_grouped": kE_ck_grouped,
            "kE_OneByOne": kE_OneByOne,
            "PR_pool_func": PR_pool_func,
            "PR_cf_m": PR_cf_m,
            "O_mods": O_mods,
            "O_cf_pu_m": O_cf_pu_m,
            "O_dropout": O_dropout,
            "activations": activations,
            "norm": norm,
            "order": order,
        }

        mimic_A_args = {
            "dim_i": A_dim_i,
            "kE_k": A_kE_k,
            "kE_cf_m": A_kE_cf_m,
            "kE_ck_base": A_kE_ck_base,
            "P_ck": A_P_ck,
            "PR_ck_base": A_PR_ck_base,
            "PR_pk_base": A_PR_pk_base,
            "PR_pk_s": A_PR_pk_s,
            **mimic_shared_args,
        }
        mimic_B_args = {
            "dim_i": B_dim_i,
            "kE_k": B_kE_k,
            "kE_cf_m": B_kE_cf_m,
            "kE_ck_base": B_kE_ck_base,
            "P_ck": B_P_ck,
            "PR_ck_base": B_PR_ck_base,
            "PR_pk_base": B_PR_pk_base,
            "PR_pk_s": B_PR_pk_s,
            **mimic_shared_args,
        }

        self.late_comb = late_comb

        if late_comb:
            self.ultraA = Mimic(**mimic_A_args)
            self.ultraB = Mimic(**mimic_B_args)
            self.O = nn.Identity()
        else:
            self.ultraA = Mimic(**mimic_A_args)
            self.ultraB = Mimic(**mimic_B_args)

            if PR_layer is not None:
                if PR_layer not in [nn.GRU, nn.LSTM, nn.Conv2d]:
                    PR_cf_m = 1

            A_kE_f = A_kE_cf_m * A_dim_i[0]
            A_mid_f = PR_cf_m * A_kE_f

            B_kE_f = B_kE_cf_m * B_dim_i[0]
            B_mid_f = PR_cf_m * B_kE_f

            if PR_layer in [nn.GRU, nn.LSTM] and PR_bi:
                hid_f = A_mid_f // 2
                A_mid_f = hid_f * 2

                hid_f = B_mid_f // 2
                B_mid_f = hid_f * 2

            AB_mid_f = int(A_mid_f + B_mid_f)
            dim_mid = (AB_mid_f, 1, 1)

            O_args = {
                "dim_i": dim_mid,
                "dim_f": dim_f,
                "mods": O_mods,
                "cf_ns": cf_ns,
                "cf_pu": (
                    None
                    if O_cf_pu_m is None
                    else int(O_cf_pu_m * AB_mid_f)
                ),
                "activations": activations,
                "norm": norm,
                "order": order,
                "dropout": O_dropout,
                "out": True,
            }
            self.O = nn.Sequential(*tp.Prong_X(**O_args))

        self.FA = activation_f if activation_f is not None else nn.Identity()

    def forward(self, x1, x2):
        x1 = self.ultraA(x1)
        x2 = self.ultraB(x2)

        if self.late_comb:
            xcomb = x1 + x2
        else:
            xcomb = torch.cat([x1, x2], dim=1)

        xcomb = self.O(xcomb)
        return self.FA(xcomb)


def Reset_Dual_Mimic(dual_mimic):
    for mimic in [dual_mimic.ultraA, dual_mimic.ultraB]:
        Reset_Mimic(mimic)

    lex = len(dual_mimic.O)

    if lex > 1:
        for i in np.arange(lex):
            if isinstance(dual_mimic.O[i], nn.Conv2d):
                dual_mimic.O[i].reset_parameters()

        print("done reset mod")

    return dual_mimic
