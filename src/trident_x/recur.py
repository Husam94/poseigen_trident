import copy

import torch
from torch import nn

from trident_x.mimic import Mimic
import trident_x.prongs as tp


class Recur(nn.Module):
    """Apply an independent poseigen recurrent branch to each input track."""

    def __init__(
        self,
        dim_i: tuple[int, int, int],
        dim_f: tuple[int, int, int],
        kE_k: int = 5,
        kE_cf_m: int = 10,
        kE_ck_base: int | None = None,
        PR_layer: type[nn.Module] = nn.GRU,
        PR_num_layers: int = 1,
        PR_bi: bool = False,
        PR_cf_m: float = 1.5,
        O_mods: int = 1,
        O_cf_pu_m: float = 1.0,
        O_dropout: float = 0.0,
        activations: nn.Module | None = None,
        norm: str | None = None,
        norm_all: bool = True,
        order: str = 'before',
    ) -> None:
        super().__init__()

        if len(dim_i) != 3 or dim_i[2] != 1:
            raise ValueError(f'Expected dim_i=(tracks, length, 1), got {dim_i}.')
        if len(dim_f) != 3 or dim_f[1:] != (1, 1):
            raise ValueError(f'Expected dim_f=(outputs, 1, 1), got {dim_f}.')
        if kE_k < 1 or kE_k > dim_i[1]:
            raise ValueError(f'kE_k must be between 1 and input length {dim_i[1]}.')
        if kE_cf_m < 1 or PR_num_layers < 1 or PR_cf_m <= 0:
            raise ValueError('Embedding and recurrent dimensions must be positive.')
        if PR_layer not in (nn.GRU, nn.LSTM):
            raise ValueError('PR_layer must be torch.nn.GRU or torch.nn.LSTM.')
        if O_mods < 1 or O_cf_pu_m <= 0:
            raise ValueError('The dense head requires positive depth and width.')
        if not 0 <= O_dropout < 1:
            raise ValueError('O_dropout must be in the range [0, 1).')
        if not isinstance(norm_all, bool):
            raise ValueError('norm_all must be a bool.')
        self.dim_i = tuple(dim_i)
        self.dim_f = tuple(dim_f)
        self.track_count, self.sequence_length, _ = self.dim_i
        self.action_count = self.dim_f[0]
        self.kE_cf_m = kE_cf_m
        self.PR_cf_m = PR_cf_m
        self.PR_bi = PR_bi
        self.O_mods = O_mods
        self.O_cf_pu_m = O_cf_pu_m
        self.O_dropout = O_dropout

        activation = activations if activations is not None else nn.LeakyReLU()
        self.track_nets = nn.ModuleList(
            [
                Mimic(
                    dim_i=(1, self.sequence_length, 1),
                    dim_f=(1, 1, 1),
                    trunc=True,
                    kE_k=kE_k,
                    kE_cf_m=kE_cf_m,
                    kE_ck_base=kE_ck_base,
                    P_ck=None,
                    PR_cf_m=PR_cf_m,
                    PR_layer=PR_layer,
                    PR_num_layers=PR_num_layers,
                    PR_bi=PR_bi,
                    O_mods=1,
                    O_dropout=0.0,
                    activations=copy.deepcopy(activation),
                    activation_f=None,
                    norm=norm if norm_all else None,
                    order=order,
                )
                for _ in range(self.track_count)
            ]
        )

        branch_width = int(PR_cf_m * kE_cf_m)
        if PR_bi:
            branch_width = 2 * (branch_width // 2)
        combined_width = self.track_count * branch_width
        dense_width = max(1, int(combined_width * O_cf_pu_m))

        dense_layers = tp.Prong_X(
            dim_i=(combined_width, 1, 1),
            dim_f=(dense_width, 1, 1),
            mods=O_mods,
            cf_i=dense_width,
            cf_pu=dense_width,
            activations=copy.deepcopy(activation),
            norm=norm,
            order=order,
            dropout=O_dropout,
            out=False,
        )
        dense_layers.append(nn.Conv2d(dense_width, self.action_count, kernel_size=1))
        if self.action_count > 1:
            dense_layers.append(nn.Softmax(dim=1))
        self.dense = nn.Sequential(*dense_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != self.dim_i:
            raise ValueError(
                f'Expected input shape (observations, {self.dim_i}), '
                f'got {tuple(x.shape)}.'
            )
        track_embeddings = [
            branch(x[:, track_index:track_index + 1])
            for track_index, branch in enumerate(self.track_nets)
        ]
        combined = torch.cat(track_embeddings, dim=1)
        return self.dense(combined)
