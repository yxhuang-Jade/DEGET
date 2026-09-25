from __future__ import annotations

from typing import Sequence, Union, List

import torch
from torch import nn


from rqvae import ResidualQuantizationLayer


class Stage1ProjectionMLP(nn.Module):


    def __init__(self, input_dim: int, hidden_sizes: Sequence[int], dropout: float = 0.0):
        super().__init__()
        sizes = [int(input_dim)] + [int(x) for x in hidden_sizes]
        layers = []
        for idx in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[idx], sizes[idx + 1]))
            if idx < len(sizes) - 2:
                layers.append(nn.GELU())
                if float(dropout) > 0.0:
                    layers.append(nn.Dropout(float(dropout)))
        self.net = nn.Sequential(*layers)
        self.input_dim = sizes[0]
        self.output_dim = sizes[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DEGETRQVAE(nn.Module):


    def __init__(
        self,
        input_dim: int,
        stage1_hidden_sizes: Sequence[int],
        n_codebooks: int,
        codebook_size: Union[int, List[int]],
        low_usage_threshold: int,
        decay: float = 0.99,
        kmeans_seed: int = 2024,
        decoder_dropout: float = 0.0,
    ):
        super().__init__()
        hidden = [int(x) for x in stage1_hidden_sizes]
        if not hidden:
            raise ValueError("stage1_hidden_sizes must be non-empty")
        if hidden[-1] != int(input_dim):

            raise ValueError(
                f"DEGET expects DE-stage MLP output_dim == PCA input_dim; got {hidden[-1]} vs {input_dim}"
            )

        self.input_dim = int(input_dim)
        self.stage1_hidden_sizes = hidden
        self.encoder = Stage1ProjectionMLP(self.input_dim, hidden, dropout=0.0)
        self.quantization_layer = ResidualQuantizationLayer(
            n_codebooks=int(n_codebooks),
            codebook_size=codebook_size,
            latent_size=hidden[-1],
            low_usage_threshold=int(low_usage_threshold),
            decay=float(decay),
            kmeans_seed=int(kmeans_seed),
        )



        encoder_dims = [self.input_dim] + hidden
        decoder_hidden = list(reversed(encoder_dims[1:-1])) + [self.input_dim]
        self.decoder_hidden_sizes = decoder_hidden
        self.decoder = Stage1ProjectionMLP(hidden[-1], decoder_hidden, dropout=float(decoder_dropout))

    def load_and_freeze_stage1_encoder(self, state_dict):
        self.encoder.load_state_dict(state_dict, strict=True)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)

        self.encoder.eval()
        return self

    def forward(self, pca_x: torch.Tensor):
        encoded = self.encoder(pca_x)
        _, quantized_x, num_small_clusters, quant_loss = self.quantization_layer(encoded)
        decoded = self.decoder(quantized_x)
        return decoded, quant_loss, num_small_clusters

    @torch.no_grad()
    def stage1_encode(self, pca_x: torch.Tensor) -> torch.Tensor:
        return self.encoder(pca_x)

    @torch.no_grad()
    def encode(self, pca_x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(pca_x)
        return self.quantization_layer.encode(encoded)

    @torch.no_grad()
    def generate_codebook(self, pca_x: torch.Tensor, device: torch.device):
        encoded = self.encoder(pca_x)
        self.quantization_layer.generate_codebook(encoded, device)
