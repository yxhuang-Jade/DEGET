from typing import List, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import nn


class MLP(nn.Module):


    def __init__(self, hidden_sizes: Sequence[int], dropout: float = 0.0):
        super().__init__()
        hidden_sizes = [int(x) for x in hidden_sizes]
        if len(hidden_sizes) < 2:
            raise ValueError('hidden_sizes must contain input and output dimensions')
        modules = []
        for index, (input_size, output_size) in enumerate(zip(hidden_sizes[:-1], hidden_sizes[1:])):
            modules.append(nn.Dropout(p=float(dropout)))
            modules.append(nn.Linear(input_size, output_size))
            if index != len(hidden_sizes) - 2:
                modules.append(nn.ReLU())
        self.mlp = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class QuantizationLayer(nn.Module):


    def __init__(
        self,
        latent_size: int,
        codebook_size: int,
        low_usage_threshold: int,
        decay: float = 0.99,
        eps: float = 1.0e-5,
        kmeans_seed: int = 2024,
    ):
        super().__init__()
        self.dim = int(latent_size)
        self.n_embed = int(codebook_size)
        self.decay = float(decay)
        self.eps = float(eps)
        self.low_usage_threshold = int(low_usage_threshold)
        self.kmeans_seed = int(kmeans_seed)
        embed = torch.zeros(self.dim, self.n_embed)
        self.embed = nn.Parameter(embed, requires_grad=False)
        self.register_buffer('cluster_size', torch.zeros(self.n_embed))
        self.register_buffer('embed_avg', embed.clone())

    def _distances(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x.pow(2).sum(1, keepdim=True)
            - 2.0 * x @ self.embed
            + self.embed.pow(2).sum(0, keepdim=True)
        )

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.embed.transpose(0, 1))

    def encode_to_id(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.dim)
        embed_ind = self._distances(flat).argmin(dim=1)
        return embed_ind.view(*x.shape[:-1])

    def forward(self, x: torch.Tensor):
        embed_ind = self._distances(x).argmin(dim=1)
        embed_onehot = F.one_hot(embed_ind, self.n_embed).type(x.dtype)
        embed_ind = embed_ind.view(*x.shape[:-1])
        quantize = self.embed_code(embed_ind)

        if self.training:
            embed_onehot_sum = embed_onehot.sum(0)
            embed_sum = x.transpose(0, 1) @ embed_onehot
            self.cluster_size.data.mul_(self.decay).add_(embed_onehot_sum, alpha=1.0 - self.decay)
            self.embed_avg.data.mul_(self.decay).add_(embed_sum, alpha=1.0 - self.decay)

            small_clusters = self.cluster_size < 1.0
            n_small_clusters = int(small_clusters.sum().item())
            if self.low_usage_threshold != -1 and n_small_clusters > self.low_usage_threshold:
                sampled_indices = torch.randint(0, x.size(0), (n_small_clusters,), device=x.device)
                sampled_values = x[sampled_indices].clone().detach()
                self.embed.data[:, small_clusters] = sampled_values.T
                self.embed_avg.data[:, small_clusters] = self.embed.data[:, small_clusters].clone()
                self.cluster_size.data[small_clusters] = 0.99

            n = self.cluster_size.sum()
            cluster_size = (
                (self.cluster_size + self.eps)
                / (n + self.n_embed * self.eps)
                * n
            )
            self.embed.data.copy_(self.embed_avg / cluster_size.unsqueeze(0).clamp_min(self.eps))
        else:
            n_small_clusters = int((self.cluster_size < 1.0).sum().item())

        quant_loss = F.mse_loss(quantize.detach(), x)
        quantize = x + (quantize - x).detach()
        return quantize, quant_loss, n_small_clusters, embed_ind

    @torch.no_grad()
    def generate_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        data = x.detach().cpu().numpy()
        if data.shape[0] < self.n_embed:
            repeats = int(np.ceil(float(self.n_embed) / float(max(data.shape[0], 1))))
            data = np.tile(data, (repeats, 1))
        try:
            kmeans = KMeans(
                n_clusters=self.n_embed,
                n_init='auto',
                random_state=self.kmeans_seed,
            ).fit(data)
        except TypeError:

            kmeans = KMeans(
                n_clusters=self.n_embed,
                n_init=10,
                random_state=self.kmeans_seed,
            ).fit(data)
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
        self.embed.data.copy_(centers.view(self.n_embed, self.dim).T.contiguous())
        self.embed_avg.data.copy_(self.embed.data)
        counts = np.bincount(kmeans.labels_, minlength=self.n_embed)
        self.cluster_size.data.copy_(torch.tensor(counts, dtype=torch.float32, device=device))
        embed_ind = self._distances(x).argmin(dim=1)
        return x - self.embed_code(embed_ind)


class ResidualQuantizationLayer(nn.Module):
    def __init__(
        self,
        n_codebooks: int,
        codebook_size: Union[int, List[int]],
        latent_size: int,
        low_usage_threshold: int,
        decay: float = 0.99,
        eps: float = 1.0e-5,
        kmeans_seed: int = 2024,
    ):
        super().__init__()
        self.n_codebooks = int(n_codebooks)
        self.latent_size = int(latent_size)
        if isinstance(codebook_size, int):
            self.codebook_sizes = [int(codebook_size)] * self.n_codebooks
        else:
            self.codebook_sizes = [int(x) for x in codebook_size]
            if len(self.codebook_sizes) != self.n_codebooks:
                raise ValueError('codebook_size list length must equal n_codebooks')
        self.quantization_layers = nn.ModuleList([
            QuantizationLayer(
                latent_size=self.latent_size,
                codebook_size=size,
                low_usage_threshold=low_usage_threshold,
                decay=decay,
                eps=eps,
                kmeans_seed=int(kmeans_seed) + level,
            )
            for level, size in enumerate(self.codebook_sizes)
        ])

    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]
        quantized_x = torch.zeros(batch_size, self.latent_size, device=x.device, dtype=x.dtype)
        sum_quant_loss = x.new_zeros(())
        num_small_clusters = 0
        output = torch.empty(batch_size, self.n_codebooks, dtype=torch.long, device=x.device)
        residual = x
        for level, layer in enumerate(self.quantization_layers):
            quant, quant_loss, n_small, output[:, level] = layer(residual)
            residual = residual - quant
            quantized_x = quantized_x + quant
            sum_quant_loss = sum_quant_loss + quant_loss
            num_small_clusters += int(n_small)
        return output, quantized_x, num_small_clusters, sum_quant_loss

    @torch.no_grad()
    def generate_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        residual = x
        for layer in self.quantization_layers:
            residual = layer.generate_codebook(residual, device)
        return residual

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        outputs = []
        for layer in self.quantization_layers:
            ids = layer.encode_to_id(residual)
            outputs.append(ids)
            residual = residual - layer.embed_code(ids)
        return torch.stack(outputs, dim=-1)


class RQVAEModel(nn.Module):


    def __init__(
        self,
        hidden_sizes: Sequence[int],
        n_codebooks: int,
        codebook_size: Union[int, List[int]],
        dropout: float,
        low_usage_threshold: int,
        decay: float = 0.99,
        kmeans_seed: int = 2024,
    ):
        super().__init__()
        hidden_sizes = [int(x) for x in hidden_sizes]
        self.hidden_sizes = hidden_sizes
        self.encoder = MLP(hidden_sizes, dropout=dropout)
        self.quantization_layer = ResidualQuantizationLayer(
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            latent_size=hidden_sizes[-1],
            low_usage_threshold=low_usage_threshold,
            decay=decay,
            kmeans_seed=kmeans_seed,
        )
        self.decoder = MLP(hidden_sizes[::-1], dropout=dropout)

    def forward(self, x: torch.Tensor):
        encoded = self.encoder(x)
        _, quantized_x, num_small_clusters, quant_loss = self.quantization_layer(encoded)
        decoded = self.decoder(quantized_x)
        return decoded, quant_loss, num_small_clusters

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        return self.quantization_layer.encode(encoded)

    @torch.no_grad()
    def generate_codebook(self, x: torch.Tensor, device: torch.device):
        encoded = self.encoder(x)
        self.quantization_layer.generate_codebook(encoded, device)
