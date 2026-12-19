import math
import random
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import SFIBlock
from .augmentation import get_augmentation


class TemporalSelfAttention(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by n_heads={n_heads}"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):

        b, p, _ = x.shape
        qkv = self.qkv(x).reshape(b, p, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if return_attention:
            weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = torch.softmax(weights, dim=-1)
            out = torch.matmul(self.attn_dropout(weights), v)
        else:
            weights = None
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
            )
        out = out.transpose(1, 2).reshape(b, p, self.d_model)
        return self.out_dropout(self.proj(out)), weights


class TemporalTransformerBlock(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = TemporalSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        attn_out, weights = self.attn(x, return_attention=return_attention)
        x = self.norm1(x + self.residual_dropout(attn_out))
        x = self.norm2(x + self.ffn(x))
        return x, weights


class TemporalMLPMixerBlock(nn.Module):

    def __init__(self, n_patches: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.token_norm = nn.LayerNorm(d_model)
        self.token_mlp = nn.Sequential(
            nn.Linear(n_patches, 4 * n_patches),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * n_patches, n_patches),
            nn.Dropout(dropout),
        )
        self.channel_norm = nn.LayerNorm(d_model)
        self.channel_mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        token_features = self.token_norm(x).transpose(1, 2)
        x = x + self.token_mlp(token_features).transpose(1, 2)
        x = x + self.channel_mlp(self.channel_norm(x))
        return x, None


class TemporalCNNBlock(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        y = self.norm(x).transpose(1, 2)
        y = self.activation(self.conv1(y))
        y = self.dropout(self.conv2(y)).transpose(1, 2)
        return x + self.residual_dropout(y), None


class SFINet(SFIBlock):

    def __init__(
        self,
        seq_len: int,
        enc_in: int,
        num_class: int,
        patch_len: int = 32,
        stride: int = 16,
        d_model: int = 128,
        n_heads: int = 8,
        e_layers: int = 2,
        dropout: float = 0.0,
        top_k: int = 8,
        self_loop: float = 1.0,
        adaptive: bool = True,
        cross_band: bool = True,
        n_bands: int = 3,
        spectral_split: bool = True,
        fusion: str = "gated",
        graph_score: str = "cosine",
        graph_topology: str = "all",
        encoder_type: str = "transformer",
        polynomial_orders: Iterable[int] = (2, 3, 4),
        single_band: bool = False,
        augmentations=None,
    ):
        nn.Module.__init__(self)
        if seq_len < patch_len:
            raise ValueError("seq_len must be at least patch_len")
        self.seq_len = int(seq_len)
        self.enc_in = int(enc_in)
        self.num_class = int(num_class)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.n_patches = 1 + (self.seq_len - self.patch_len) // self.stride
        self.n_nodes = self.enc_in * self.n_patches
        self.d_model = int(d_model)
        self.top_k = min(int(top_k), self.n_nodes - 1)
        self.self_loop = float(self_loop)

        if not 1 <= int(n_bands) <= 5:
            raise ValueError("n_bands must be between 1 and 5")
        if fusion not in {"gated", "equal"}:
            raise ValueError("fusion must be 'gated' or 'equal'")
        if graph_score not in {"cosine", "correlation", "attention"}:
            raise ValueError("graph_score must be cosine, correlation, or attention")
        if graph_topology not in {
            "all",
            "within_channel",
            "no_cross_channel_patch",
            "dense",
        }:
            raise ValueError("Unknown graph_topology")
        if encoder_type not in {"transformer", "mlp", "cnn"}:
            raise ValueError("encoder_type must be transformer, mlp, or cnn")
        orders = tuple(int(p) for p in polynomial_orders)
        if not orders or any(p not in (2, 3, 4) for p in orders):
            raise ValueError("polynomial_orders must contain values from 2, 3, 4")
        self.n_bands = int(n_bands)
        self.spectral_split = bool(spectral_split)
        self.fusion = fusion
        self.graph_score = graph_score
        self.graph_topology = graph_topology
        self.encoder_type = encoder_type
        self.polynomial_orders = orders
        self.single_band = bool(single_band)

        self.patch_projection = nn.Linear(self.patch_len, self.d_model)
        self.patch_dropout = nn.Dropout(dropout)
        self.register_buffer(
            "position_embedding",
            self._sinusoidal_position(self.n_patches, self.d_model),
        )
        if encoder_type == "transformer":
            encoder_blocks = [
                TemporalTransformerBlock(self.d_model, n_heads, dropout)
                for _ in range(e_layers)
            ]
        elif encoder_type == "mlp":
            encoder_blocks = [
                TemporalMLPMixerBlock(self.n_patches, self.d_model, dropout)
                for _ in range(e_layers)
            ]
        else:
            encoder_blocks = [
                TemporalCNNBlock(self.d_model, dropout) for _ in range(e_layers)
            ]
        self.temporal_encoder = nn.ModuleList(encoder_blocks)

        self._init_sfi(adaptive, cross_band)
        aug_specs = list(augmentations or ["none"])
        self.augmentations = nn.ModuleList(
            [get_augmentation(spec) for spec in aug_specs]
        )

    @staticmethod
    def _sinusoidal_position(length: int, d_model: int) -> torch.Tensor:
        position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(length, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        return pe.unsqueeze(0)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or len(self.augmentations) == 0:
            return x

        x = x.clone()
        aug = self.augmentations[random.randrange(len(self.augmentations))]
        return aug(x)

    def encode_nodes(self, x: torch.Tensor, return_attention: bool = False):

        if x.ndim != 3:
            raise ValueError(f"Expected input [B,T,C], got {tuple(x.shape)}")
        if x.shape[1] != self.seq_len or x.shape[2] != self.enc_in:
            raise ValueError(
                f"Expected [B,{self.seq_len},{self.enc_in}], got {tuple(x.shape)}"
            )
        x = self._augment(x).transpose(1, 2).contiguous()
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        b, c, p, _ = patches.shape
        tokens = patches.reshape(b * c, p, self.patch_len)
        tokens = self.patch_dropout(
            self.patch_projection(tokens) + self.position_embedding
        )

        attention_maps = []
        for layer in self.temporal_encoder:
            tokens, weights = layer(tokens, return_attention=return_attention)
            if return_attention and weights is not None:
                attention_maps.append(
                    weights.reshape(b, c, weights.shape[1], p, p).detach()
                )
        tokens = tokens.reshape(b, c, p, self.d_model)
        nodes = tokens.reshape(b, self.n_nodes, self.d_model)
        if return_attention:
            if attention_maps:
                return nodes, torch.stack(attention_maps, dim=0)
            return nodes, nodes.new_empty((0, b, c, 0, p, p))
        return nodes, None

    def forward(self, x, return_details=False, return_embedding=False):
        nodes, attention = self.encode_nodes(x, return_attention=return_details)
        result = super().forward(nodes, return_details)
        if return_details:
            result, details = result
        pooled = result.mean(1)
        logits = self.classifier(pooled)
        if return_details:
            return logits, dict(details, pooled=pooled.detach(), attention=attention)
        return (logits, pooled) if return_embedding else logits
