import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SFIBlock(nn.Module):
    def __init__(self, d_model=128, top_k=8, self_loop=1.0):
        super().__init__()
        if d_model < 2 or top_k < 1 or self_loop <= 0:
            raise ValueError("Invalid graph configuration")
        self.d_model, self.top_k, self.self_loop = d_model, top_k, self_loop
        self.n_bands, self.single_band, self.spectral_split = 3, False, True
        self.graph_score, self.graph_topology, self.fusion = "cosine", "all", "gated"
        self.polynomial_orders = (2, 3, 4)
        self._init_sfi(True, True)

    def _init_sfi(self, adaptive, cross_band):
        d_model, orders, graph_score, fusion = (
            self.d_model,
            self.polynomial_orders,
            self.graph_score,
            self.fusion,
        )
        self.branch_count = 1 if self.single_band else self.n_bands
        self.band_projection = nn.ModuleList(
            [nn.Linear(self.d_model, self.d_model) for _ in range(self.branch_count)]
        )
        gate_extra = self.branch_count
        self.gate = (
            None
            if fusion == "equal" or self.branch_count == 1
            else nn.Sequential(
                nn.Linear(self.d_model + gate_extra, self.d_model // 2),
                nn.GELU(),
                nn.Linear(self.d_model // 2, self.branch_count),
            )
        )
        if hasattr(self, "num_class"):
            self.classifier = nn.Linear(self.d_model, self.num_class)

        if self.self_loop < 0:
            raise ValueError("Nonnegative edge weights required")
        self.adaptive = adaptive
        self.register_buffer("bank", self._make_filter_bank(orders, self.n_bands))
        if adaptive:
            self.router = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, len(orders)),
            )
        self.cross_band = bool(cross_band and self.branch_count > 1)
        if self.cross_band:
            self.norm = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.mix = nn.Linear(d_model, d_model, bias=False)
        if graph_score == "attention":
            self.graph_query = nn.Linear(d_model, d_model, bias=False)
            self.graph_key = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _make_filter_bank(orders, n_bands):

        import numpy as np

        rows = []
        for degree in orders:
            bands = [[0.0] * 5 for _ in range(n_bands)]
            for j in range(degree + 1):
                if n_bands == 3:
                    lower = upper = 0 if j == 0 else 2 if j == degree else 1
                    fraction = 0.0
                else:
                    position = j * (n_bands - 1) / degree
                    lower = int(math.floor(position))
                    upper = min(n_bands - 1, lower + 1)
                    fraction = position - lower

                poly = (
                    (np.polynomial.Polynomial([0.5, 0.5]) ** j)
                    * (np.polynomial.Polynomial([0.5, -0.5]) ** (degree - j))
                    * math.comb(degree, j)
                )
                cheb = poly.convert(kind=np.polynomial.Chebyshev).coef
                for band, share in ((lower, 1.0 - fraction), (upper, fraction)):
                    if share == 0:
                        continue
                    bands[band][: len(cheb)] = [
                        a + float(b) * share
                        for a, b in zip(bands[band][: len(cheb)], cheb)
                    ]
            rows.append(bands)
        return torch.tensor(rows, dtype=torch.float32)

    def build_graph(self, nodes: torch.Tensor):

        if self.graph_score == "cosine":
            normalized = F.normalize(nodes, p=2, dim=-1, eps=1e-8)
            sim = torch.bmm(normalized, normalized.transpose(1, 2))
        elif self.graph_score == "correlation":
            centered = nodes - nodes.mean(dim=-1, keepdim=True)
            normalized = F.normalize(centered, p=2, dim=-1, eps=1e-8)
            sim = torch.bmm(normalized, normalized.transpose(1, 2))
        else:
            q = F.normalize(self.graph_query(nodes), dim=-1, eps=1e-8)
            k = F.normalize(self.graph_key(nodes), dim=-1, eps=1e-8)
            sim = torch.bmm(q, k.transpose(1, 2))
        sim = sim.clamp_min(0.0)
        n = sim.shape[-1]
        diagonal = torch.eye(n, dtype=torch.bool, device=sim.device).unsqueeze(0)
        sim = sim.masked_fill(diagonal, 0.0)
        if self.graph_topology == "within_channel":
            node_channel = torch.arange(n, device=sim.device) // self.n_patches
            allowed = node_channel[:, None] == node_channel[None, :]
            sim = sim.masked_fill(~allowed.unsqueeze(0), 0.0)
        elif self.graph_topology == "no_cross_channel_patch":
            node_channel = torch.arange(n, device=sim.device) // self.n_patches
            node_patch = torch.arange(n, device=sim.device) % self.n_patches
            allowed = (node_channel[:, None] == node_channel[None, :]) | (
                node_patch[:, None] == node_patch[None, :]
            )
            sim = sim.masked_fill(~allowed.unsqueeze(0), 0.0)
        if self.graph_topology == "dense":
            directed = sim
        else:
            k = min(self.top_k, n - 1)
            top_values, top_indices = torch.topk(
                sim, k=k, dim=-1, largest=True, sorted=False
            )
            directed = torch.zeros_like(sim).scatter(-1, top_indices, top_values)
        adjacency = 0.5 * (directed + directed.transpose(1, 2))
        adjacency = adjacency + self.self_loop * torch.eye(
            n, device=sim.device, dtype=sim.dtype
        )
        degree = adjacency.sum(dim=-1).clamp_min(1e-8)
        inv_sqrt_degree = degree.rsqrt()
        normalized_adjacency = (
            inv_sqrt_degree.unsqueeze(-1) * adjacency * inv_sqrt_degree.unsqueeze(-2)
        )
        laplacian = (
            torch.eye(n, device=sim.device, dtype=sim.dtype).unsqueeze(0)
            - normalized_adjacency
        )
        return adjacency, normalized_adjacency, laplacian

    def filter_nodes(self, nodes, norm_adj):

        if self.adaptive:
            weights = self.router(nodes.mean(1)).softmax(-1)
        else:
            weights = nodes.new_full(
                (nodes.size(0), len(self.polynomial_orders)),
                1 / len(self.polynomial_orders),
            )
        coeff = torch.einsum("bp,pfk->bfk", weights, self.bank)
        prev, curr = nodes, -torch.bmm(norm_adj, nodes)
        bands = coeff[:, :, 0, None, None] * prev[:, None]
        for k in range(1, 5):
            bands = bands + coeff[:, :, k, None, None] * curr[:, None]
            if k < 4:
                prev, curr = curr, -2 * torch.bmm(norm_adj, curr) - prev
        if not self.spectral_split:
            bands = nodes.unsqueeze(1).expand(-1, self.n_bands, -1, -1)
        if self.single_band:
            bands = bands[:, self.n_bands // 2 : self.n_bands // 2 + 1]
        return bands, weights, coeff

    def forward(self, x, return_details=False):
        if x.ndim not in (3, 4) or x.shape[-1] != self.d_model:
            raise ValueError("Expected [B,N,D] or [B,C,P,D]")
        nodes = x.reshape(x.shape[0], -1, self.d_model)
        adjacency, norm_adj, laplacian = self.build_graph(nodes)
        bands, weights, coeff = self.filter_nodes(nodes, norm_adj)

        energy = bands.square().mean(-1).transpose(1, 2)
        h = torch.stack(
            [F.gelu(proj(z)) for proj, z in zip(self.band_projection, bands.unbind(1))],
            dim=2,
        )
        if self.cross_band:
            q, k, v = self.qkv(self.norm(h)).chunk(3, dim=-1)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.d_model)
            cross = scores.softmax(dim=-1)
            h = h + self.mix(cross @ v)
        elif return_details:
            cross = torch.eye(self.branch_count, device=h.device, dtype=h.dtype).expand(
                *h.shape[:2], self.branch_count, self.branch_count
            )
        if self.gate is None:
            gate = h.new_full(h.shape[:3], 1.0 / self.branch_count)
        else:
            if not self.spectral_split:
                order_context = F.interpolate(
                    weights.unsqueeze(1),
                    size=self.branch_count,
                    mode="linear",
                    align_corners=True,
                ).squeeze(1)
                gate_context = order_context[:, None, :].expand(-1, nodes.shape[1], -1)
            else:
                gate_context = energy
            gate = self.gate(torch.cat([nodes, gate_context], -1)).softmax(-1)

        y = (gate.unsqueeze(-1) * h).sum(2).reshape_as(x)
        if not return_details:
            return y
        details = dict(
            nodes=nodes,
            adjacency=adjacency,
            normalized_adjacency=norm_adj,
            laplacian=laplacian,
            coefficients=coeff,
            order_weights=weights,
            cross_attention=cross,
            gate=gate,
            node_band_energy=energy,
            filter_responses=coeff,
            branch_count=self.branch_count,
            bands=bands,
        )
        return y, {
            k: v.detach() if torch.is_tensor(v) else v for k, v in details.items()
        }
