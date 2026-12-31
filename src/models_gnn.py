"""Graph batching and pure-PyTorch GNN / D-MPNN / hyD-MPNN architectures."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _slice_ranges(ptr: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts = ptr[ids]
    sizes = ptr[ids + 1] - starts
    offsets = np.cumsum(sizes) - sizes
    shift = np.repeat(offsets - starts, sizes)
    return np.arange(len(shift), dtype=np.int64) - shift, sizes, offsets - starts


class GraphBatcher:
    """Pack arbitrary molecule index subsets into disjoint-union PyTorch graph batches."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.a = arrays
        self.atom_dim = int(arrays["x"].shape[1])
        self.bond_dim = int(arrays["edge_attr"].shape[1])

    def batch(self, ids: np.ndarray, device: str, desc: np.ndarray | None = None) -> dict:
        ids = np.asarray(ids, dtype=np.int64)
        a = self.a
        nodes, n_nodes, node_shift = _slice_ranges(a["node_ptr"], ids)
        edges, n_edges, edge_shift = _slice_ranges(a["edge_ptr"], ids)
        data = {
            "x": a["x"][nodes],
            "edge_attr": a["edge_attr"][edges],
            "edge_index": a["edge_index"][:, edges] + np.repeat(node_shift, n_edges),
            "rev_edge_idx": a["rev_edge_idx"][edges] + np.repeat(edge_shift, n_edges),
            "batch": np.repeat(np.arange(len(ids), dtype=np.int64), n_nodes),
        }
        if desc is not None:
            data["desc"] = desc[ids].astype(np.float32, copy=False)
        out = {k: torch.from_numpy(v).to(device) for k, v in data.items()}
        out["num_graphs"] = len(ids)
        return out


def _sum(h: torch.Tensor, group: torch.Tensor, n: int) -> torch.Tensor:
    return h.new_zeros((n, *h.shape[1:])).index_add_(0, group, h)


def _max(h: torch.Tensor, group: torch.Tensor, n: int) -> torch.Tensor:
    order = group.argsort(stable=True)
    lengths = _sum(torch.ones_like(group), group, n)
    return torch.segment_reduce(h.index_select(0, order), "max", lengths=lengths, unsafe=True)


def _softmax(scores: torch.Tensor, group: torch.Tensor, n: int) -> torch.Tensor:
    if len(scores) == 0:
        return scores
    shift = _max(scores.detach(), group, n)
    exp = (scores - shift[group]).exp()
    return exp / _sum(exp, group, n)[group]


def _mean(h: torch.Tensor, g: dict) -> torch.Tensor:
    group, n = g["batch"], g["num_graphs"]
    count = _sum(h.new_ones((len(h), 1)), group, n)
    return _sum(h, group, n) / count


def _pool(h: torch.Tensor, g: dict) -> torch.Tensor:
    return torch.cat((_mean(h, g), _max(h, g["batch"], g["num_graphs"])), dim=1)


def _mlp_head(in_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(0.1), nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))


class _GraphClassifier(nn.Module):
    def forward(self, g: dict) -> torch.Tensor:
        return self.head(self.encode(g)).squeeze(-1)


class GCNModel(_GraphClassifier):
    def __init__(self, atom_dim: int, bond_dim: int, desc_dim: int = 0, hidden: int = 64):
        super().__init__()
        self.convs = nn.ModuleList(nn.Linear(d, hidden, bias=False) for d in (atom_dim, hidden, hidden))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.convs)
        self.dropout = nn.Dropout(0.1)
        self.head = _mlp_head(2 * hidden, hidden)

    def encode(self, g: dict) -> torch.Tensor:
        h = g["x"]
        src, dst = g["edge_index"]
        inv = (1.0 + _sum(h.new_ones((len(dst), 1)), dst, len(h))).rsqrt()
        for conv, norm in zip(self.convs, self.norms):
            z = conv(h) * inv
            z = (z + _sum(z[src], dst, len(h))) * inv
            h = self.dropout(F.relu(norm(z)))
        return _pool(h, g)


class _GATConv(nn.Module):
    def __init__(self, in_dim: int, bond_dim: int, heads: int = 4, width: int = 16):
        super().__init__()
        self.heads, self.width = heads, width
        self.node = nn.Linear(in_dim, heads * width, bias=False)
        self.bond = nn.Linear(bond_dim, heads, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, width))
        self.att_dst = nn.Parameter(torch.empty(heads, width))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.dropout = nn.Dropout(0.1)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, bonds: torch.Tensor) -> torch.Tensor:
        z = self.node(h).view(len(h), self.heads, self.width)
        scores = (z * self.att_src).sum(-1)[src] + (z * self.att_dst).sum(-1)[dst] + self.bond(bonds)
        alpha = self.dropout(_softmax(F.leaky_relu(scores, 0.2), dst, len(h)))
        return _sum(alpha.unsqueeze(-1) * z[src], dst, len(h)).flatten(1)


class GATModel(_GraphClassifier):
    def __init__(self, atom_dim: int, bond_dim: int, desc_dim: int = 0):
        super().__init__()
        self.convs = nn.ModuleList(_GATConv(d, bond_dim) for d in (atom_dim, 64, 64))
        self.head = _mlp_head(128, 64)

    def encode(self, g: dict) -> torch.Tensor:
        h, bonds = g["x"], g["edge_attr"]
        loops = torch.arange(len(h), device=h.device)
        src, dst = (torch.cat((idx, loops)) for idx in g["edge_index"])
        bonds = torch.cat((bonds, bonds.new_zeros(len(h), bonds.size(1))))
        for conv in self.convs:
            h = F.elu(conv(h, src, dst, bonds))
        return _pool(h, g)


class _AttentiveUpdate(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.score = nn.Linear(2 * hidden, 1)
        self.value = nn.Linear(hidden, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.dropout = nn.Dropout(0.1)

    def forward(self, state: torch.Tensor, neighbors: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        pairs = torch.cat((state[dst], neighbors), dim=1)
        weights = _softmax(F.leaky_relu(self.score(self.dropout(pairs))), dst, len(state))
        ctx = _sum(weights * self.value(self.dropout(neighbors)), dst, len(state))
        return F.relu(self.gru(F.elu(ctx), state))


class AFPModel(_GraphClassifier):
    def __init__(self, atom_dim: int, bond_dim: int, desc_dim: int = 0, hidden: int = 64):
        super().__init__()
        self.atom = nn.Linear(atom_dim, hidden)
        self.neighbor = nn.Linear(hidden + bond_dim, hidden)
        self.steps = nn.ModuleList(_AttentiveUpdate(hidden) for _ in range(3))
        self.molecule = _AttentiveUpdate(hidden)
        self.head = _mlp_head(hidden, hidden)

    def encode(self, g: dict) -> torch.Tensor:
        h = F.leaky_relu(self.atom(g["x"]))
        src, dst = g["edge_index"]
        for i, step in enumerate(self.steps):
            nbr = F.leaky_relu(self.neighbor(torch.cat((h[src], g["edge_attr"]), dim=1))) if i == 0 else h[src]
            h = step(h, nbr, dst)
        virtual = _sum(h, g["batch"], g["num_graphs"])
        for _ in range(2):
            virtual = self.molecule(virtual, h, g["batch"])
        return virtual


class MPNNModel(_GraphClassifier):
    def __init__(self, atom_dim: int, bond_dim: int, desc_dim: int = 0, hidden: int = 32):
        super().__init__()
        self.hidden = hidden
        self.atom = nn.Linear(atom_dim, hidden)
        self.edge_net = nn.Sequential(nn.Linear(bond_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden * hidden))
        self.gru = nn.GRUCell(hidden, hidden)
        self.head = _mlp_head(2 * hidden, hidden)

    def encode(self, g: dict) -> torch.Tensor:
        h = F.relu(self.atom(g["x"]))
        src, dst = g["edge_index"]
        matrix = self.edge_net(g["edge_attr"]).view(len(src), self.hidden, self.hidden)
        for _ in range(3):
            msg = torch.bmm(matrix, h[src].unsqueeze(-1)).squeeze(-1)
            h = self.gru(_sum(msg, dst, len(h)), h)
        return _pool(h, g)


class DMPNNModel(_GraphClassifier):
    hidden_size = 300
    depth = 3

    def __init__(self, atom_dim: int, bond_dim: int, desc_dim: int = 0):
        super().__init__()
        h = self.hidden_size
        self.W_i = nn.Linear(atom_dim + bond_dim, h, bias=False)
        self.W_h = nn.Linear(h, h, bias=False)
        self.W_o = nn.Linear(atom_dim + h, h)
        self.dropout = nn.Dropout(0.1)
        self.head = _mlp_head(h, h)

    def encode(self, g: dict) -> torch.Tensor:
        x, bonds = g["x"], g["edge_attr"]
        src, dst = g["edge_index"]
        h0 = F.relu(self.W_i(torch.cat((x[src], bonds), dim=1)))
        h = h0
        for _ in range(self.depth - 1):
            incoming = _sum(h, dst, len(x))[src] - h[g["rev_edge_idx"]]
            h = self.dropout(F.relu(h0 + self.W_h(incoming)))
        atoms = F.relu(self.W_o(torch.cat((x, _sum(h, dst, len(x))), dim=1)))
        return _mean(atoms, g)


class HyDMPNNModel(DMPNNModel):
    """End-to-end graph + descriptor fusion classifier."""

    def __init__(self, atom_dim: int, bond_dim: int, desc_dim: int = 0):
        if desc_dim < 1:
            raise ValueError("hyD-MPNN requires molecular descriptors.")
        super().__init__(atom_dim, bond_dim)
        self.head = _mlp_head(self.hidden_size + desc_dim, self.hidden_size)

    def forward(self, g: dict) -> torch.Tensor:
        return self.head(torch.cat((self.encode(g), g["desc"]), dim=1)).squeeze(-1)


MODELS = {
    "GCN": GCNModel,
    "GAT": GATModel,
    "AFP": AFPModel,
    "MPNN": MPNNModel,
    "D-MPNN": DMPNNModel,
    "hyD-MPNN": HyDMPNNModel,
}
