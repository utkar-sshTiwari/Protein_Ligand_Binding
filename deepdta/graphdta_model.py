"""GraphDTA models (GCN, GIN, GAT, GAT_GCN) written in plain PyTorch on padded dense graphs.

Each molecule is a tensor X [B, N, F] (atom features), A [B, N, N] (adjacency) and mask [B, N] (True = real atom).
The graph layers do the same maths as the PyTorch Geometric layers used by the original GraphDTA code
(GCNConv, GINConv, GATConv); padded atoms are masked everywhere, so padding never changes a result.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graphdta_data import ATOM_DIM


# ---------------- graph layers ----------------
def _with_self_loops(adj):
    return adj + torch.eye(adj.size(-1), device=adj.device, dtype=adj.dtype)


class DenseGCNConv(nn.Module):
    """out = D^-1/2 (A + I) D^-1/2 · X W + b   (Kipf & Welling)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.lin = nn.Linear(cin, cout, bias=False)
        self.bias = nn.Parameter(torch.zeros(cout))
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, adj):
        a = _with_self_loops(adj)
        dinv = a.sum(-1).pow(-0.5)
        norm = dinv.unsqueeze(-1) * a * dinv.unsqueeze(-2)
        return norm @ self.lin(x) + self.bias


class DenseGINConv(nn.Module):
    """out = MLP(X + sum of neighbour features)   (GIN with eps = 0)."""

    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def forward(self, x, adj):
        return self.mlp(x + adj @ x)


class DenseGATConv(nn.Module):
    """Multi-head graph attention (Velickovic et al.): each atom weights its neighbours (and itself) by learned attention."""

    def __init__(self, cin, cout, heads=1, dropout=0.0, negative_slope=0.2):
        super().__init__()
        self.h, self.c, self.dropout, self.slope = heads, cout, dropout, negative_slope
        self.lin = nn.Linear(cin, heads * cout, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, 1, heads, cout))
        self.att_dst = nn.Parameter(torch.empty(1, 1, heads, cout))
        self.bias = nn.Parameter(torch.zeros(heads * cout))
        for p in (self.lin.weight, self.att_src, self.att_dst):
            nn.init.xavier_uniform_(p)

    def forward(self, x, adj):
        B, N, _ = x.shape
        h = self.lin(x).view(B, N, self.h, self.c)
        a_src, a_dst = (h * self.att_src).sum(-1), (h * self.att_dst).sum(-1)          # [B, N, H]
        e = F.leaky_relu(a_dst.unsqueeze(2) + a_src.unsqueeze(1), self.slope)          # [B, i, j, H]
        allowed = _with_self_loops(adj) > 0
        alpha = torch.softmax(e.masked_fill(~allowed.unsqueeze(-1), float("-inf")), dim=2)
        alpha = F.dropout(alpha, self.dropout, self.training)
        out = torch.einsum("bijh,bjhc->bihc", alpha, h).reshape(B, N, self.h * self.c)
        return out + self.bias


# ---------------- masked helpers ----------------
def masked_bn(bn, x, mask):
    """BatchNorm over real atoms only."""
    out = torch.zeros_like(x)
    out[mask] = bn(x[mask])
    return out


def gmp(x, mask):
    return x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values


def gap(x, mask):
    return (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)


def gadd(x, mask):
    return (x * mask.unsqueeze(-1)).sum(1)


# ---------------- protein branch (as in the original: the 1000 sequence positions are the conv channels) ----------------
class ProteinBranch(nn.Module):
    def __init__(self, vocab=25, embed_dim=128, n_filters=32, out_dim=128, seq_len=1000, relu=False):
        super().__init__()
        self.embed = nn.Embedding(vocab + 1, embed_dim)
        self.conv = nn.Conv1d(seq_len, n_filters, kernel_size=8)
        self.fc = nn.Linear(n_filters * (embed_dim - 7), out_dim)
        self.relu = relu

    def forward(self, t):                       # t: [B, L] integer ids
        x = self.conv(self.embed(t))            # [B, n_filters, embed_dim - 7]
        return self.fc((F.relu(x) if self.relu else x).flatten(1))


def _head(sizes, dropout):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))


# ---------------- the four networks ----------------
class GCNNet(nn.Module):
    def __init__(self, cfg, f=ATOM_DIM):
        super().__init__()
        self.c1, self.c2, self.c3 = DenseGCNConv(f, f), DenseGCNConv(f, 2 * f), DenseGCNConv(2 * f, 4 * f)
        self.g1, self.g2 = nn.Linear(4 * f, 1024), nn.Linear(1024, cfg.output_dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.prot = ProteinBranch(25, cfg.embed_dim, cfg.n_filters, cfg.output_dim, cfg.protein_max_len)
        self.head = _head([2 * cfg.output_dim, 1024, 512, 1], cfg.dropout)

    def forward(self, x, adj, mask, protein):
        m = mask.unsqueeze(-1)
        for conv in (self.c1, self.c2, self.c3):
            x = F.relu(conv(x, adj)) * m
        d = self.drop(F.relu(self.g1(gmp(x, mask))))
        d = self.drop(self.g2(d))
        return self.head(torch.cat([d, self.prot(protein)], 1)).squeeze(1)


class GINNet(nn.Module):
    def __init__(self, cfg, f=ATOM_DIM, dim=32):
        super().__init__()
        mk = lambda i: nn.Sequential(nn.Linear(i, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.convs = nn.ModuleList([DenseGINConv(mk(f if k == 0 else dim)) for k in range(cfg.gin_layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(dim) for _ in range(cfg.gin_layers)])
        self.g1 = nn.Linear(dim, cfg.output_dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.prot = ProteinBranch(25, cfg.embed_dim, cfg.n_filters, cfg.output_dim, cfg.protein_max_len)
        self.head = _head([2 * cfg.output_dim, 1024, 256, 1], cfg.dropout)

    def forward(self, x, adj, mask, protein):
        m = mask.unsqueeze(-1)
        for conv, bn in zip(self.convs, self.bns):
            x = masked_bn(bn, F.relu(conv(x, adj)) * m, mask)
        d = self.drop(F.relu(self.g1(gadd(x, mask))))
        return self.head(torch.cat([d, self.prot(protein)], 1)).squeeze(1)


class GATNet(nn.Module):
    def __init__(self, cfg, f=ATOM_DIM, heads=10):
        super().__init__()
        self.a1 = DenseGATConv(f, f, heads, cfg.dropout)
        self.a2 = DenseGATConv(f * heads, cfg.output_dim, 1, cfg.dropout)
        self.g1 = nn.Linear(cfg.output_dim, cfg.output_dim)
        self.p = cfg.dropout
        self.prot = ProteinBranch(25, cfg.embed_dim, cfg.n_filters, cfg.output_dim, cfg.protein_max_len, relu=True)
        self.head = _head([2 * cfg.output_dim, 1024, 256, 1], cfg.dropout)

    def forward(self, x, adj, mask, protein):
        m = mask.unsqueeze(-1)
        x = F.dropout(x, self.p, self.training)
        x = F.dropout(F.elu(self.a1(x, adj)) * m, self.p, self.training)
        x = F.relu(self.a2(x, adj)) * m
        d = F.relu(self.g1(gmp(x, mask)))
        return self.head(torch.cat([d, self.prot(protein)], 1)).squeeze(1)


class GATGCNNet(nn.Module):
    def __init__(self, cfg, f=ATOM_DIM, heads=10):
        super().__init__()
        self.a1, self.c2 = DenseGATConv(f, f, heads), DenseGCNConv(f * heads, f * heads)
        self.g1, self.g2 = nn.Linear(2 * f * heads, 1500), nn.Linear(1500, cfg.output_dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.prot = ProteinBranch(25, cfg.embed_dim, cfg.n_filters, cfg.output_dim, cfg.protein_max_len)
        self.head = _head([2 * cfg.output_dim, 1024, 512, 1], cfg.dropout)

    def forward(self, x, adj, mask, protein):
        m = mask.unsqueeze(-1)
        x = F.relu(self.a1(x, adj)) * m
        x = F.relu(self.c2(x, adj)) * m
        d = self.drop(F.relu(self.g1(torch.cat([gmp(x, mask), gap(x, mask)], 1))))
        return self.head(torch.cat([self.g2(d), self.prot(protein)], 1)).squeeze(1)


ARCHS = {"gcn": GCNNet, "gin": GINNet, "gat": GATNet, "gat_gcn": GATGCNNet}


def build_graphdta(cfg):
    if cfg.arch not in ARCHS:
        raise ValueError(f"unknown arch {cfg.arch!r}; choose from {sorted(ARCHS)}")
    return ARCHS[cfg.arch](cfg)
