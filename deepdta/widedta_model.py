import torch
import torch.nn as nn


class WordBlock(nn.Module):
    """One WideDTA module: Embedding -> Conv1d+ReLU -> Conv1d+ReLU -> global max-pool."""

    def __init__(self, vocab_size, embed_dim, filters, kernel):
        super().__init__()
        self.embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        f1, f2 = filters
        self.convs = nn.Sequential(nn.Conv1d(embed_dim, f1, kernel), nn.ReLU(),
                                   nn.Conv1d(f1, f2, kernel), nn.ReLU())
        self.out_dim = f2

    def forward(self, x):                    # x: [B, L] word ids
        x = self.embed(x).transpose(1, 2)    # [B, E, L]
        return self.convs(x).max(dim=2).values   # [B, f2]


class WideDTA(nn.Module):
    """1 to 4 WordBlocks (in the order given by `vocab_sizes`), concatenated, then FC 1024-1024-512-1."""

    def __init__(self, vocab_sizes, cfg):
        super().__init__()
        self.names = list(vocab_sizes)
        self.blocks = nn.ModuleDict({n: WordBlock(v, cfg.embed_dim, cfg.filters, cfg.kernel) for n, v in vocab_sizes.items()})
        joint = sum(b.out_dim for b in self.blocks.values())
        self.head = nn.Sequential(
            nn.Linear(joint, 1024), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 1))

    def forward(self, *xs):
        assert len(xs) == len(self.names), f"expected {len(self.names)} inputs {self.names}"
        z = torch.cat([self.blocks[n](x) for n, x in zip(self.names, xs)], dim=1)
        return self.head(z).squeeze(1)
