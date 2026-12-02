"""Train GraphDTA on Davis (drug = molecular graph, protein = sequence CNN).

    python train_graphdta.py --arch gin --epochs 30
    python train_graphdta.py --arch gat_gcn --epochs 2 --subset 1500        # quick smoke run
Architectures: gcn | gin | gat | gat_gcn
"""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from deepdta.graphdta_data import GraphConfig, GraphDataset, load_graphdta
from deepdta.graphdta_model import ARCHS, build_graphdta
from deepdta.report import plot_history, plot_scatter
from deepdta.trainer import fit_model, set_seed


def main():
    D = GraphConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=D.data_root)
    ap.add_argument("--arch", default=D.arch, choices=sorted(ARCHS))
    ap.add_argument("--epochs", type=int, default=D.epochs)
    ap.add_argument("--batch-size", type=int, default=D.batch_size)
    ap.add_argument("--lr", type=float, default=D.lr)
    ap.add_argument("--dropout", type=float, default=D.dropout)
    ap.add_argument("--seed", type=int, default=D.seed)
    ap.add_argument("--subset", type=int, default=0, help="use only N train pairs (smoke test)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = GraphConfig(data_root=a.data_root, arch=a.arch, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                      dropout=a.dropout, seed=a.seed)
    set_seed(cfg.seed)
    out = Path(a.out_dir or f"runs/graphdta_{cfg.arch}"); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)

    data = load_graphdta(cfg)
    b = data.base
    if a.subset:
        b.train_idx, b.val_idx, b.test_idx = b.train_idx[:a.subset], b.val_idx[:max(a.subset // 4, 1)], b.test_idx[:max(a.subset // 4, 1)]
    print(f"GraphDTA-{cfg.arch} | train {len(b.train_idx)} val {len(b.val_idx)} test {len(b.test_idx)} | "
          f"drugs {data.X.shape[0]} (up to {data.X.shape[1]} atoms) | device {device}")
    mk = lambda idx, shuffle: DataLoader(GraphDataset(data, idx), batch_size=cfg.batch_size, shuffle=shuffle)
    loaders = mk(b.train_idx, True), mk(b.val_idx, False), mk(b.test_idx, False)
    model = build_graphdta(cfg)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out / "tensorboard"))
    except Exception:
        pass
    res = fit_model(model, *loaders, cfg.epochs, cfg.lr, device, ckpt_path=out / "best.pt",
                    ckpt_extra={"config": cfg.to_dict()}, writer=writer)
    if writer:
        writer.close()

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=res["history"][0].keys()); w.writeheader(); w.writerows(res["history"])
    plot_history(res["history"], out / "training_curves.png")
    test_m = {**res["test"], "best_epoch": res["best_epoch"]}
    print("TEST:", json.dumps(test_m, indent=2))
    json.dump(test_m, open(out / "test_results.json", "w"), indent=2)
    plot_scatter(res["trues"], res["preds"], test_m, out / "test_scatter.png")
    print(f"results saved in {out}/")


if __name__ == "__main__":
    main()
