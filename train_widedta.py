"""Train WideDTA on Davis.

    python train_widedta.py                                   # PS + LS (protein words + SMILES words)
    python train_widedta.py --modules ps ls --epochs 30
    python train_widedta.py --modules ps pdm ls --prosite data/prosite.dat
    python train_widedta.py --modules ps pdm ls lmcs --prosite data/prosite.dat --mcs-cache data/davis/lmcs_vocab.json
    python train_widedta.py --epochs 2 --subset 1500          # quick smoke run
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from deepdta.engine import evaluate, train_one_epoch
from deepdta.report import plot_history, plot_scatter
from deepdta.widedta_data import SIDE, WideConfig, WideDataset, load_widedta
from deepdta.widedta_model import WideDTA


def describe(data):
    print("module | vocab size | mean words/item | share truncated")
    for m in data.modules:
        a = data.arrays[m]
        print(f"{m:>6} | {len(data.vocabs[m]):10d} | {(a > 0).sum(1).mean():15.1f} | {(a[:, -1] > 0).mean():.2f}  ({SIDE[m]}-side, {a.shape[0]} items x {a.shape[1]})")


def main():
    D = WideConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=D.data_root)
    ap.add_argument("--modules", nargs="+", default=list(D.modules), choices=sorted(SIDE))
    ap.add_argument("--prosite", default=None, help="path to prosite.dat (needed for pdm)")
    ap.add_argument("--mcs-cache", default=None, help="json cache for the lmcs vocabulary")
    ap.add_argument("--no-deepsmiles", action="store_true", help="use plain SMILES words instead of DeepSMILES")
    ap.add_argument("--epochs", type=int, default=D.epochs)
    ap.add_argument("--batch-size", type=int, default=D.batch_size)
    ap.add_argument("--lr", type=float, default=D.lr)
    ap.add_argument("--kernel", type=int, default=D.kernel)
    ap.add_argument("--dropout", type=float, default=D.dropout)
    ap.add_argument("--seed", type=int, default=D.seed)
    ap.add_argument("--subset", type=int, default=0, help="use only N train pairs (smoke test)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = WideConfig(data_root=a.data_root, modules=tuple(a.modules), prosite_path=a.prosite, mcs_cache=a.mcs_cache,
                     deepsmiles=not a.no_deepsmiles, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                     kernel=a.kernel, dropout=a.dropout, seed=a.seed)
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    out = Path(a.out_dir or "runs/widedta_" + "_".join(cfg.modules)); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)

    data = load_widedta(cfg)
    b = data.base
    if a.subset:
        b.train_idx, b.val_idx, b.test_idx = b.train_idx[:a.subset], b.val_idx[:max(a.subset // 4, 1)], b.test_idx[:max(a.subset // 4, 1)]
    print(f"modules {cfg.modules} | train {len(b.train_idx)} val {len(b.val_idx)} test {len(b.test_idx)} | device {device}")
    describe(data)

    mk = lambda idx, shuffle: DataLoader(WideDataset(data, idx), batch_size=cfg.batch_size, shuffle=shuffle)
    train_loader, val_loader, test_loader = mk(b.train_idx, True), mk(b.val_idx, False), mk(b.test_idx, False)
    model = WideDTA({m: len(v) for m, v in data.vocabs.items()}, cfg).to(device)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer, loss_fn = torch.optim.Adam(model.parameters(), lr=cfg.lr), nn.MSELoss()

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out / "tensorboard"))
    except Exception:
        pass

    best, history = float("inf"), []
    for epoch in range(1, cfg.epochs + 1):
        train_mse = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_m, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_m["mse"], "val_ci": val_m["ci"]})
        if writer:
            writer.add_scalar("MSE/train", train_mse, epoch); writer.add_scalar("MSE/val", val_m["mse"], epoch)
            writer.add_scalar("CI/val", val_m["ci"], epoch)
        print(f"epoch {epoch:3d} | train MSE {train_mse:.4f} | val MSE {val_m['mse']:.4f} | val CI {val_m['ci']:.4f}", flush=True)
        if val_m["mse"] < best:
            best = val_m["mse"]
            torch.save({"model_state": model.state_dict(), "config": cfg.to_dict(), "vocabs": data.vocabs, "epoch": epoch}, out / "best.pt")
    if writer:
        writer.close()

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
    plot_history(history, out / "training_curves.png")

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_m, preds, trues = evaluate(model, test_loader, device)
    test_m["best_epoch"] = ckpt["epoch"]
    print("TEST:", json.dumps(test_m, indent=2))
    json.dump(test_m, open(out / "test_results.json", "w"), indent=2)
    plot_scatter(trues, preds, test_m, out / "test_scatter.png")
    print(f"results saved in {out}/")


if __name__ == "__main__":
    main()
