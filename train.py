"""Train DeepDTA on Davis.
    python train.py --epochs 30
    python train.py --epochs 2 --subset 1500 --out-dir runs/smoke        # quick smoke run
"""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from deepdta.config import Config
from deepdta.data import AffinityDataset, load_davis, subset_split
from deepdta.model import DeepDTA
from deepdta.report import plot_history, plot_label_distribution, plot_scatter
from deepdta.trainer import fit_model, set_seed


def main():
    D = Config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=D.data_root)
    ap.add_argument("--out-dir", default="runs/deepdta_davis")
    ap.add_argument("--epochs", type=int, default=D.epochs)
    ap.add_argument("--batch-size", type=int, default=D.batch_size)
    ap.add_argument("--lr", type=float, default=D.lr)
    ap.add_argument("--seed", type=int, default=D.seed)
    ap.add_argument("--subset", type=int, default=0, help="use only N train pairs (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = Config(data_root=a.data_root, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, seed=a.seed)
    set_seed(cfg.seed)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    data = load_davis(cfg)
    if a.subset:
        subset_split(data, a.subset)
    print(f"pairs: {len(data.labels)} | train {len(data.train_idx)} val {len(data.val_idx)} test {len(data.test_idx)} | device {a.device}")
    plot_label_distribution(data.labels, out / "label_distribution.png")

    mk = lambda idx, shuffle: DataLoader(AffinityDataset(data, idx), batch_size=cfg.batch_size, shuffle=shuffle)
    loaders = mk(data.train_idx, True), mk(data.val_idx, False), mk(data.test_idx, False)
    model = DeepDTA(len(data.smiles_vocab), len(data.protein_vocab), cfg)
    print(f"model parameters: {sum(p.numel() for p in model.parameters()):,}")

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out / "tensorboard"))
    except Exception:
        pass
    res = fit_model(model, *loaders, cfg.epochs, cfg.lr, torch.device(a.device), ckpt_path=out / "best.pt",
                    ckpt_extra={"config": cfg.to_dict(), "smiles_vocab": data.smiles_vocab, "protein_vocab": data.protein_vocab},
                    writer=writer)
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
