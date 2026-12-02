"""Compare DeepDTA, WideDTA and GraphDTA (GCN, GIN, GAT, GAT_GCN) on the SAME Davis pairs, split, seed and epochs.

    python benchmark.py --epochs 30                              # all six models
    python benchmark.py --models deepdta widedta graphdta_gin --epochs 30 --seeds 3
    python benchmark.py --epochs 2 --subset 1500                 # quick smoke run
Each model uses its own paper's learning rate / batch size unless you force --lr / --batch-size for all of them.
Output: runs/benchmark/results.csv (every run), results.md (mean +- std table) and benchmark.png.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from deepdta.registry import MODELS, build_experiment
from deepdta.trainer import fit_model, set_seed

COLS = ["model", "seed", "test_ci", "test_mse", "test_rmse", "test_pearson", "best_epoch", "val_mse", "params", "seconds", "lr", "batch_size"]


def summarize(rows):
    """-> {model: {metric: (mean, std)}} in the order the models first appear."""
    out = {}
    for name in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == name]
        out[name] = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])))
                     for k in ("test_ci", "test_mse", "test_rmse", "test_pearson")}
        out[name]["params"], out[name]["n"] = rs[0]["params"], len(rs)
    return out


def to_markdown(summary):
    lines = ["| Model | CI (higher better) | MSE (lower better) | RMSE | Pearson | Parameters | Runs |", "|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        f = lambda k: f"{s[k][0]:.3f} ± {s[k][1]:.3f}" if s["n"] > 1 else f"{s[k][0]:.3f}"
        lines.append(f"| {name} | {f('test_ci')} | {f('test_mse')} | {f('test_rmse')} | {f('test_pearson')} | {s['params']:,} | {s['n']} |")
    return "\n".join(lines)


def plot_summary(summary, path):
    names = list(summary)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in [(axes[0], "test_ci", "Test CI (higher is better)"), (axes[1], "test_mse", "Test MSE (lower is better)")]:
        ax.bar(range(len(names)), [summary[n][key][0] for n in names], yerr=[summary[n][key][1] for n in names], capsize=3)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha="right"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=1, help="repeat every model with this many seeds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", type=int, default=0, help="train pairs per run (smoke test); 0 = all")
    ap.add_argument("--eval-subset", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None, help="force one learning rate for every model")
    ap.add_argument("--batch-size", type=int, default=None, help="force one batch size for every model")
    ap.add_argument("--no-deepsmiles", action="store_true")
    ap.add_argument("--data-root", default="data/davis")
    ap.add_argument("--out-dir", default="runs/benchmark")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)

    rows = []
    for name in a.models:
        for s in range(a.seeds):
            seed = a.seed + s
            set_seed(seed)
            exp = build_experiment(name, a.data_root, a.subset, a.eval_subset, a.lr, a.batch_size, not a.no_deepsmiles)
            set_seed(seed)                       # same seed right before training, whatever the data building consumed
            print(f"\n=== {name} | seed {seed} | train/val/test {exp['sizes']} | lr {exp['lr']} batch {exp['batch_size']} ===", flush=True)
            r = fit_model(exp["model"], *exp["loaders"], a.epochs, exp["lr"], device, log=lambda m: print(m, flush=True))
            t = r["test"]
            rows.append({"model": name, "seed": seed, "test_ci": t["ci"], "test_mse": t["mse"], "test_rmse": t["rmse"],
                         "test_pearson": t["pearson"], "best_epoch": r["best_epoch"], "val_mse": r["val_best_mse"],
                         "params": r["n_params"], "seconds": round(r["seconds"], 1), "lr": exp["lr"], "batch_size": exp["batch_size"]})
            print(f"-> {name}: test CI {t['ci']:.3f} MSE {t['mse']:.3f} Pearson {t['pearson']:.3f} (best epoch {r['best_epoch']})", flush=True)
            with open(out / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)

    summary = summarize(rows)
    md = to_markdown(summary)
    (out / "results.md").write_text(md + "\n")
    plot_summary(summary, out / "benchmark.png")
    print("\n" + md + f"\n\nsaved in {out}/")


if __name__ == "__main__":
    main()
