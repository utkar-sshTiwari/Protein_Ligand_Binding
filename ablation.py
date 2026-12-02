"""Ablation studies: change ONE thing, keep everything else fixed, and see how accuracy, size and speed move.

    python ablation.py --list                                   # show the plan and the number of runs, train nothing
    python ablation.py --suite inputs --epochs 10               # which input does each model really use?
    python ablation.py --suite deepdta widedta graphdta --epochs 10 --seeds 3
    python ablation.py --suite size --epochs 10                 # learning curve over the training-set size
    python ablation.py --epochs 2 --subset 1500 --max-rows 6    # quick smoke run
Results are saved after every run and re-used when you restart (resume). Tables: runs/ablation/<suite>.md
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from deepdta.registry import build_experiment
from deepdta.trainer import fit_model, set_seed

COLS = ["suite", "model", "factor", "value", "seed", "test_ci", "test_mse", "test_rmse", "test_pearson",
        "best_epoch", "params", "seconds"]


def row(model, factor, value, overrides=None, ablate=None, train_frac=1.0):
    return {"model": model, "factor": factor, "value": str(value), "overrides": overrides or {}, "ablate": ablate, "train_frac": train_frac}


def _sweep(model, factor, values, key=None, **extra):
    return [row(model, factor, v, {key or factor: v, **extra}) for v in values]


def build_suites():
    S = {}
    S["inputs"] = [row(m, "input", v, ablate=a) for m in ("deepdta", "widedta", "graphdta_gin")
                   for v, a in (("both", None), ("drug only", "protein"), ("protein only", "drug"))]
    S["deepdta"] = ([row("deepdta", "default", "default")]
                    + _sweep("deepdta", "protein kernel", (4, 12), "protein_kernel")
                    + _sweep("deepdta", "SMILES kernel", (6, 8), "smiles_kernel")
                    + _sweep("deepdta", "filters", (16, 64), "filters")
                    + _sweep("deepdta", "embedding dim", (64, 256), "embed_dim")
                    + _sweep("deepdta", "dropout", (0.0, 0.3), "dropout")
                    + _sweep("deepdta", "protein max length", (600, 1500), "protein_max_len")
                    + _sweep("deepdta", "SMILES max length", (60, 100), "smiles_max_len")
                    + _sweep("deepdta", "learning rate", (1e-4, 1e-2), "lr")
                    + _sweep("deepdta", "batch size", (64, 512), "batch_size"))
    S["widedta"] = ([row("widedta", "default", "default")]
                    + [row("widedta", "modules", "+".join(m), {"modules": m}) for m in (("ps",), ("ls",), ("ps", "pdm", "ls"), ("ps", "ls", "lmcs"), ("ps", "pdm", "ls", "lmcs"))]
                    + _sweep("widedta", "kernel", (4, 8, 12))
                    + _sweep("widedta", "protein word length", (1, 2, 4), "ps_k")
                    + _sweep("widedta", "SMILES word length", (4, 6, 10), "ls_k")
                    + [row("widedta", "SMILES notation", "plain SMILES", {"deepsmiles": False})]
                    + _sweep("widedta", "dropout", (0.0, 0.1, 0.5))
                    + _sweep("widedta", "protein max words", (500, 1500), "ps_len")
                    + _sweep("widedta", "learning rate", (1e-4, 1e-2), "lr"))
    S["graphdta"] = ([row(f"graphdta_{a}", "architecture", a) for a in ("gcn", "gin", "gat", "gat_gcn")]
                     + _sweep("graphdta_gin", "GIN layers", (3, 7), "gin_layers")
                     + _sweep("graphdta_gin", "dropout", (0.0, 0.4))
                     + _sweep("graphdta_gin", "protein max length", (500, 1200), "protein_max_len")
                     + _sweep("graphdta_gin", "learning rate", (1e-4, 1e-3), "lr")
                     + _sweep("graphdta_gin", "batch size", (128, 256), "batch_size"))
    S["size"] = [row(m, "train fraction", f"{int(f * 100)}%", train_frac=f)
                 for m in ("deepdta", "widedta", "graphdta_gin") for f in (0.1, 0.25, 0.5, 1.0)]
    return S


def plan(suites):
    """Flat run list with the shared 'default' runs added once: [(suite, row)]. The baseline of each model is its default row."""
    S, out = build_suites(), []
    for name in suites:
        out += [(name, r) for r in S[name]]
    return out


def key(suite, r, seed):
    return (suite, r["model"], r["factor"], r["value"], str(seed))


def baseline_of(model, rows):
    """Default configuration of a model = its 'both inputs' / 'default' / 'gin' / '100%' row (first that exists)."""
    for f, v in (("default", "default"), ("input", "both"), ("architecture", model.replace("graphdta_", "")), ("train fraction", "100%")):
        hit = [r for r in rows if r["model"] == model and r["factor"] == f and r["value"] == v]
        if hit:
            return hit
    return []


def mean_std(rs, k):
    return float(np.mean([float(r[k]) for r in rs])), float(np.std([float(r[k]) for r in rs]))


def make_table(rows, suite):
    """Markdown table for one suite: metrics (mean ± std over seeds) and the change versus the model's baseline row."""
    rows = [r for r in rows if r["suite"] == suite]
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mrows = [r for r in rows if r["model"] == model]
        base = baseline_of(model, rows) or baseline_of(model, mrows)
        b_ci, b_mse = (mean_std(base, "test_ci")[0], mean_std(base, "test_mse")[0]) if base else (None, None)
        out += [f"**{model}**", "", "| Factor | Value | CI ↑ | MSE ↓ | Pearson | ΔCI | ΔMSE | Params | s/run |", "|---|---|---|---|---|---|---|---|---|"]
        for fv in dict.fromkeys((r["factor"], r["value"]) for r in mrows):
            rs = [r for r in mrows if (r["factor"], r["value"]) == fv]
            ci, mse, pr = mean_std(rs, "test_ci"), mean_std(rs, "test_mse"), mean_std(rs, "test_pearson")
            f = lambda m: f"{m[0]:.3f} ± {m[1]:.3f}" if len(rs) > 1 else f"{m[0]:.3f}"
            d = lambda x, b: "–" if b is None else f"{x - b:+.3f}"
            out.append(f"| {fv[0]} | {fv[1]} | {f(ci)} | {f(mse)} | {f(pr)} | {d(ci[0], b_ci)} | {d(mse[0], b_mse)} | "
                       f"{int(float(rs[0]['params'])):,} | {np.mean([float(r['seconds']) for r in rs]):.0f} |")
        out.append("")
    return "\n".join(out)


def main():
    S = build_suites()
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", nargs="+", default=list(S), choices=list(S))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", type=int, default=0, help="train pairs per run (smoke test); 0 = all")
    ap.add_argument("--eval-subset", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0, help="only the first N planned runs of each suite (smoke test)")
    ap.add_argument("--prosite", default=None, help="prosite.dat, needed for WideDTA rows that use the pdm module")
    ap.add_argument("--mcs-cache", default=None)
    ap.add_argument("--no-deepsmiles", action="store_true")
    ap.add_argument("--data-root", default="data/davis")
    ap.add_argument("--out-dir", default="runs/ablation")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--list", action="store_true", help="print the plan and stop")
    a = ap.parse_args()

    runs = []
    for name in a.suite:
        rs = S[name][:a.max_rows] if a.max_rows else S[name]
        runs += [(name, r) for r in rs]
    if a.list:
        for name, r in runs:
            print(f"{name:9s} {r['model']:16s} {r['factor']:22s} {r['value']:14s} {r['overrides'] or ''} {r['ablate'] or ''}")
        print(f"\n{len(runs)} configurations x {a.seeds} seed(s) = {len(runs) * a.seeds} training runs of {a.epochs} epochs")
        return

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    done = list(csv.DictReader(open(csv_path))) if csv_path.exists() else []
    seen = {(r["suite"], r["model"], r["factor"], r["value"], r["seed"]) for r in done}
    device = torch.device(a.device)

    for name, r in runs:
        for s in range(a.seeds):
            seed = a.seed + s
            if key(name, r, seed) in seen:
                continue
            ov = dict(r["overrides"])
            if "pdm" in ov.get("modules", ()):
                if not a.prosite:
                    print(f"skip {r['model']} {r['value']}: needs --prosite"); continue
                ov["prosite_path"] = a.prosite
            if "lmcs" in ov.get("modules", ()) and a.mcs_cache:
                ov["mcs_cache"] = a.mcs_cache
            set_seed(seed)
            exp = build_experiment(r["model"], a.data_root, a.subset, a.eval_subset, deepsmiles=not a.no_deepsmiles,
                                   overrides=ov, ablate=r["ablate"], train_frac=r["train_frac"])
            set_seed(seed)
            print(f"\n=== [{name}] {r['model']} | {r['factor']} = {r['value']} | seed {seed} | train/val/test {exp['sizes']} ===", flush=True)
            res = fit_model(exp["model"], *exp["loaders"], a.epochs, exp["lr"], device, log=None)
            t = res["test"]
            rec = {"suite": name, "model": r["model"], "factor": r["factor"], "value": r["value"], "seed": seed,
                   "test_ci": t["ci"], "test_mse": t["mse"], "test_rmse": t["rmse"], "test_pearson": t["pearson"],
                   "best_epoch": res["best_epoch"], "params": res["n_params"], "seconds": round(res["seconds"], 1)}
            print(f"-> CI {t['ci']:.3f}  MSE {t['mse']:.3f}  Pearson {t['pearson']:.3f}  ({res['n_params']:,} params, {res['seconds']:.0f}s)", flush=True)
            done.append({k: str(v) for k, v in rec.items()}); seen.add(key(name, r, seed))
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(done)

    for name in a.suite:
        if any(r["suite"] == name for r in done):
            (out / f"{name}.md").write_text(make_table(done, name) + "\n")
            print(f"\n## {name}\n" + make_table(done, name))
    print(f"\nsaved in {out}/")


if __name__ == "__main__":
    main()
