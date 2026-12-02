"""'If I change X in the input, what does the prediction do?'  Probes a trained DeepDTA model (no retraining).
    python sensitivity.py --ckpt runs/deepdta_davis/best.pt
Tests on test-set pairs: keep only the first k protein residues / SMILES characters, randomly replace m SMILES characters,
shuffle protein residues, or give every pair a random OTHER drug and/or protein. Reports CI, MSE and the mean |change| of the
predicted pKd. (Corrupted SMILES are usually not valid molecules: this measures sensitivity, not chemistry.)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from deepdta.config import Config
from deepdta.data import load_davis
from deepdta.metrics import concordance_index
from deepdta.model import DeepDTA


@torch.no_grad()
def predict_arrays(model, drug, protein, bs=250):
    model.eval()
    return np.concatenate([model(torch.from_numpy(drug[i:i + bs]).long(), torch.from_numpy(protein[i:i + bs]).long()).numpy()
                           for i in range(0, len(drug), bs)])


def truncate(arr, k):
    out = arr.copy(); out[:, k:] = 0
    return out


def shuffle_within(arr, rng):
    out = arr.copy()
    for row in out:
        n = int((row > 0).sum())
        row[:n] = row[:n][rng.permutation(n)]
    return out


def corrupt(arr, m, vocab_size, rng):
    out = arr.copy()
    for row in out:
        n = int((row > 0).sum())
        for q in rng.choice(n, size=min(m, n), replace=False):
            new = rng.integers(1, vocab_size + 1)
            while new == row[q]:
                new = rng.integers(1, vocab_size + 1)
            row[q] = new
    return out


def shuffle_across(arr, rng):
    return arr[rng.permutation(len(arr))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/deepdta_davis/best.pt")
    ap.add_argument("--data-root", default="data/davis")
    ap.add_argument("--n", type=int, default=1000, help="number of test pairs to probe")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ckpt = torch.load(a.ckpt, map_location="cpu")
    cfg = Config(**{**ckpt["config"], "data_root": a.data_root})
    data = load_davis(cfg)
    model = DeepDTA(len(ckpt["smiles_vocab"]), len(ckpt["protein_vocab"]), cfg)
    model.load_state_dict(ckpt["model_state"])
    rng = np.random.default_rng(a.seed)
    out_dir = Path(a.out_dir or Path(a.ckpt).parent); out_dir.mkdir(parents=True, exist_ok=True)

    ks = data.test_idx[:a.n]
    drug0, prot0, y = data.drug_enc[data.rows[ks]], data.protein_enc[data.cols[ks]], data.labels[ks]
    base = predict_arrays(model, drug0, prot0)

    def score(drug, prot):
        p = predict_arrays(model, drug, prot)
        return {"ci": concordance_index(y, p), "mse": float(np.mean((y - p) ** 2)),
                "mean_abs_change": float(np.mean(np.abs(p - base))), "mean_shift": float(np.mean(p - base))}

    results = {"baseline": score(drug0, prot0)}
    print(f"\nBASELINE on {len(ks)} test pairs: CI {results['baseline']['ci']:.3f}  MSE {results['baseline']['mse']:.3f}")

    def table(title, rows):
        print(f"\n{title}\n{'setting':>30} | {'CI':>6} | {'MSE':>6} | {'mean |change|':>13} | {'mean shift':>10}")
        for name, r in rows.items():
            print(f"{name:>30} | {r['ci']:6.3f} | {r['mse']:6.3f} | {r['mean_abs_change']:13.3f} | {r['mean_shift']:+10.3f}")

    p_ks = [25, 50, 100, 200, 400, 800, cfg.protein_max_len]
    results["protein_truncate"] = {str(k): score(drug0, truncate(prot0, k)) for k in p_ks}
    table("1. Keep only the first k protein residues", {f"k={k}": results["protein_truncate"][str(k)] for k in p_ks})
    s_ks = [5, 10, 20, 40, 60, cfg.smiles_max_len]
    results["smiles_truncate"] = {str(k): score(truncate(drug0, k), prot0) for k in s_ks}
    table("2. Keep only the first k SMILES characters", {f"k={k}": results["smiles_truncate"][str(k)] for k in s_ks})
    ms, vs = [1, 2, 4, 8, 16], len(ckpt["smiles_vocab"])
    results["smiles_corrupt"] = {str(m): score(corrupt(drug0, m, vs, rng), prot0) for m in ms}
    table("3. Randomly replace m SMILES characters", {f"m={m}": results["smiles_corrupt"][str(m)] for m in ms})
    results["breaking"] = {"original": results["baseline"],
                           "protein residues shuffled": score(drug0, shuffle_within(prot0, rng)),
                           "drug swapped (random other)": score(shuffle_across(drug0, rng), prot0),
                           "protein swapped (random other)": score(drug0, shuffle_across(prot0, rng)),
                           "both swapped": score(shuffle_across(drug0, rng), shuffle_across(prot0, rng))}
    table("4. Destroy order, or break the drug-protein pairing", results["breaking"])
    json.dump(results, open(out_dir / "sensitivity.json", "w"), indent=2)

    b = results["baseline"]["ci"]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    for axis, xs, key, xl, title in [(ax[0, 0], p_ks, "protein_truncate", "protein residues kept", "1. Truncating the protein"),
                                     (ax[0, 1], s_ks, "smiles_truncate", "SMILES characters kept", "2. Truncating the drug string")]:
        axis.plot(xs, [results[key][str(k)]["ci"] for k in xs], "o-")
        axis.axhline(b, ls="--", c="gray"); axis.axhline(0.5, ls=":", c="red"); axis.set(xlabel=xl, ylabel="test CI", title=title)
    ax[1, 0].plot(ms, [results["smiles_corrupt"][str(m)]["mean_abs_change"] for m in ms], "o-")
    ax[1, 0].set(xlabel="SMILES characters randomly replaced", ylabel="mean |change in predicted pKd|", title="3. Corrupting the drug string")
    names = list(results["breaking"])
    ax[1, 1].barh(names, [results["breaking"][n]["ci"] for n in names]); ax[1, 1].axvline(0.5, ls=":", c="red")
    ax[1, 1].set(xlabel="test CI", title="4/5. Breaking the input")
    fig.tight_layout(); fig.savefig(out_dir / "sensitivity.png", dpi=150); plt.close(fig)
    print(f"\nsaved {out_dir}/sensitivity.json and sensitivity.png")


if __name__ == "__main__":
    main()
