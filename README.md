# DeepDTA · WideDTA · GraphDTA on Davis

Protein–ligand binding affinity (pKd) prediction with three deep-learning families, one data split, one metric set,
a benchmark, an ablation suite and tests. PyTorch, no PyTorch Geometric needed.

| Family | Drug is read as | Protein is read as | Train script |
|---|---|---|---|
| DeepDTA | SMILES characters | amino-acid characters | `train.py` |
| WideDTA | SMILES words (DeepSMILES 8-mers), optional substructure words | 3-residue words, optional PROSITE motif words | `train_widedta.py` |
| GraphDTA (gcn, gin, gat, gat_gcn) | molecular graph | amino-acid sequence | `train_graphdta.py` |

## 1. Setup (Arch Linux)

```bash
sudo pacman -S --needed python python-pip git graphviz     # graphviz is optional (model-graph picture)
./setup.sh              # creates .venv and installs everything   (use ./setup.sh cpu for CPU-only PyTorch)
. .venv/bin/activate
./download_data.sh      # Davis dataset -> data/davis   (from the original DeepDTA repository)
pytest -q               # ~80 tests, about a minute
```

- NVIDIA GPU: install the driver (`sudo pacman -S nvidia nvidia-utils`); the default PyTorch wheel brings its own CUDA runtime, and every script uses the GPU automatically (`--device cpu` to force CPU).
- Arch ships the newest Python, and PyTorch/RDKit wheels can lag behind it. If `pip` finds no matching wheel, use an older Python: `PYTHON=python3.12 ./setup.sh` (get one with `uv python install 3.12` or the AUR).

## 2. Run

```bash
# quick check (about a minute each)
python train.py          --epochs 1 --subset 1500 --out-dir runs/smoke
python train_widedta.py  --epochs 1 --subset 1500
python train_graphdta.py --epochs 1 --subset 1500 --arch gin

# real runs (CPU: roughly 1.5-3.5 minutes per epoch on one core; much faster on a GPU)
python train.py          --epochs 30
python train_widedta.py  --modules ps ls --epochs 30
python train_graphdta.py --arch gin --epochs 30            # gcn | gin | gat | gat_gcn

# compare everything (writes runs/benchmark/results.md, results.csv, benchmark.png)
python benchmark.py --epochs 30 --seeds 3
python benchmark.py --epochs 30 --seeds 3 --lr 0.001 --batch-size 256     # same training budget for all models

# ablations: change one factor at a time (resumes if interrupted; tables in runs/ablation/*.md)
python ablation.py --list                                   # plan + number of runs, trains nothing
python ablation.py --suite inputs --epochs 30 --seeds 3     # drug only / protein only / both
python ablation.py --suite deepdta widedta graphdta size --epochs 30 --seeds 3

# inspect a trained DeepDTA model
python evaluate.py    --ckpt runs/deepdta_davis/best.pt
python sensitivity.py --ckpt runs/deepdta_davis/best.pt      # what happens to the prediction when the input changes
python predict.py --protein-id AAK1 --smiles "CC1=C2C=C(C=CC2=NN1)C3=CC(=CN=C3)OCC(CC4=CC=CC=C4)N"
python visualize.py                                          # torchviz graph of the model
tensorboard --logdir runs
```

Optional WideDTA modules: **PDM** needs `prosite.dat` from https://ftp.expasy.org/databases/prosite/
(`--prosite data/prosite.dat`); **LMCS** builds its own substructure vocabulary with RDKit (`--mcs-cache data/davis/lmcs_vocab.json`).
Example: `python train_widedta.py --modules ps pdm ls lmcs --prosite data/prosite.dat --mcs-cache data/davis/lmcs_vocab.json`.

Every training run writes `best.pt`, `history.csv`, `training_curves.png`, `test_scatter.png` and `test_results.json` to its `runs/<name>/` folder.

## 3. Protocol (identical for all models)

Official DeepDTA folds: four training folds (20,036 pairs) train the model, the fifth (5,010) picks the best epoch, the fixed test fold
(5,010) is scored once. Metrics: CI, MSE, RMSE, Pearson. Each model keeps its own paper's learning rate and batch size unless you force
`--lr` / `--batch-size`. This is stricter than the original GraphDTA code, which chose its best epoch on the test set, so scores are not
directly comparable with published tables.

## 4. Files

| Path | What it is |
|---|---|
| `deepdta/data.py`, `config.py`, `model.py` | DeepDTA data pipeline, settings, network |
| `deepdta/words.py`, `prosite.py`, `lmcs.py`, `widedta_data.py`, `widedta_model.py` | WideDTA |
| `deepdta/graphdta_data.py`, `graphdta_model.py` | GraphDTA (molecule graphs, dense GCN/GIN/GAT layers) |
| `deepdta/engine.py`, `trainer.py`, `metrics.py`, `report.py` | training loop, metrics, plots (shared by all models) |
| `deepdta/registry.py` | builds any model + its data; hooks for the ablations |
| `benchmark.py`, `ablation.py` | model comparison and ablation suites |
| `train*.py`, `evaluate.py`, `predict.py`, `sensitivity.py`, `visualize.py` | command-line tools |
| `tests/` | unit tests (data, padding, metrics, PROSITE parser, layer equivalence with PyTorch Geometric, ablation plumbing) |

The Davis data belongs to its original authors (Davis et al., 2011; distributed with DeepDTA, Öztürk et al., 2018) and is downloaded
from their repository, not bundled here.
