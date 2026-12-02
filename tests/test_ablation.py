import json
import pickle

import numpy as np
import pytest
import torch

pytest.importorskip("rdkit")
from ablation import baseline_of, build_suites, key, make_table, plan
from deepdta.registry import build_experiment

LIG = {"d1": "CCOC(=O)C1CCCCC1", "d2": "CC(C)Cc1ccccc1", "d3": "CCN(CC)CCNC(=O)c1ccc(N)cc1"}
PRO = {"p1": "MKVLAGGKSTAAGLLKSV", "p2": "AAGLLKSAAVVMKVLAG", "p3": "KKKGSGKTAAVLMKVAA", "p4": "VVVMAGGLKSTAAKKGS"}


@pytest.fixture
def fake_root(tmp_path):
    (tmp_path / "folds").mkdir()
    json.dump(LIG, open(tmp_path / "ligands_can.txt", "w")); json.dump(PRO, open(tmp_path / "proteins.txt", "w"))
    Y = np.random.default_rng(0).uniform(10, 5000, (3, 4)); Y[1, 2] = np.nan
    pickle.dump(Y, open(tmp_path / "Y", "wb"))
    json.dump([[2, 3], [4, 5], [6, 7], [8, 9], [10]], open(tmp_path / "folds" / "train_fold_setting1.txt", "w"))
    json.dump([0, 1], open(tmp_path / "folds" / "test_fold_setting1.txt", "w"))
    return tmp_path


def test_every_planned_run_has_a_unique_key():
    runs = plan(list(build_suites()))
    keys = [key(s, r, 42) for s, r in runs]
    assert len(keys) == len(set(keys)) > 40


def test_every_model_in_every_suite_has_a_baseline_row():
    S = build_suites()
    for suite, rows in S.items():
        for model in {r["model"] for r in rows}:
            assert baseline_of(model, rows), (suite, model)


def test_override_changes_the_model(fake_root):
    a = build_experiment("graphdta_gin", str(fake_root), protein_max_len=20, overrides={"gin_layers": 3})["model"]
    b = build_experiment("graphdta_gin", str(fake_root), protein_max_len=20, overrides={"gin_layers": 7})["model"]
    assert sum(p.numel() for p in b.parameters()) > sum(p.numel() for p in a.parameters())
    w = build_experiment("widedta", str(fake_root), overrides={"modules": ("ps",), "ps_len": 30, "kernel": 3})
    assert len(next(iter(w["loaders"][0]))) == 2                    # one module + label


def test_lr_and_batch_size_overrides_reach_the_trainer(fake_root):
    e = build_experiment("graphdta_gcn", str(fake_root), protein_max_len=20, overrides={"lr": 0.123, "batch_size": 2})
    assert e["lr"] == 0.123 and e["batch_size"] == 2 and next(iter(e["loaders"][0]))[-1].shape[0] <= 2


def test_ablate_blanks_only_the_chosen_input(fake_root):
    full = next(iter(build_experiment("graphdta_gcn", str(fake_root), protein_max_len=20, batch_size=4)["loaders"][1]))
    nod = next(iter(build_experiment("graphdta_gcn", str(fake_root), protein_max_len=20, batch_size=4, ablate="drug")["loaders"][1]))
    nop = next(iter(build_experiment("graphdta_gcn", str(fake_root), protein_max_len=20, batch_size=4, ablate="protein")["loaders"][1]))
    x, adj, mask, prot, y = full
    assert (nod[0] == 0).all() and (nod[1] == 0).all() and torch.equal(nod[2], mask) and torch.equal(nod[3], prot)
    assert (nop[3] == 0).all() and torch.equal(nop[0], x) and torch.equal(nop[4], y)       # labels are never touched


def test_widedta_ablate_maps_modules_to_sides(fake_root):
    kw = dict(batch_size=4, overrides={"modules": ("ps", "ls"), "ps_len": 12, "ls_len": 10, "kernel": 3, "ls_k": 4}, deepsmiles=False)
    nod = next(iter(build_experiment("widedta", str(fake_root), ablate="drug", **kw)["loaders"][1]))
    nop = next(iter(build_experiment("widedta", str(fake_root), ablate="protein", **kw)["loaders"][1]))
    assert (nod[1] == 0).all() and (nod[0] > 0).any()               # ls zeroed, ps kept
    assert (nop[0] == 0).all() and (nop[1] > 0).any()


def test_train_frac_shrinks_only_the_training_set(fake_root):
    e = build_experiment("graphdta_gcn", str(fake_root), protein_max_len=20, train_frac=0.5)
    full = build_experiment("graphdta_gcn", str(fake_root), protein_max_len=20)
    assert e["sizes"][0] == max(1, int(full["sizes"][0] * 0.5)) and e["sizes"][1:] == full["sizes"][1:]


def test_invalid_ablate_rejected(fake_root):
    with pytest.raises(ValueError):
        build_experiment("graphdta_gcn", str(fake_root), ablate="both")


def test_table_has_deltas_against_the_baseline():
    base = {"suite": "t", "model": "m", "factor": "default", "value": "default", "seed": "1", "test_ci": "0.8", "test_mse": "0.5",
            "test_pearson": "0.6", "params": "100", "seconds": "10"}
    other = dict(base, factor="dropout", value="0.3", test_ci="0.7", test_mse="0.6")
    md = make_table([base, other], "t")
    assert "| dropout | 0.3 | 0.700 | 0.600 | 0.600 | -0.100 | +0.100 | 100 | 10 |" in md
