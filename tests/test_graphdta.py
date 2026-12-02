import json
import pickle

import numpy as np
import pytest
import torch
import torch.nn as nn

pytest.importorskip("rdkit")
from deepdta.graphdta_data import (ATOM_DIM, GraphConfig, GraphDataset, build_graph_arrays, load_graphdta,
                                   smiles_to_graph)
from deepdta.graphdta_model import (ARCHS, DenseGATConv, DenseGCNConv, DenseGINConv, build_graphdta, gap, gmp,
                                    masked_bn)

LIG = {"d1": "CCOC(=O)C1CCCCC1", "d2": "CC(C)Cc1ccccc1", "d3": "CCN(CC)CCNC(=O)c1ccc(N)cc1"}
PRO = {"p1": "MKVLAGGKSTAAGLLKSV", "p2": "AAGLLKSAAVVMKVLAG", "p3": "KKKGSGKTAAVLMKVAA", "p4": "VVVMAGGLKSTAAKKGS"}


def small_cfg(arch, **kw):
    return GraphConfig(arch=arch, protein_max_len=20, dropout=0.0, **kw)


def rand_graph(B=3, N=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(B, N, ATOM_DIM, generator=g)
    a = (torch.rand(B, N, N, generator=g) > 0.6).float()
    a = ((a + a.transpose(1, 2)) > 0).float() * (1 - torch.eye(N))
    return x, a


def pad_to(x, a, n_real, N):
    """Take the first n_real atoms of each graph and pad to N atoms."""
    B = x.size(0)
    X, A, M = torch.zeros(B, N, x.size(2)), torch.zeros(B, N, N), torch.zeros(B, N, dtype=torch.bool)
    X[:, :n_real], A[:, :n_real, :n_real], M[:, :n_real] = x[:, :n_real], a[:, :n_real, :n_real], True
    return X, A, M


# ---------- molecule -> graph ----------
def test_atom_features_and_graph_of_ethanol():
    X, A = smiles_to_graph("CCO")
    assert X.shape == (3, ATOM_DIM) == (3, 78)
    assert np.allclose(X.sum(1), 1.0)                       # rows are normalised like the original code
    assert (A == A.T).all() and A.sum() == 4                # C-C and C-O bonds, both directions
    assert A[0, 1] == 1 and A[1, 2] == 1 and A[0, 2] == 0


def test_aromatic_flag_set_for_benzene():
    X, _ = smiles_to_graph("c1ccccc1")
    assert (X[:, ATOM_DIM - 1] > 0).all()


def test_padding_arrays():
    X, A, M = build_graph_arrays(["CCO", "c1ccccc1O"])
    assert X.shape == (2, 7, 78) and list(M.sum(1)) == [3, 7]
    assert (X[0, 3:] == 0).all() and (A[0, 3:, :] == 0).all() and (A[0, :, 3:] == 0).all()


def test_bad_smiles_raises():
    with pytest.raises(ValueError):
        smiles_to_graph("not-a-smiles")


# ---------- layers match PyTorch Geometric (skipped if PyG is not installed) ----------
def _edge_index(adj):
    i, j = torch.nonzero(adj, as_tuple=True)
    return torch.stack([j, i])                              # edges j -> i


def test_gcn_matches_pyg():
    pyg = pytest.importorskip("torch_geometric.nn")
    x, a = rand_graph(1, 8)
    ref = pyg.GCNConv(ATOM_DIM, 16).eval()
    mine = DenseGCNConv(ATOM_DIM, 16)
    mine.lin.weight.data.copy_(ref.lin.weight.data); mine.bias.data.copy_(ref.bias.data)
    assert torch.allclose(mine(x, a)[0], ref(x[0], _edge_index(a[0])), atol=1e-5)


def test_gin_matches_pyg():
    pyg = pytest.importorskip("torch_geometric.nn")
    x, a = rand_graph(1, 8)
    mlp = nn.Sequential(nn.Linear(ATOM_DIM, 16), nn.ReLU(), nn.Linear(16, 16))
    ref = pyg.GINConv(mlp).eval()
    assert torch.allclose(DenseGINConv(mlp)(x, a)[0], ref(x[0], _edge_index(a[0])), atol=1e-5)


def test_gat_matches_pyg():
    pyg = pytest.importorskip("torch_geometric.nn")
    x, a = rand_graph(1, 8)
    ref = pyg.GATConv(ATOM_DIM, 6, heads=4, dropout=0.0).eval()
    lin = ref.lin if getattr(ref, "lin", None) is not None else ref.lin_src
    mine = DenseGATConv(ATOM_DIM, 6, heads=4).eval()
    mine.lin.weight.data.copy_(lin.weight.data)
    mine.att_src.data.copy_(ref.att_src.data.view(1, 1, 4, 6)); mine.att_dst.data.copy_(ref.att_dst.data.view(1, 1, 4, 6))
    mine.bias.data.copy_(ref.bias.data)
    assert torch.allclose(mine(x, a)[0], ref(x[0], _edge_index(a[0])), atol=1e-5)


# ---------- masking ----------
def test_pooling_ignores_padding():
    x = torch.tensor([[[1.0], [5.0], [100.0]]])
    mask = torch.tensor([[True, True, False]])
    assert gmp(x, mask).item() == 5.0 and gap(x, mask).item() == 3.0


def test_masked_batchnorm_uses_real_atoms_only():
    bn = nn.BatchNorm1d(2).train()
    x = torch.randn(2, 5, 2)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    out = masked_bn(bn, x, mask)
    assert (out[~mask] == 0).all()
    assert abs(out[mask].mean().item()) < 1e-5


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_extra_padding_never_changes_the_output(arch):
    torch.manual_seed(0)
    m = build_graphdta(small_cfg(arch))
    x, a = rand_graph(3, 8)
    prot = torch.randint(0, 26, (3, 20))
    outs = []
    for mode in ("eval", "train"):                          # train mode checks BatchNorm too (dropout is 0)
        getattr(m, mode)()
        o1 = m(*pad_to(x, a, 6, 6), prot)
        o2 = m(*pad_to(x, a, 6, 11), prot)
        assert torch.allclose(o1, o2, atol=1e-4), (arch, mode)


# ---------- whole models ----------
@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_forward_shape_and_eval_determinism(arch):
    m = build_graphdta(small_cfg(arch)).eval()
    x, a = rand_graph(4, 8)
    args = (x, a, torch.ones(4, 8, dtype=torch.bool), torch.randint(0, 26, (4, 20)))
    assert m(*args).shape == (4,) and torch.equal(m(*args), m(*args))


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_all_parameters_get_gradients(arch):
    m = build_graphdta(small_cfg(arch))
    x, a = rand_graph(4, 8)
    nn.MSELoss()(m(x, a, torch.ones(4, 8, dtype=torch.bool), torch.randint(0, 26, (4, 20))), torch.ones(4)).backward()
    assert not [n for n, p in m.named_parameters() if p.grad is None]


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_can_overfit_a_tiny_batch(arch):
    torch.manual_seed(1)
    m = build_graphdta(small_cfg(arch))
    x, a = rand_graph(8, 8, seed=3)
    args = (x, a, torch.ones(8, 8, dtype=torch.bool), torch.randint(1, 26, (8, 20)))
    y = torch.linspace(5, 9, 8)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    first = None
    for _ in range(120):
        opt.zero_grad(); loss = nn.MSELoss()(m(*args), y); loss.backward(); opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.1 * first


def test_unknown_arch_rejected():
    with pytest.raises(ValueError):
        build_graphdta(GraphConfig(arch="nope"))


# ---------- data loading on a tiny fake dataset ----------
def test_dataset_item_uses_drug_graph_and_protein_by_index(tmp_path):
    (tmp_path / "folds").mkdir()
    json.dump(LIG, open(tmp_path / "ligands_can.txt", "w")); json.dump(PRO, open(tmp_path / "proteins.txt", "w"))
    Y = np.random.default_rng(0).uniform(10, 5000, (3, 4)); Y[1, 2] = np.nan
    pickle.dump(Y, open(tmp_path / "Y", "wb"))
    json.dump([[2, 3], [4, 5], [6, 7], [8, 9], [10]], open(tmp_path / "folds" / "train_fold_setting1.txt", "w"))
    json.dump([0, 1], open(tmp_path / "folds" / "test_fold_setting1.txt", "w"))
    d = load_graphdta(GraphConfig(data_root=str(tmp_path), protein_max_len=20))
    x, adj, mask, prot, y = GraphDataset(d, d.base.train_idx)[0]
    k = d.base.train_idx[0]
    assert torch.equal(x, torch.from_numpy(d.X[d.base.rows[k]])) and torch.equal(prot, torch.from_numpy(d.protein_enc[d.base.cols[k]]).long())
    assert mask.sum() == d.mask[d.base.rows[k]].sum() and prot.shape == (20,)
    assert y.item() == pytest.approx(d.base.labels[k])
