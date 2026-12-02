import numpy as np

from sensitivity import corrupt, shuffle_across, shuffle_within, truncate


def test_truncate_zeros_the_tail_only():
    a = np.arange(1, 11).reshape(2, 5)
    out = truncate(a, 3)
    assert (out[:, :3] == a[:, :3]).all() and (out[:, 3:] == 0).all() and (a != 0).all()


def test_shuffle_within_keeps_residues_and_padding():
    a = np.array([[1, 2, 3, 4, 0, 0], [5, 6, 7, 0, 0, 0]])
    out = shuffle_within(a, np.random.default_rng(0))
    for r_in, r_out in zip(a, out):
        assert sorted(r_in) == sorted(r_out) and (r_out[r_in == 0] == 0).all()


def test_corrupt_changes_exactly_m_real_positions():
    a = np.array([[3, 4, 5, 6, 7, 0, 0, 0]] * 20)
    out = corrupt(a, 2, vocab_size=10, rng=np.random.default_rng(0))
    assert ((out != a).sum(axis=1) == 2).all() and (out[:, 5:] == 0).all()


def test_shuffle_across_is_a_permutation():
    a = np.arange(50).reshape(50, 1)
    assert sorted(shuffle_across(a, np.random.default_rng(0)).ravel()) == list(range(50))
