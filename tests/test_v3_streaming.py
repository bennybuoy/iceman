"""Public API checks across the streaming thresholds."""
import numpy as np
import pytest

import iceman
from iceman._engine_v8 import pairwise_mode_sync_sym


@pytest.mark.parametrize("n", [200, 257])
def test_ragged_de_reordering(n):
    rng = np.random.default_rng(31415)
    counts = np.tile([1, 3, 4, 5], 20)
    counts[0] = 31
    ids = np.repeat(np.arange(len(counts)), counts)
    group = np.arange(n) % 2
    y = rng.normal(16, .4, (len(counts), n))[ids] + rng.normal(0, .2, (len(ids), n))
    y[rng.random(y.shape) < .01] = np.nan
    original = y.copy()
    a, diag = iceman.de(y, ids, group)
    np.testing.assert_array_equal(original, y)
    assert diag["covariance_factor_slots"] == 2 * len(counts) + 3 * len(ids)
    assert np.isfinite(a.p_bh).sum() >= 75
    perm = rng.permutation(n)
    b, _ = iceman.de(y[:, perm], ids, group[perm])
    columns = ["delta", "se", "lrt", "p_bh", "q_bh", "q_dcov"]
    np.testing.assert_allclose(a[columns], b[columns], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(a.q_dcov <= .05, b.q_dcov <= .05)


def test_consensus_uses_all_runs():
    rng = np.random.default_rng(1451)
    y = rng.normal(size=(1400, 79))
    y[::10, ::2] = np.nan
    y[:, 1] = y[:, 0]
    p = rng.permutation(y.shape[1])
    a = pairwise_mode_sync_sym(y, shorth_frac=.35)
    b = pairwise_mode_sync_sym(y[:, p], shorth_frac=.35)
    assert a[0] == a[1]
    np.testing.assert_array_equal(a[p].view('u8'), b.view('u8'))


def test_plex_factors_and_joint_diagonal():
    rng = np.random.default_rng(127)
    n, g = 144, 40
    grp = np.arange(n) % 2
    ids = np.repeat(np.arange(g), 3)
    y = rng.normal(14, .4, (len(ids), n))
    prepared = dict(iota=rng.uniform(.02, .4, y.shape), background=np.ones_like(y),
                    omega=np.diag(np.full(n, .02)), kappa=.6)
    a, d = iceman.de(y, ids, grp, isolation_interference=prepared,
                     plex_codes=np.arange(n) // 16)
    assert d["covariance_factor_slots"] == g * (66 + 3 * 3)
    assert np.isfinite(a.q_bh).all()
    b, d = iceman.ptm(y[::3], np.arange(g), grp, joint=True, Y_global=y,
                      global_protein_ids=ids, host_protein_ids=np.arange(g))
    assert d["joint"] and d["n_matched"] == g
    assert np.isfinite(b.q_bh).all()
