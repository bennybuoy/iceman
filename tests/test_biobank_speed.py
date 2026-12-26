"""Large two-group path against the generic quadrature in the same library."""
import numpy as np
import pytest

import iceman
from iceman import _engine_v8 as engine


@pytest.mark.parametrize("n", [257, 513])
def test_finite_run_medians(n):
    rng = np.random.default_rng(n)
    y = rng.normal(size=(101, n))
    y[rng.random(y.shape) < .4] = np.nan
    y[:, 0] = np.nan
    y[:50, 1] = 1.
    expected = y.copy()
    for col in expected.T:
        finite = col[np.isfinite(col)]
        if finite.size:
            col -= np.median(finite)
    engine._v2_call(engine.LIB.ice_centre_runs, *y.shape, y)
    np.testing.assert_array_equal(y, expected)


@pytest.mark.parametrize("n,k", [(300, 1), (513, 5), (4103, 1)])
def test_packed_likelihood_against_log_space(n, k, monkeypatch):
    rng = np.random.default_rng(713 + n)
    ids = np.repeat(np.arange(80), k)
    x = np.arange(n) % 2
    y = rng.normal(17., 1., (80, 1)) + rng.normal(0., .4, (80, n))
    y += .2 * (np.arange(80)[:, None] % 5 == 0) * x
    y = y[ids] + rng.normal(0., .2, (ids.size, n))
    y[y + rng.logistic(0., .75, y.shape) < 16.7] = np.nan
    original = engine._v2_call
    checked = []

    def replay(fn, *args):
        if fn is engine.LIB.ice_ortho_lrt:
            # An extra node with an underflowing weight selects the
            # generic implementation and contributes exactly zero.
            assert args[35] == 16
            alternate = list(args)
            alternate[33] = np.append(args[33], 0.)
            alternate[34] = np.append(args[34], -10000.)
            alternate[35] = 17
            alternate[38:42] = [np.empty_like(v) for v in args[38:42]]
            original(fn, *alternate)
            original(fn, *args)
            np.testing.assert_array_equal(args[41], alternate[41])
            for got, ref in zip(args[38:41], alternate[38:41]):
                np.testing.assert_allclose(got, ref, rtol=0., atol=1e-10)
            checked.append(np.isfinite(args[40]).sum())
            return
        return original(fn, *args)

    monkeypatch.setattr(engine, "_v2_call", replay)
    iceman.de(y, ids, x)
    assert sum(checked) > 40


def test_steep_dpc_sample_order_invariance():
    """Large-N steep-slope single-precursor likelihood must be invariant to sample permutation."""
    rng = np.random.default_rng(18410)
    n = 5000
    g = 1
    vc = (np.arange(n) % 2).astype(np.float64)
    x0 = np.ones((n, 1), dtype=np.float64)
    y = rng.normal(0.0, 0.5, size=(g, n))
    y[0, vc == 1.0] += 0.05
    miss = rng.random(n) < 0.5
    y[0, miss] = np.nan
    eta = np.ascontiguousarray(y, dtype=np.float64)
    obs = np.ascontiguousarray(np.isfinite(eta).astype(np.int32))
    tau = np.array([0.25], dtype=np.float64)
    zeros = np.zeros((g, n), dtype=np.float64)
    keep = np.ones(g, dtype=np.int32)
    pstarts = np.array([0], dtype=np.int32)
    pends = np.array([1], dtype=np.int32)
    alpha_p = np.array([0.0], dtype=np.float64)
    dpc_a = np.linspace(-0.25, 0.25, n, dtype=np.float64)
    dpc_b = np.full(n, 3.0, dtype=np.float64)
    dpc_pi = np.full(n, 0.01, dtype=np.float64)
    df_rep = np.array([2498.0], dtype=np.float64)

    def run_order(perm, extra_node=False, layout=5):
        yp = np.ascontiguousarray(y[:, perm])
        ep = np.ascontiguousarray(eta[:, perm])
        op = np.ascontiguousarray(obs[:, perm])
        vcp = np.ascontiguousarray(vc[perm])
        ap = np.ascontiguousarray(dpc_a[perm])
        bp = np.ascontiguousarray(dpc_b[perm])
        pp = np.ascontiguousarray(dpc_pi[perm])
        z = np.append(engine._GH16_Z, 0.0) if extra_node else engine._GH16_Z
        lw = np.append(engine._GH16_LOG_W, -10000.0) if extra_node else engine._GH16_LOG_W
        od = np.empty(g, dtype=np.float64)
        ose = np.empty(g, dtype=np.float64)
        olrt = np.empty(g, dtype=np.float64)
        ost = np.empty(g, dtype=np.int32)
        engine._v2_call(
            engine.LIB.ice_ortho_lrt,
            layout, yp, None, alpha_p, None,
            zeros, keep, pstarts, pends, g,
            ep, zeros, None, 0, 1,
            0.0, None, op, tau, 1.0, ap, bp, pp,
            None, None, x0, 1, vcp, 6.0,
            None, None, 0.0, 0.0, z, lw, z.size, g, n,
            od, ose, olrt, ost, df_rep,
        )
        return float(od[0]), float(ose[0]), float(olrt[0]), int(ost[0])

    base_perm = np.arange(n)
    miss_idx = np.flatnonzero(miss)
    rot_perm = base_perm.copy()
    rot_perm[miss_idx[:7]] = np.roll(miss_idx[:7], 1)

    for layout in (0, 5):
        r_orig = run_order(base_perm, extra_node=False, layout=layout)
        r_rot = run_order(rot_perm, extra_node=False, layout=layout)
        r_gen = run_order(base_perm, extra_node=True, layout=layout)
        assert r_orig[3] == 0 and r_rot[3] == 0 and r_gen[3] == 0
        np.testing.assert_allclose(r_orig[:3], r_rot[:3], rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(r_orig[:3], r_gen[:3], rtol=0.0, atol=1e-10)

