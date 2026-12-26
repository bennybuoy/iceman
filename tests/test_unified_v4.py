"""The C1-v2 longitudinal null simulations, including their original seeds."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

import iceman
from _v4_parity import paired_r, thread_check


def cohort(seed):
    rng = np.random.default_rng(seed)
    g, j, b = 128, 120, 20
    n = 4*j
    plate = rng.permutation(np.arange(n, dtype=np.int32) % b)
    group = np.repeat(rng.permutation(np.arange(j) % 2), 4).astype(float)
    t = np.tile(np.arange(4, dtype=float), j)
    z = np.column_stack((np.ones(n), (t-1.5)/1.5))
    basis = np.column_stack((np.ones(n), iceman.ns_basis(t, knots=[1, 2])))
    x = np.column_stack((basis, group[:, None]*basis))
    u = rng.standard_normal((g, j, 2)) @ np.linalg.cholesky([[.7, .22], [.22, .4]]).T
    y = rng.standard_normal((g, n)) + np.sqrt(.35)*rng.standard_normal((g, b))[:, plate]
    y += np.einsum("gja,ta->gjt", u, z[:4]).reshape(g, n)
    if seed >= 170150:
        hidden = rng.standard_normal((n, 2))
        Q = np.linalg.qr(x)[0]
        hidden -= Q @ (Q.T @ hidden)
        hidden = np.linalg.qr(hidden)[0]*np.sqrt(n*(1-.45**2)) + .45*(2*group[:, None]-1)
        y += .65*rng.standard_normal((g, 2)) @ hidden.T
    if seed >= 170200:
        signal = np.zeros(g, bool)
        signal[rng.choice(g, g//5, replace=False)] = True
        effect = x[:, 4:] @ np.array([1.4, 1.3, -1., .6])
        y[signal] += rng.choice([-1., 1.], (signal.sum(), 1))*effect
    detect = y + .45*rng.standard_normal(y.shape)
    limit = np.quantile(detect, .45)
    y[detect < limit] = np.nan
    return dict(Y=y, X=x, patient=np.repeat(np.arange(j), 4), plate=plate,
                Z=z, contrast=np.eye(8)[4:], limit=limit, noise=.45)


@pytest.mark.parametrize("seed,k,min_p", [(170100, 0, .03711469726459639),
                                         (170150, 3, .0034908929062125683)])
def test_reference_null(seed, k, min_p):
    args = cohort(seed)
    a = iceman.fit_unified(**args)
    assert a.k_used == k and a.df == 19
    assert a.alpha_c.shape == (4, k) and a.sigma2_re.shape == (128, 5)
    assert a.beta.shape == a.se.shape == (128, 4)
    assert np.all(a.status == 0) and (a.se > 0).all()
    assert np.sum(a.q_bh <= .05) == 0
    # Frozen C1-v2 joint.cap, built with -march=native.
    assert a.p.min() == pytest.approx(min_p, abs=1e-13, rel=0)
    if k:
        assert a.omega[0] == 1
    print(f"C1-v2 seed={seed} k={k} min_p={a.p.min():.17g} BH=0")


def test_signed_contrast_and_interleaved_visits():
    args = cohort(170100)
    args.update(contrast=args["contrast"][0], k_max=0, Z=None)
    a = iceman.fit_unified(**args)
    np.testing.assert_array_equal(a.stat, a.beta/a.se)
    order = np.argsort(np.arange(480) % 4, kind="stable")
    for key in ("X", "patient", "plate"):
        args[key] = args[key][order]
    args["Y"] = args["Y"][:, order]
    b = iceman.fit_unified(**args)
    np.testing.assert_array_equal(a.p, b.p)
    for changes in (dict(k_max=13), dict(contrast=np.ones((2, 8))),
                    dict(limit=None), dict(Z=np.ones((480, 4))), dict(plate=np.ones(480))):
        with pytest.raises(ValueError):
            iceman.fit_unified(**{**args, **changes})


def test_all_shared_c99_sha256():
    root = Path(__file__).resolve().parents[1]
    def hashes(directory, exclude):
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in directory.iterdir() if f.suffix in {".c", ".h"} and f.name != exclude}
    native = hashes(root/"native", "iceman_xic.c")
    assert {"iceman_unified_v4.h", "iceman_aft_v4.h", "iceman_v4.c", "iceman_v4.h"} <= native.keys()
    assert native == hashes(root/"r/src", "iceman_r_bridge.c")
    print(f"SHA-256 identical for {len(native)} shared C99 files")


def test_unified_threads(tmp_path):
    thread_check(tmp_path, unified_thread_fit)


def unified_thread_fit():
    return iceman.fit_unified(**cohort(170150))


@pytest.mark.skipif("ICEMAN_RSCRIPT" not in os.environ, reason="requires installed R package")
@pytest.mark.parametrize("seed", [170100, 170150, 170200])
def test_unified_r(tmp_path, seed):
    args = cohort(seed)
    fit = iceman.fit_unified(**args)
    if seed == 170200:
        np.testing.assert_array_equal(np.flatnonzero(fit.status < 0), [77])
        assert np.isnan(fit.beta[77]).all() and fit.p[77] == fit.q_bh[77] == 1
        assert np.sum(fit.q_bh <= .05) == 24
    paired_r(tmp_path, fit,
             "iceman_fit_unified(Y, X, patient, plate, contrast, Z, limit=limit, noise=noise)",
             **args)
