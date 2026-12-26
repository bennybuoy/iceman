"""End-to-end conditional receipts. ICEMAN_RSCRIPT also enables native R export."""
import hashlib
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

import iceman


R = os.environ.get("ICEMAN_RSCRIPT") or shutil.which("Rscript")


def test_receipt_state_is_opt_in_and_frozen(tmp_path):
    x = np.column_stack((np.ones(24), np.arange(24) % 2))
    y = np.random.default_rng(170).normal(size=(8, 24))
    args = dict(design_matrix=x, contrast=[0, 1], sigma2=1, dpc=[30, 0, 1], k_max=0)
    default = iceman.csva(y, **args)
    with pytest.raises(ValueError, match="return_receipt_state"):
        iceman.export_r_receipt("csva", default, 0)
    fit = iceman.csva(y, **args, return_receipt_state=True)
    assert default[0].equals(fit[0])
    with pytest.raises(ValueError, match="unique"):
        iceman.export_r_receipt("csva", fit, "absent")
    state = fit[1]["receipt_state"]
    before = iceman.export_r_receipt("csva", state, 0)
    x.fill(7)
    y.fill(2)
    assert before == iceman.export_r_receipt("csva", fit, 0)
    if R:
        assert iceman.verify_r_receipt(before, R)["passed"]
        path = tmp_path / "exported hit.R"
        path.write_bytes(before.encode())
        subprocess.run([R, "--vanilla", str(path)], check=True,
                       env=dict(os.environ, R_LIBS_USER="", R_LIBS_SITE="", R_LIBS="",
                                R_DEFAULT_PACKAGES="stats"))


def paired(tmp, engine, fit, i, call, **inputs):
    path = tmp / "hit.R"
    script = iceman.export_r_receipt(engine, fit, i, path)
    assert script.encode() == path.read_bytes()
    header, body = path.read_bytes().split(b"\n", 1)
    assert header == b"# SHA256 " + hashlib.sha256(body).hexdigest().encode()
    if not R:
        pytest.skip("Rscript required for replay")
    check = iceman.verify_r_receipt(path, R)
    assert check["passed"] and check["max_abs"] <= 1e-9, check["log"]
    for key in ("Y_g", "p_all", "exp_p", "exp_q_bh"):
        changed, count = re.subn(r"(?m)^("+key+r" <- c\((?:NA_real_,\s*)*)[-.0-9e+]+",
                                 r"\g<1>0.7312345", script, count=1)
        assert count == 1
        check = iceman.verify_r_receipt(changed, R)
        assert not check["passed"] and check["status"] == 1
    if "ICEMAN_RSCRIPT" not in os.environ:
        return
    code = ["library(iceman)"]
    for name, data in inputs.items():
        a = np.asarray(data, dtype=float)
        a.tofile(tmp / name)
        value = f'readBin("{name}", "double", {a.size})'
        if a.ndim == 2:
            value = f"matrix({value}, {len(a)}, byrow=TRUE)"
        code.append(f"{name} <- {value}")
    code.append(f'''f <- iceman_{engine}({call},return_receipt_state=TRUE)
s <- iceman_export_r_receipt("{engine}", f, {i}, "r.R")
v <- iceman_verify_r_receipt("r.R")
if (!v$passed) stop(v$log)
stopifnot(!iceman_verify_r_receipt(sub("exp_p <- c(", "exp_p <- c(0,",s,fixed=TRUE))$passed)''')
    (tmp / "emit.R").write_text("\n".join(code))
    subprocess.run([R, "--vanilla", "emit.R"], cwd=tmp, check=True)
    assert (tmp / "r.R").read_bytes() == path.read_bytes()


@pytest.mark.parametrize("k,n", [(1, 20), (1, 300), (5, 40)])
def test_precursors(tmp_path, k, n):
    rng = np.random.default_rng(1234+n)
    g = 96
    group = np.arange(n) % 2
    mu = rng.normal(18, 1, (g, 1))+rng.normal(0, .55, (g, n))
    mu[:15] += group
    y = np.repeat(mu, k, axis=0)+rng.normal(0, .5, (g*k, 1))+rng.normal(0, .3, (g*k, n))
    y[rng.random(y.shape) < .03+.22/(1+np.exp(2*(y-17.5)))] = np.nan
    if k > 1:
        y[:k, 2] = np.nan
    ids = np.arange(g*k)//k
    fit = iceman.de(y, ids, group, return_receipt_state=True)
    paired(tmp_path, "de", fit, 0, "Y, ids, group=group", Y=y, ids=ids, group=group)


def factor_panel():
    rng = np.random.default_rng(42)
    g, n = 160, 72
    x = np.c_[np.ones(n), np.arange(n) % 2]
    y = rng.normal(0, .5, (g, n))+rng.normal(size=(g, 1))*(rng.normal(size=n)+x[:, 1]*.6)
    y[:12] += 1.2*x[:, 1]
    y[rng.random(y.shape) < .12] = np.nan
    return y, x, np.arange(g) > 45, rng.permutation(n) % 8


@pytest.mark.parametrize("mode", ["auto", "anchor_align", "anchor_factors", "ruv"])
def test_csva(tmp_path, mode):
    y, x, mask, _ = factor_panel()
    fit = iceman.csva(y, x, [0, 1], mode=mode, controls=None if mode == "auto" else mask,
                      dpc=[1, 1, .97], sigma2=.25, k_max=2, return_receipt_state=True)
    assert fit[1]["k_hat"] > 0
    controls = "NULL" if mode == "auto" else "mask"
    paired(tmp_path, "csva", fit, 0,
           f'Y,X,c(0,1),mode="{mode}",controls={controls},dpc=c(1,1,.97),sigma2=.25,k_max=2',
           Y=y, X=x, mask=mask)


@pytest.mark.parametrize("anchor", [False, True])
def test_unified(tmp_path, anchor):
    y, x, mask, plate = factor_panel()
    patient = np.arange(len(x))//3
    fit = iceman.fit_unified(y, x, patient, plate, contrast=np.eye(2), k_max=2,
                             control_mask=mask if anchor else None, anchor_factors=anchor,
                             limit=-1, noise=.3, return_receipt_state=True)
    assert fit.k_used > 0
    controls = ",control_mask=mask,anchor_factors=TRUE" if anchor else ""
    paired(tmp_path, "fit_unified", fit, 0,
           "Y,X,patient,plate,contrast=diag(2),limit=-1,noise=.3,k_max=2"+controls,
           Y=y, X=x, patient=patient, plate=plate, mask=mask)


@pytest.mark.parametrize("family", ["weibull", "lognormal"])
@pytest.mark.parametrize("i", [0, 1, 2])
def test_survival(tmp_path, family, i):
    rng = np.random.default_rng(321)
    x = np.c_[np.ones(100), rng.normal(size=100)]
    y = rng.normal(size=(6, 100))
    u = .55*y[0]+.2*x[:, 1]+rng.normal(size=100)*.6
    event = u < .6
    y[1] = ~event
    y[2] = y[0]
    y[2, rng.random(100) < .18] = np.nan
    y[-1] = np.nan
    time = np.exp(np.minimum(u, .6))
    fit = iceman.survival(y, time, event, x, beta0=1.2, beta1=1.1, ceiling=.98,
                          family=family, return_receipt_state=True)
    assert fit.status[-1] == 5
    with pytest.raises(ValueError, match="not tested"):
        iceman.export_r_receipt("survival", fit, 5)
    paired(tmp_path, "survival", fit, i, f'Y,time,event,X,1.2,1.1,.98,"{family}"',
           Y=y, X=x, time=time, event=event)


def test_csva_empty_nuisance_arm_receipt(tmp_path):
    """Saturated k=0 cSVA with an empty third arm and zero contrast weight replays cleanly."""
    x = np.zeros((9, 3), dtype=float)
    x[:3, 0] = 1.0
    x[3:6, 1] = 1.0
    x[6:, 2] = 1.0
    rng = np.random.default_rng(77)
    y = rng.normal(10.0, 0.25, size=(10, 9))
    y[0, :3] = [10.0, 10.2, 9.8]
    y[0, 3:6] = [13.0, 13.2, 12.8]
    y[0, 6:] = np.nan
    fit = iceman.csva(y, x, [-1.0, 1.0, 0.0], mode="auto", dpc=[30.0, 0.0, 1.0],
                      sigma2=0.25, k_max=0, return_receipt_state=True)
    assert np.isfinite(fit[0]["delta"].iloc[0])
    paired(tmp_path, "csva", fit, 0,
           'Y,X,c(-1,1,0),mode="auto",dpc=c(30,0,1),sigma2=.25,k_max=0',
           Y=y, X=x)


def test_verifier_rejects_forged_and_relabelled_receipts():
    """Verifiers reject unknown engines, excess error, FAIL+PASS logs, and relabelled seals."""
    if not R:
        pytest.skip("Rscript required")
    for forged in [
        'cat("PASS fake_engine max_abs_diff=0\\n")\n',
        'cat("PASS tmt max_abs_diff=1\\n")\n',
        'cat("ICEMAN_REPLAY status=FAIL max_abs=1 checks=1\\nICEMAN_REPLAY status=PASS max_abs=0 checks=1\\n")\n',
    ]:
        assert not iceman.verify_r_receipt(forged, R)["passed"]
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            iceman.verify_companion_r_receipt(forged, R)
    # Companion seal must bind engine and tolerance.
    rng = np.random.default_rng(11)
    y = rng.normal(10.0, 0.5, size=(6, 12))
    t = np.arange(12, dtype=float)
    script = iceman.export_r_receipt("omnibus", y, t, spline_df=3, dpc=[-0.2, 1.0, 0.04])
    assert iceman.verify_r_receipt(script, R)["passed"]
    relabelled = script.replace('engine <- "omnibus"', 'engine <- "tmt"', 1)
    assert not iceman.verify_r_receipt(relabelled, R)["passed"]
    relaxed = script.replace("tolerance <- 1e-10", "tolerance <- 1e-1", 1)
    assert not iceman.verify_r_receipt(relaxed, R)["passed"]


def test_ice_de_snapshot_rejects_invalid_bounds():
    """ice_de_snapshot must validate start/end bounds before subtracting (no INT_MIN overflow)."""
    import ctypes as ct
    from iceman._engine_v8 import LIB

    y = np.zeros(4, dtype=np.float64)
    a = np.zeros(1, dtype=np.float64)
    v = np.ones(4, dtype=np.float64)
    keep = np.ones(1, dtype=np.int32)
    start = np.array([-2147483648], dtype=np.int32)
    end = np.array([1], dtype=np.int32)
    out = np.zeros(32, dtype=np.float64)
    rc = LIB.ice_de_snapshot(
        ct.c_int(0), ct.c_int(1), ct.c_int(4), ct.c_int(1),
        y.ctypes.data_as(ct.POINTER(ct.c_double)),
        a.ctypes.data_as(ct.POINTER(ct.c_double)),
        v.ctypes.data_as(ct.POINTER(ct.c_double)),
        keep.ctypes.data_as(ct.POINTER(ct.c_int)),
        start.ctypes.data_as(ct.POINTER(ct.c_int)),
        end.ctypes.data_as(ct.POINTER(ct.c_int)),
        None, ct.c_double(0.0), None,
        out.ctypes.data_as(ct.POINTER(ct.c_double)),
    )
    assert rc == -1
