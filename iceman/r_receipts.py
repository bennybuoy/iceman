"""Standalone Base R receipts. Only execute scripts from trusted sources."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


def _de_block(lib, call, args, raw):
    """Copy retained ion classes and just this block's covariance factors."""
    layout, y, _, alpha, _, var, keep, start, end, m, _, wd, w, tech, _, rho, rg = args[:17]
    g, n = args[-2:]
    data = np.zeros(5*g+m*(1+2*n))
    call(lib.ice_de_snapshot, layout, g, n, m, y, alpha, var, keep, start, end,
         w if tech else None, rho, rg, data)
    for i, (lo, hi) in enumerate(zip(start, end)):
        count, corr, off, width, block = data[5*i:5*i+5]
        offset = int(off)
        size = (int(width) or n)*n + int(block)*64*n
        packed = w.ravel()[offset:offset+size].copy() if tech else wd[i].copy()
        sl = slice(int(lo), int(hi))
        k = int(hi-lo)
        a = 5*g+int(lo)*(1+2*n)
        b = a+k
        c = b+k*n
        yield dict(Y_g=raw[sl].copy(), Y_normalised=y[sl].copy(), K=count,
                   alpha_ion=data[a:a+int(count)].copy(), rho_miss=corr,
                   pooled=data[b:b+int(count)*n].copy(), sig2_cell=data[c:c+int(count)*n].copy(),
                   tech_width=width if tech else -1, blocked=block, v_tech=packed,
                   offset_var=[] if args[30] is None else args[30][i].copy())


def _state(engine, ids, status, p, common, rows, extra=None):
    def freeze(d):
        return {name: np.array(x, dtype=float, copy=True) for name, x in d.items()}
    return dict(engine=engine, ids=list(map(str, ids)), status=np.array(status, copy=True),
                p_all=p.copy(), common=freeze(common), rows=freeze(rows), extra=extra)


def _template(name):
    root = Path(__file__).resolve().parent
    folder = root / "_replay"
    if not folder.is_dir():
        folder = root.parent / "r" / "inst" / "receipts"
    return (folder / (name+".R")).read_text(encoding="ascii")


def _line(key, x):
    values = np.asarray(x, float).ravel()
    if not len(values):
        return f"{key} <- numeric(0)\n"
    data = ["NA_real_" if np.isnan(a) else format(a, ".17g") for a in values]
    if np.isinf(values).any():
        raise ValueError(f"Infinite receipt input: {key}")
    chunks = [",".join(data[i:i+12]) for i in range(0, len(data), 12)]
    return key+" <- c("+",\n  ".join(chunks)+")\n"


_CORE_ENGINES = ("csva", "de", "survival", "fit_unified")
_COMPANION_ENGINES = ("lmm", "glmm", "glmm_precursor", "omnibus", "ptm", "tmt", "bridge_tmt")


def _export_core_r_receipt(engine, fit_or_state, feature_id, path=None):
    obj = fit_or_state[1] if isinstance(fit_or_state, tuple) else fit_or_state
    state = obj.get("receipt_state", obj) if isinstance(obj, dict) else getattr(obj, "receipt_state", {})
    if engine not in _CORE_ENGINES or state.get("engine") != engine:
        raise ValueError("Expected matching fit with return_receipt_state=True")
    name = str(feature_id)
    if state["ids"].count(name) != 1:
        raise ValueError("Expected a unique feature ID")
    i = state["ids"].index(name)
    if state["status"][i] not in ((0, 1) if engine == "fit_unified" else (0,)):
        raise ValueError("Feature was not tested successfully")
    fields = dict(state["common"], protein_idx=i+1, p_all=state["p_all"],
                  feature_utf8=list(name.encode()), exp_p=state["p_all"][i])
    fields.update({k: v[i] for k, v in state["rows"].items()})
    if engine == "de":
        if fields.pop("native_lrt") != fields["exp_lrt"]:
            raise ValueError("Post-fit adjusted DE likelihood is unsupported")
        fields.update(state["extra"][i])
    from . import __version__
    body = _template("sha256")+_template("start")+f'# ICEMAN {__version__} {engine}\n'
    body += "".join(_line(k, fields[k]) for k in sorted(fields))
    body += _template("table")+_template(engine)+_template("end")
    body = f"# Byte sum {sum(body.encode('ascii')):016d}\n"+body
    script = "# SHA256 "+hashlib.sha256(body.encode("ascii")).hexdigest()+"\n"+body
    if path is not None:
        Path(path).write_bytes(script.encode("ascii"))
    return script


def export_r_receipt(engine, *args, path=None, **kwargs):
    """Export a standalone vanilla Base R receipt for any of the 11 ICEMAN engines.

    For core engines ('de', 'csva', 'fit_unified', 'survival'), pass
    (fit_or_state, feature_id[, path]) from a fit run with return_receipt_state=True.
    For companion engines ('lmm', 'glmm', 'glmm_precursor', 'omnibus', 'ptm', 'tmt',
    'bridge_tmt'), pass the engine's inputs and optional idx=0.
    Receipts contain sensitive individual measurements and cohort p-values.
    """
    if engine in _CORE_ENGINES:
        if path is not None:
            kwargs["path"] = path
        return _export_core_r_receipt(engine, *args, **kwargs)
    if engine in _COMPANION_ENGINES:
        from ._r_receipts_companion import render_companion_r_receipt
        script = render_companion_r_receipt(engine, *args, **kwargs)
        if path is not None:
            Path(path).write_bytes((script + "\n").encode("utf-8"))
        return script
    raise ValueError("Expected matching fit with return_receipt_state=True or a valid companion engine")


_COMPANION_LIMITS = {
    "lmm": 1e-10,
    "glmm": 1e-9,
    "glmm_precursor": 1e-9,
    "omnibus": 1e-10,
    "ptm": 1e-10,
    "tmt": 1e-10,
    "bridge_tmt": 1e-10,
}


def verify_r_receipt(script_or_path, rscript_bin=None, timeout=60):
    """Run trusted R code in a fresh working directory. This is not a sandbox."""
    try:
        script = (script_or_path.encode() if isinstance(script_or_path, str)
                  and "\n" in script_or_path else Path(script_or_path).read_bytes())
        if script.startswith(b"# SHA256 "):
            if b"\n" not in script:
                return dict(passed=False, max_abs=None, checks=0, status=1, log="FAIL: malformed SHA256 header")
            hdr, body = script.split(b"\n", 1)
            expected_hdr = b"# SHA256 " + hashlib.sha256(body).hexdigest().encode("ascii")
            if hdr != expected_hdr:
                return dict(passed=False, max_abs=None, checks=0, status=1, log="FAIL: SHA256 mismatch before execution")
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/"receipt.R").write_bytes(script)
            env = dict(os.environ, R_LIBS_USER="", R_LIBS_SITE="", R_LIBS="",
                       R_DEFAULT_PACKAGES="stats", OMP_NUM_THREADS="2",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            proc = subprocess.run([rscript_bin or "Rscript", "--vanilla", "receipt.R"],
                                  env=env, cwd=folder, capture_output=True, text=True, timeout=timeout)
        log = proc.stdout+proc.stderr
        if "FAIL:" in log:
            return dict(passed=False, max_abs=None, checks=0, status=proc.returncode or 1, log=log)
        all_lines = [ln.strip() for ln in log.splitlines() if ln.strip()]
        fail_matches = [
            fm for ln in all_lines
            for fm in (re.fullmatch(r"ICEMAN_REPLAY status=FAIL max_abs=([0-9.e+\-]+|Inf) checks=(\d+)", ln),)
            if fm
        ]
        if fail_matches or "ICEMAN_REPLAY status=FAIL" in log:
            fm = fail_matches[-1] if fail_matches else None
            return dict(
                passed=False,
                max_abs=float(fm[1]) if fm else None,
                checks=int(fm[2]) if fm else 0,
                status=proc.returncode or 1,
                log=log,
            )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        last = lines[-1] if lines else ""
        m = re.fullmatch(r"ICEMAN_REPLAY status=(PASS|FAIL) max_abs=([0-9.e+\-]+|Inf) checks=(\d+)", last)
        if m:
            err = float(m[2])
            return dict(passed=bool(proc.returncode == 0 and m[1] == "PASS" and
                                    int(m[3]) > 0 and 0 <= err <= 1e-9),
                        max_abs=err, checks=int(m[3]), status=proc.returncode, log=log)
        mc = re.fullmatch(
            r"PASS (lmm|glmm|glmm_precursor|omnibus|ptm|tmt|bridge_tmt) max_abs_diff=([0-9.e+\-]+)",
            last,
        )
        if mc:
            err = float(mc[2])
            lim = _COMPANION_LIMITS[mc[1]]
            return dict(passed=bool(proc.returncode == 0 and 0 <= err <= lim),
                        max_abs=err, checks=1, status=proc.returncode, log=log)
        return dict(passed=False, max_abs=None, checks=0, status=proc.returncode, log=log)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(passed=False, max_abs=None, checks=0, status=-1, log=str(exc))
