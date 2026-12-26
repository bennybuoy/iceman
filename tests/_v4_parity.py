"""Use binary doubles throughout, including inputs, diagnostics and missing values."""
import os
import subprocess
import sys

import numpy as np


def paired_r(path, result, call, **arrays):
    code = ['library(iceman)', 'cat("native R package", find.package("iceman"), "\\n")']
    for key, a in arrays.items():
        a = np.asarray(a, dtype=float)
        a.tofile(path/key)
        expr = f'readBin("{key}", "double", {a.size})'
        if a.ndim == 2:
            expr = f'matrix({expr}, {len(a)}, byrow=TRUE)'
        code.append(f"{key} <- {expr}")
    code.extend([f"fit <- {call}", """
        for (nm in names(fit)) {
            v <- fit[[nm]]
            if (is.character(v)) writeLines(v, paste0(nm, ".out")) else {
                if (is.matrix(v)) v <- t(v)
                writeBin(as.double(v), paste0(nm, ".out"))
            }
        }
    """])
    subprocess.run([os.environ["ICEMAN_RSCRIPT"], "--vanilla", "-e", "\n".join(code)],
                   cwd=path, check=True)
    worst = flips = changes = 0
    for key, value in vars(result).items():
        file = path/f"{key}.out"
        if isinstance(value, str):
            assert value == file.read_text().strip()
            continue
        left = np.asarray(value, dtype=float).ravel()
        right = np.fromfile(file)
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-13, err_msg=key)
        if key == "status":
            changes = np.count_nonzero(left != right)
        if key == "q_bh":
            flips = np.count_nonzero((left <= .05) != (right <= .05))
        worst = max(worst, np.max(abs(left - right), initial=0, where=np.isfinite(left)))
    assert flips == changes == 0
    print(f"{type(result).__name__} G={len(result.p)} N={arrays['Y'].shape[1]} "
          f"calls={sum(result.q_bh <= .05)} max_abs={worst:.17g} call_flips={flips} status_changes={changes}")


def thread_check(path, fit_function):
    for threads in (1, 4):
        code = f"""
import sys
sys.modules['scipy'] = None
import numpy as np
from {fit_function.__module__} import {fit_function.__name__}
fit = {fit_function.__name__}()
np.savez(sys.argv[1], **vars(fit))
"""
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONPATH=os.pathsep.join(sys.path))
        subprocess.run([sys.executable, "-c", code, str(path/f"{threads}.npz")],
                       env=env, check=True)
    with np.load(path/"1.npz") as a, np.load(path/"4.npz") as b:
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    print(f"{fit_function.__name__} threads 1 vs 4 max_abs=0.0")
