"""Live, offline companion replays with SciPy blocked before importing ICEMAN."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


def cases():
    import numpy as np

    rng = np.random.default_rng(371)
    n = 24
    ids = np.repeat(np.arange(6), 4)
    x = np.c_[np.ones(n), np.tile([-.75, -.25, .25, .75], 6)]
    c = [0, 1]
    y = 1 + rng.normal(0, .55, (40, 6))[:, ids] + x[:, 1]*.4 + rng.normal(0, .45, (40, n))
    y[rng.random(y.shape) < .11] = np.nan
    y[y <= 0] = np.nan
    ions = np.repeat(y, 3, axis=0) + rng.normal(0, .23, (120, n)) + rng.normal(0, .3, (120, 1))
    ions[1, 1] = np.nan
    site = rng.normal(14, .5, (60, n))
    host = rng.normal(14, .6, (60, n))
    site += .4*host
    site[0, 2] = host[0, 4] = np.nan
    reporters = np.exp2(rng.normal(9, .1, (100, 6))
                        + rng.normal(0, .25, (100, 1))*[1, -1, 1, -1, 1, -1])
    reporters[0, 2] = np.nan
    bridge = rng.normal(10, .6, (30, n)) + rng.normal(size=(30, 4)).repeat(6, axis=1)
    bridge[0, :6] = bridge[0, 8] = np.nan
    return {
        "lmm": ([y[:5], np.c_[x[:, 0], ids % 2, x[:, 1]], ids], {}),
        "glmm": ([y, x, c, ids], dict(dpc=[-.2, 1, .94])),
        "glmm_precursor": ([ions, np.arange(120)//3, x, c, ids], {}),
        "omnibus": ([y, np.arange(n)], dict(spline_df=3, dpc=[-.2, 1, .04])),
        "ptm": ([site, np.arange(60), np.arange(n) % 2],
                dict(Y_global=host, global_protein_ids=np.arange(60), host_protein_ids=np.arange(60))),
        "tmt": ([reporters, np.arange(100)//5, np.arange(100)//2,
                 np.tile([.1, .25, .6, .99, .1], 20)], dict(kappa=.95)),
        "bridge_tmt": ([bridge, np.c_[np.ones(n), np.arange(n) % 2], c,
                        np.arange(n)//6, np.arange(n) % 6 == 5], {}),
    }


def live():
    sys.modules["scipy"] = None
    from iceman._r_receipts_companion import render_companion_r_receipt, verify_companion_r_receipt

    rs = os.environ.get("ICEMAN_RSCRIPT", "Rscript")
    jobs = cases()
    for name, (args, kw) in jobs.items():
        script = render_companion_r_receipt(name, *args, **kw)
        assert ".Call(" not in script and "library(" not in script
        if os.environ.get("ICEMAN_RECEIPT_DIR"):
            (Path(os.environ["ICEMAN_RECEIPT_DIR"])/f"python_{name}.R").write_text(script)
        output = verify_companion_r_receipt(script, rs)
        print(output.splitlines()[-1], flush=True)
        assert f"PASS {name} " in output
        raw = {"lmm": "y", "glmm": "y", "ptm": "S"}.get(name, "Y")
        edits = [f"{raw}[which(is.finite({raw}))[1]] <- 99", "claim[1] <- claim[1]+.25"]
        if name != "tmt":
            edits.append("p_all[length(p_all)] <- p_all[length(p_all)]/2+.123")
        for edit in edits:
            changed = script.replace("ledger <-", edit+"\nledger <-", 1)
            with pytest.raises(subprocess.CalledProcessError) as exc:
                verify_companion_r_receipt(changed, rs)
            assert exc.value.returncode != 0
            print(name, edit, "rejected", exc.value.returncode)
    y, x, c, ids = jobs["glmm"][0]
    for script in [
        render_companion_r_receipt("lmm", *jobs["lmm"][0], idx=3, contrast="time"),
        render_companion_r_receipt("glmm", y, x, c, ids, idx=1, limit=0),
        render_companion_r_receipt("omnibus", y, x, [c], idx=2),
    ]:
        print("Additional case", verify_companion_r_receipt(script, rs).splitlines()[-1])
    assert sys.modules["scipy"] is None


def test_companion_receipts():
    if not shutil.which(os.environ.get("ICEMAN_RSCRIPT", "Rscript")):
        pytest.skip("Rscript unavailable")
    subprocess.run([sys.executable, "-c",
                    "import runpy,sys; runpy.run_path(sys.argv[1])['live']()", __file__], check=True)


if __name__ == "__main__":
    live()
