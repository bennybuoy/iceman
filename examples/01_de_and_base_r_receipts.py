"""LFQ/DIA precursor intensities from 24 independent samples, 12 per arm."""
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import iceman

rng = np.random.default_rng(1901)
group = np.repeat([0, 1], 12)
ids = np.repeat([f"P{i:03d}" for i in range(120)], 3)
# Three ions share each protein's abundance and sample variation.
protein = rng.normal(20, 0.8, (120, 1)) + rng.normal(0, 0.3, (120, 24))
protein[:15] += 1.1 * group
Y = np.repeat(protein, 3, axis=0) + rng.normal(0, 0.4, (360, 1))
Y += rng.normal(0, 0.2, Y.shape)
# Weak precursors drop out more often. Keep missing values on the log2 scale.
Y[Y + rng.logistic(0, 0.45, Y.shape) < 19] = np.nan

fit = iceman.de(Y, ids, grp=group, csva="off", return_receipt_state=True)
table, diag = fit
assert diag["r_aux"] == 0 and table.obs_estimable.any()
print(f"Missing cells {np.isnan(Y).mean():.1%} | estimable {table.obs_estimable.sum()}"
      f"/{len(table)} | load warning {diag['load_shock_warning']}")
# q_dcov is the weighted output column (directional NP-lfdr in the v2 core).
rows = []
for method, q in [("BH", table.q_bh), ("dCov", table.q_dcov)]:
    calls = q <= 0.05
    rows.append([method, q.count(), calls.sum(), (calls & (table.protein_id < "P015")).sum()])
print(pd.DataFrame(rows, columns=["method", "finite q", "q <= 0.05", "of 15 planted"]).to_string(index=False))
print(table.nsmallest(3, "q_bh")[["protein_id", "delta", "se", "q_bh", "q_dcov"]].to_string(index=False))

# Export and verify a standalone zero-package vanilla Base-R receipt for P000.
with tempfile.TemporaryDirectory() as tmpdir:
    receipt_path = Path(tmpdir) / "receipt_P000.R"
    iceman.export_r_receipt("de", fit, "P000", path=receipt_path)
    rscript = os.environ.get("ICEMAN_RSCRIPT") or shutil.which("Rscript")
    if rscript:
        check = iceman.verify_r_receipt(receipt_path, rscript_bin=rscript)
        assert check["passed"], check["log"]
        print(f"Base-R receipt P000 verified: checks={check['checks']} max_abs={check['max_abs']:.2e}")
    else:
        print(f"Base-R receipt P000 exported ({receipt_path.stat().st_size} bytes; install Rscript to replay)")
