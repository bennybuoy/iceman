"""TMT, matched sites, mixed models and five local text imports."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import iceman

rng = np.random.default_rng(1904)
# Three plexes, each with one pooled bridge and four samples per arm.
# One precursor per protein makes each rolled row a protein summary here.
plex = np.repeat(np.arange(3), 9)
bridge = np.tile(np.arange(9) == 0, 3)
arm = np.tile([0, 0, 1, 0, 1, 0, 1, 0, 1], 3)
X = np.column_stack((np.ones(27), arm))
target = rng.normal(15, 0.5, (60, 1)) + rng.normal(0, 0.22, (60, 27))
target[:8] += arm
target[:, bridge] = np.log2((2 ** target[:, ~bridge]).mean(axis=1, keepdims=True))
target += np.array([0, 0.4, -0.2])[plex]
# Mix linear reporters with background in each peptide-spectrum match (PSM).
pid = np.repeat(np.arange(60), 9)
acquired = np.tile(np.repeat(np.arange(3), 3), 60)
io = rng.uniform(0.05, 0.40, len(pid))
mix = 0.7 * io[:, None]
reporters = (1 - mix) * 2**target[pid] + mix * 2**rng.normal(15, 0.3, (len(pid), 27))
reporters[acquired[:, None] != plex] = np.nan
rolled, ids, profile = iceman.rollup_tmt_psms(
    reporters, pid, pid, io, plex_codes=plex, kappa=0.7)
result, diag = iceman.bridge_tmt(rolled, X, [0, 1], plex, bridge)
assert diag["n_clinical"] == 24 and (result.status == 0).any()
print(f"IsoPure | {len(pid)} PSMs | mean effective interference {profile['iota'].mean():.1%}")
print("Bridge TMT | 24 samples | 3 reference channels")
print(result.assign(protein=ids)[["protein", "n_active_plexes", "delta", "q_bh"]].head(3).to_string(index=False))

# Independent matched assays. Both hosts rise, only the second site gains
# an extra log2 unit. Keep the host mapping explicit.
group = np.repeat([0, 1], 12)
hosts = np.array([f"H{i:02d}" for i in range(60)])
H = rng.normal(18, 0.4, (60, 24))
H[:2] += group
S = H - 2 + rng.normal(0, 0.2, H.shape)
S[1] += group
sites, info = iceman.ptm(S, np.char.add(hosts, "_S10"), group, joint=True,
                          Y_global=H, global_protein_ids=hosts, host_protein_ids=hosts)
assert info["joint"] and np.isfinite(sites.delta.iloc[:2]).all()
print("Joint PTM | site change relative to host")
print(sites[["protein_id", "host_protein_id", "delta", "se", "q_bh"]].head(2).to_string(index=False))

# A third study has three visits per patient and a fixed detection limit.
patient = np.repeat(np.arange(24), 3)
visit = np.tile(np.arange(3), 24)
design = np.column_stack((np.ones(72), patient % 2, visit))
Y = rng.normal(1, 0.6, (30, 72)) + rng.normal(0, 0.5, (30, 24))[:, patient]
Y[:4] += design[:, 1] + 0.3 * visit
Y[Y <= 0] = np.nan
one = iceman.lmm(Y[0], design, patient, limit=0)
panel, _ = iceman.glmm(Y, design, [0, 1, 0], patient, limit=0)
# Test arm and age jointly using one baseline sample per patient.
baseline = np.column_stack((design[::3, 1], rng.normal(size=24)))
joint = iceman.omnibus(Y[:, ::3], baseline)
assert panel.status.iloc[0] == 0 and joint.valid[0]
print("First protein | LMM for repeated visits")
print(one["contrasts"].round(3))
print(f"GLMM arm delta {panel.delta.iloc[0]:.3f} | baseline omnibus F {joint.F_stat[0]:.3f}")

# Tiny text fixtures double as a loader reference. Replace path with a local export.
formats = [
    (iceman.load_diann, "Run\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity\tQ.Value\nA\tH01\tp\t128\t0.001"),
    (iceman.load_maxquant, "Proteins\tIntensity A\tIntensity B\nH01\t128\t256"),
    (iceman.load_fragpipe, "Protein\tA Intensity\tB Intensity\nH01\t128\t256"),
    (iceman.load_spectronaut, "R.FileName\tPG.ProteinGroups\tEG.PrecursorId\tEG.TotalQuantity\nA\tH01\tp\t128"),
    (iceman.load_proteome_discoverer, "Proteins\tAbundance 126\tAbundance 127\nH01\t128\t256"),
]
print("Loader                       First log2 intensity")
with TemporaryDirectory() as folder:
    for read, text in formats:
        path = Path(folder) / (read.__name__ + ".tsv")
        path.write_text(text + "\n", encoding="utf-8")
        values, proteins, samples, *_ = read(str(path))
        assert values[0, 0] == 7 and proteins[0] == "H01"
        print(f"{read.__name__:29s}{values[0, 0]:.1f}")
