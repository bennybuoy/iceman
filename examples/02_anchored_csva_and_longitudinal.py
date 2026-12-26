"""Check factor alignment in an independent screen, then model repeat visits."""
import numpy as np
import pandas as pd
import iceman

rng = np.random.default_rng(1902)
group = np.arange(64) % 2
X = np.column_stack((np.ones(64), group))
# Preselect 80 null proteins. A technical factor partially tracks the group.
controls = np.arange(240) < 80
batch = rng.normal(size=64) + 1.3 * group
Y = rng.normal(size=(240, 1)) * batch + rng.normal(0, 0.35, (240, 64))
Y[80:105] += group
Y[rng.random(Y.shape) > 0.98 / (1 + np.exp(-2 - Y))] = np.nan
rows = []
for mode, options in [
    ("blind", {}),
    ("anchored", dict(control_mask=controls, anchor_factors=True)),
]:
    table, d = iceman.csva(Y, X, [0, 1], dpc=(2, 1, 0.98), k_max=2, **options)
    if mode == "anchored":
        assert table.p_bh[controls].eq(1).all() and d["k_hat"] > 0
    rows.append(dict(mode=mode, k=d["k_hat"], joint_r2=d["joint_r2"],
                     signal_attenuation_ratio=d["signal_attenuation_ratio"],
                     absorption_risk=d["absorption_risk"]))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("If alignment is high, compare with the unadjusted analysis.")

# Separate cohort. Patients switch plates across four visits. Each plate
# receives specimens from both arms. Test the entire arm by time interaction.
patient = np.repeat(np.arange(40), 4)
visit = np.tile(np.arange(4), 40)
arm = patient % 2
plate = (patient // 2 + 3 * visit) % 10
B = iceman.ns_basis(visit, knots=[1, 2])
X = np.column_stack((np.ones(160), arm, B, arm[:, None] * B))
Y = rng.normal(0, 0.5, (32, 160)) + rng.normal(0, 0.7, (32, 40))[:, patient]
Y += rng.normal(0, 0.4, (32, 10))[:, plate]
Y[:6] += 0.65 * arm * visit
Y[Y + rng.normal(0, 0.3, Y.shape) < -0.7] = np.nan
fit = iceman.fit_unified(Y, X, patient, plate, contrast=np.eye(8)[-3:],
                         limit=-0.7, noise=0.3, k_max=0)
assert (fit.status == 0).any()
print("Arm by visit | 40 patients | 160 samples | 10 plates")
print(pd.DataFrame(dict(protein=np.arange(32), F=fit.stat, q_bh=fit.q_bh,
                        status=fit.status)).nsmallest(4, "q_bh").to_string(index=False))
