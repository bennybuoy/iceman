"""Working expected-Fisher Firth AFT screen. Synthetic research example."""
import numpy as np
import pandas as pd
import iceman

rng = np.random.default_rng(1903)
n = 160
age_z = rng.normal(size=n)
X = np.column_stack((np.ones(n), age_z))
Y = rng.normal(size=(12, n))  # centred log2 abundance
log_time = 0.75 * Y[0] - 0.25 * age_z + rng.normal(0, 0.7, n)
follow_up = rng.normal(0.4, 0.5, n)
event = log_time <= follow_up
time = np.exp(np.minimum(log_time, follow_up))
# Use the same detection curve for simulation and fitting.
Y[rng.random(Y.shape) > 0.98 / (1 + np.exp(-1 - 1.2 * Y))] = np.nan
curve = dict(beta0=1, beta1=1.2, ceiling=0.98)
fit = iceman.survival(Y, time, event, X, **curve)
assert fit.status[0] == 0 and fit.beta[0] > 0
print(f"{n} patients | {event.sum()} events | {(~event).sum()} censored | "
      f"{np.isnan(Y).mean():.1%} missing | {fit.family}")
print("Positive beta means longer log time per unit of abundance.")
print(pd.DataFrame({k: getattr(fit, k)[:3] for k in
                    ("beta", "se", "d_obs", "d_eff", "q_bh", "status")}).rename_axis("protein"))

# Earlier administrative cut-off leaves only 30 events. Reject the cohort.
cut = np.sort(time[event])[29]
try:
    iceman.survival(Y, np.minimum(time, cut), event & (time <= cut), X, **curve)
except ValueError as exc:
    if "AF_EVENTS" not in str(exc):
        raise
    print("AF_EVENTS | 30 events below max(40, 8 x design columns)")
else:
    raise AssertionError("Expected the cohort event guard")

# Separate stress test. All high-marker patients reach the study end.
high = np.arange(n) % 2
latent = np.exp(-1 + 3 * high + rng.uniform(-0.6, 0.6, n))
seen = latent <= 1
sep = iceman.survival(high[None, :], np.minimum(latent, 1), seen, family="lognormal")
assert sep.status[0] == 0 and np.isfinite(sep.beta[0])
print(f"Separated marker | low events {seen[high == 0].sum()}/80 | "
      f"high events {seen[high == 1].sum()}/80 | finite beta {sep.beta[0]:.3f}")
