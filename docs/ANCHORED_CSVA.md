# Control-anchored censored surrogate variable analysis

Use a calibration panel selected independently of the tested labels. Every
calibration protein must have zero direct contrast and together they must span
the technical factors. Proteins stable in another tissue can violate this
assumption.

```python
fit, diag = iceman.csva(y, X, contrast, control_mask=mask,
                        anchor_factors=True, dpc=curves, sigma2=variance,
                        premoderated=True, k_max=8)
```

## User-facing interface and modes

The control mask has one binary (`0`/`1` or boolean) entry per protein. For
`iceman.csva` and `iceman.fit_unified` (`iceman_csva` and `iceman_fit_unified`
in R), the mask follows the row order of `Y`. For differential abundance
(`iceman.de` / `iceman_de`), pass the mask in sorted unique retained protein-ID
order (matching the `protein_id` column returned by a prior zero-factor fit, or
`sorted(unique(protein_ids))` after dropping all-missing proteins). Anchored
modes use the profile test even at zero factors. Calibration rows and untestable
rows receive `p = 1` and stay in the multiple testing family.

In Python use `csva`, `de` or `fit_unified`. In R use `iceman_csva`,
`iceman_de` or `iceman_fit_unified` with the same `control_mask` and
`anchor_factors` arguments. Supplying `control_mask` defaults to alignment-only
anchoring (`anchor_align`); set `anchor_factors=True` (`TRUE` in R) to learn
the latent factors from the control panel as well (`anchor_factors`). Control
rows stay masked even at `k_max=0`. The standalone profile and differential
abundance interfaces also accept `controls` together with an explicit mode
string (`"auto"`, `"strict_orthogonal"`, `"ruv"`, `"anchor_align"`,
`"anchor_factors"` or `"pa_eb"`).

* `anchor_factors` uses only control proteins for the score spectrum, iterative
  factor updates and alignment. At least 50 screened controls are required. The
  screen requires at least two peptides (standalone default 2), at least 35%
  detection and at least `P + 4` observations (where `P` is the column rank of
  the design matrix `X`). Inspect `k_hat`, since a screen with no roots above
  the threshold performs no adjustment.
* `anchor_align` estimates the `k` latent factors from all screened profiles and
  estimates the alignment vector from controls alone. For either anchored mode
  with `k > 0`, require at least `k + 2` usable controls and a positive,
  full-rank corrected loading Gram matrix. An unsupported fit raises an error.
  Both modes condition on upstream normalisation, detection fits and moderation.
  Supply fixed external detection curves and premoderated variances for exact
  isolation at the profile stage.
* `pa_eb` chooses factor count by parallel analysis against 19 Gaussian null
  matrices with normalised rows and multiplies the blind modal gate by
  `max(0, 1 - k / T^2)` for positive Wald statistic `T^2`. Because it has no
  external controls, it cannot separate technical confounding from a broad
  biological module.

## Diagnostics and overlap warnings

Read the second return value of Python `csva` or the R `diag` list. Differential
abundance prefixes the diagnostic names with `csva_`. Unified fits return values
by contrast and include `irls_fallback`.

* `r2_x` measures per-factor partial overlap with the target contrast after
  alignment; `max_r2_x` is its largest entry.
* `joint_r2` (aliased as `joint_r2_x` in the profile interface) measures the
  joint multiple `R^2` between the target contrast and the full aligned latent
  span.
* `absorption_risk` flags `joint_r2 >= 0.10` as a descriptive warning. A true
  technical confounder can trigger it, and a small value does not rule out
  attenuation of an individual protein. Compare the zero-factor and
  `strict_orthogonal` profile tests before interpreting lost calls.
* `signal_attenuation_ratio` estimates the fractional reduction in
  root-mean-square contrast across testable targets with equal weights. It is
  zero when no factors are retained and `NaN` when baseline signal is too small
  to estimate a ratio.
* `warning` is an empty string when clear, or a comma-separated combination of
  `absorption_risk` and `insufficient_signal`.

## Estimator equations and C99 entry points

In anchored modes the alignment vector `alpha` is unshrunk and the modal gate
`omega_alpha` equals `1`. For protein `g` with raw contrast estimate `delta_g`,
factor loadings `gamma_g`, and joint covariance blocks `(C_gd, C_gg)`, the
adjusted contrast is `delta_g - omega_alpha * (gamma_g . alpha)`. With fixed
Fisher blocks and weights `w_g = 1 / Var(delta_g)`, ICEMAN solves `A alpha = b`
across usable controls, where `A = sum w_g (gamma_g gamma_g' - C_gg)` and
`b = sum w_g (gamma_g delta_g - C_gd)`. For residual
`u_g = delta_g - gamma_g' alpha`, the block Jacobian is
`J_g = w_g A^-1 [gamma_g, u_g I - gamma_g alpha']`, and the returned covariance
`V_alpha = sum J_g C_g J_g'` assumes independent control rows. This first-order
calculation conditions on the estimated factors; dependence between controls,
rank selection and uncertainty in upstream fits lie outside its scope.

The `v0.1.0` C bindings (introduced in Dev Wave 7) expose `ice_csva_v41_c` and `ice_unified_v41_c` for the
added diagnostics. For legacy callers, `ice_csva_ex_c` accepts the extended mode
enum and an additional 260-double diagnostic buffer while `ice_csva_c` retains
the original three modes. The unified header provides `c1_unified_masked` for
factor learning, `c1_debias_masked` for joint contrast inference and
`c1_absorption` for each contrast (pass the same byte mask to both masked
functions for control-only extraction, or `NULL` to the first for pooled
extraction).
