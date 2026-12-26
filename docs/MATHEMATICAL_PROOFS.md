# Mathematical proofs for ICEMAN v0.1.0

## What is identified, what is approximated and what can fail

A run correction can remove a shared technical shift exactly and still remove a real biological shift. A variance floor can enlarge an interval around the wrong target. The results below distinguish algebraic guarantees from the assumptions needed to interpret an estimate.

| Result | Guarantee | Main restriction |
|---|---|---|
| 1. Orthogonal-ICE | Translation invariance and bounds on mode error | Fixed mask, equivariant pooling and a balanced null core |
| 2. Dispersion | One-step reduction of selection bias in population variance | Within-arm homogeneous probit selection |
| 3. Crossed random effects | Whitening and a checked alignment residual | Identifiable dyads and informative null loadings |
| 4. Standard errors | A lower bound from measured cells and a run-score correction | Estimable cells and a separate score condition |
| 5. Accelerated failure time | Positive working information and decay in both slope tails | Active rank, scale anchor and continuous integration |
| 6. Reporter interference | Conditional covariance of unknown background | Independent species on the linear scale |
| 7. Large cohorts | Exact centred sums and geometric interpolation error | Repeated design rows and smooth missing terms |
| 8. Biological signal | An identification obstruction, control recovery and diagnostics | Informative independent controls with a suitable factor basis |
| 9. Kinase contrasts | A sharp ceiling on sparse host responses | Equal leverage and fixed baseline |

**Scope and provenance.** Source links refer to the ICEMAN v0.1.0 implementation (consolidated from Dev Wave 7–9). The [verification script](verify_proofs.py) compiles the local C sources. Historical comparisons use the prior Dev Wave 6 baseline and archived experimental outputs. The proofs cover the stated assumptions. Finite checks illustrate identities, stopping rules and counterexamples.

**Changes in this version.** The [moment calculation](../native/iceman_moments_v41.h), [profiled Huber solver](../native/iceman_profile_v41.h), [working survival information](../native/iceman_aft_v4.h), [alignment guard](../native/iceman_unified_v4.h) and [cSVA controls and floor](../native/iceman_csva_v3.h) run together. The raw reporter and kinase studies describe separate research prototypes.

**Conventions.** CE labels a counterexample. We use cSVA for censored surrogate variable analysis and AFT for an accelerated failure time model. A score is the gradient of a log likelihood, and observed information is its negative Hessian. A measured row has an observed abundance. Missing not at random (MNAR) means that observation may depend on the latent abundance. We condition on fixed design and specified upstream quantities unless explicitly integrating over them. Exact statements use real arithmetic. A passing counterexample in the [certificate runner](verify_proofs.py) output means that the claimed failure was reproduced.

## Theorem 1. Orthogonal-ICE v4 normalisation

On the centred branch below, adding an arbitrary run loading leaves the fitted contrasts invariant. On a balanced modal core the error of a design coordinate in arm units is $O_p((mN)^{-1/2})$ under the local score and iteration conditions in part (c). At fixed bandwidth, a displaced population root adds a separate bias.

Write $G$ for the number of proteins, $N=n_0+n_1$ for independent runs, $x_i$ for the arm indicator, and $K_g$ for the number of retained precursors for protein $g$. A fixed detection mask means that the same entries remain observed. Let $\phi,\Phi,\bar\Phi$ denote the standard normal density, distribution and survival functions.

### (a) Why an arm shift matters

Let $Y_{gi}=a_g+\tau_i+x_i\delta_g+E_{gi}$ on the analysis scale. Suppose a run-wise normaliser subtracts $\tau_i+S_i$, with $b_N=E(S_i\mid x_i=1)-E(S_i\mid x_i=0)\to b$. Assume the errors have zero arm means, both arm proportions have positive limits, and the difference of the two sample means of $E_{gi}-S_i$ differs from its expectation by $O_p(N^{-1/2})$. For example, independent runs with uniformly bounded second moments suffice. The normaliser may use protein $g$ itself. Suppose $\sqrt N\,\widehat{\rm SE}_g\to_p s_g\in(0,\infty)$.

Then the signed statistic $t_g=\widehat\delta_g/\widehat{\rm SE}_g$ satisfies
$$
 \widehat\delta_g=\delta_g-b_N+O_p(N^{-1/2}),\qquad
 {t_g\over\sqrt N}\ \longrightarrow_p\ {\delta_g-b\over s_g}.
$$
If $t_g/\sqrt N$ is uniformly integrable, under the null $E t_g=-b\sqrt N/s_g+o(\sqrt N)$. The sign matters.

**Proof.** Subtract the normaliser and take the difference of the two arm averages. The intercept cancels, the shift enters with a minus sign, and the assumed stochastic remainder gives the first equality. Divide by $\sqrt N\,\widehat{\rm SE}_g$ and apply continuity at $s_g>0$. Uniform integrability permits passage to the mean by truncating at a fixed level and then sending that level to infinity. A non-zero limiting drift is essential. This result concerns a studentised contrast. It requires a separate equivalence argument before applying it to a signed likelihood root. For example, with known unit residual variance and balanced arms, the standard error is $2/\sqrt N$. A bias of order $N^{-1/2}$ then gives only bounded drift. $\square$

For a fixed family with null fraction $1-\pi_1$, $b\ne0$ and every alternative $\delta_g\ne b$, all two-sided reference $p$-values tend to zero provided their tails vanish at diverging statistics. The probability that their maximum exceeds any fixed positive level tends to zero by the union bound. Benjamini-Hochberg (BH) at a fixed positive level then rejects all, so the false discovery proportion $\mathrm{FDP}=V/\max(R,1)$ tends in probability to $1-\pi_1$. Here $V$ counts false calls and $R$ counts all calls. For growing families the same conclusion follows if the fraction above half the BH level is $o_p(1)$, since the remaining fraction exceeds one half with probability tending to one and qualifies at its own BH rank. If essentially all nulls and a negligible fraction of alternatives are called, the limit is one. For instance a normaliser tracking just the common alternative shift leaves only nulls with non-zero population residuals. To conclude FDP one in that example requires a test that asymptotically excludes zero residuals, such as a diverging critical value $o(\sqrt N)$ with tight zero-residual statistics. A fixed level alone does not guarantee it.

#### Four population location functionals

After removal of baseline abundances and loadings, take the run distribution in controls to be $N(0,\sigma^2)$ and in cases to be $(1-p)N(0,\sigma^2)+pN(\mu,\sigma^2)$ with $p=\pi_1\in(0,1/2)$ and $\mu=\mu_1\ne0$. This is a model for the values presented to the normaliser. The single-interval shorth here differs from the recursive pilot and from the full synchronisation procedure in the binding. To use its population shift as $b$, assume the arm-specific empirical normalisers converge in mean to their population values as the reference panel grows, or use population normalisation. Increasing $N$ alone does not remove finite-panel error.

For the mean, median, fixed-scale Huber location and midpoint of the shortest interval of fixed probability $0<\xi<1$ (shorth), the shift has the sign of $\mu$. For the shorth assume $|\mu|/\sigma<2$. For fixed $p$ each has
$$
 b=p\mu+O(\mu^3/\sigma^2)\quad\text{as}\quad |\mu|/\sigma\to0.
$$
In particular $|b|=\Theta(p|\mu|)$ locally. On compact ranges bounded away from $p=0$ and the shorth separation boundary, continuity extends comparability to bounded separations. This is not a uniform linear response at large separation.

**Proof.** Standardise to $\sigma=1$ and reflect to $\mu>0$. The mean shifts by exactly $p\mu$. The mixture distribution at zero is below $1/2$ and at $\mu$ above $1/2$. Its density is positive. The Huber equation is $E\psi_c(Y-a)=0$, $\psi_c(t)=\max(-c,\min(t,c))$, $c>0$. It is positive at zero, negative at $\mu$ and has derivative $-\Pr(|Y-a|<c)<0$. Both roots are strictly interior.

For the equal-variance Gaussian unimodality criterion, set $f=(1-p)\phi+p\phi(\cdot-\mu)$ and $q(x)=p\phi(x-\mu)/f(x)$. Direct differentiation gives
$$
 (\log f)'=-x+\mu q,\quad q'=\mu q(1-q),\quad
 (\log f)''=-1+\mu^2q(1-q)\le -1+\mu^2/4<0.
$$
For each half-width $d>0$ the mass derivative in its centre $a$ is $f(a+d)-f(a-d)$. The log ratio of the two endpoint densities is strictly decreasing in $a$, positive at zero and negative at $\mu$, by symmetry and strict radial decrease of each component about its own centre. Thus the unique maximising centre lies strictly between them. The maximum mass is continuous and strictly increasing from zero to one with $d$ (enlarge the previous maximiser). This gives the unique shortest interval. Unimodality alone would not determine the direction of its displacement.

To obtain the expansion, differentiate the defining equations at $\mu=0$. In any translated expectation the derivative in the component shift is $-p$ times the derivative in the location argument at coincidence. The scalar location derivatives above are non-zero. For the interval equations $f(a+d)-f(a-d)=0$ and $\int_{a-d}^{a+d} f=\xi$, the Jacobian in $(a,d)$ at coincidence is diagonal with entries $-2d\phi(d),2\phi(d)$. Hence the location derivative is $p$ and the interval width derivative is zero. The equations are smooth by Gaussian integration and reflection makes location odd in $\mu$. Taylor expansion and rescaling prove the assertion. $\square$

**Corollary for the interval mean.** The mean inside that shortest interval has the same sign and local expansion. For a single component centred at $u$, its mean conditional on $[a-d,a+d]$ lies between $u$ and $a$. To see this, reflect about $a$. If $u<a$, the density at $a-t$ exceeds that at $a+t$ for $0<t\le d$, so the conditional mean is below $a$. It exceeds $u$ because the integral of $(x-u)\phi(x-u)$ over the interval equals $\phi(a-d-u)-\phi(a+d-u)>0$. Reflection proves the other ordering. The mixture conditional mean is a convex combination of these two truncated means and so lies in $(0,\mu)$. At coincidence the density and interval endpoints move to first order exactly as a translation by $p\mu$, since the width derivative vanishes. Changing variables by that translation in the conditional mean therefore gives derivative $p$. Oddness and smoothness give the same cubic remainder.

`iceman/_engine_v8.py` [L541–593](../iceman/_engine_v8.py#L541-L593) and [L2660–2665](../iceman/_engine_v8.py#L2660-L2665), `native/iceman_ice.c` [L7309–7336](../native/iceman_ice.c#L7309-L7336), [L7422–7479](../native/iceman_ice.c#L7422-L7479) and [L12843–12860](../native/iceman_ice.c#L12843-L12860). At $N>128$ the initial synchroniser uses observed profile medians as references, tries the higher-count subset when sufficiently populated, then allows all profiles if needed. For at least five available differences, its default 35% shorth uses a mean over the shortest window with at least three entries. It averages the reflected tie choices and subtracts the across-run mean. The preceding population calculation describes the interval functional under its Gaussian input assumption. The residuals entering this synchroniser need not have that law. At $p=0.2$, $\mu=\sigma=1$ the shortest 35% interval has midpoint 0.153787 and conditional mean 0.153677.

**Failure cases.** Known invariant reference proteins give an unbiased run mean on that subset. Even using all proteins, a mean corrected by the known offset $x_i p\mu$ is unbiased. With eight zeros and two ones the median stays zero. For a Gaussian mixture as $\mu\to\infty$ the median tends to $\Phi^{-1}(1/[2(1-p)])$ by taking the limit of its distribution equation. The universal statement about *any* estimator and the unrestricted order claim both fail. The certificates use $p=0.2,\mu=\sigma=1$ and a half-mass interval. The four shifts are approximately $0.2000,0.1844,0.1915,0.1586$.

### (b) Exact invariance on the centred branch

`iceman/_engine_v8.py` [L2031–2057](../iceman/_engine_v8.py#L2031-L2057), [L2060–2074](../iceman/_engine_v8.py#L2060-L2074), [L2260–2280](../iceman/_engine_v8.py#L2260-L2280), [L2562–2618](../iceman/_engine_v8.py#L2562-L2618) and [L2648–2669](../iceman/_engine_v8.py#L2648-L2669). The relative branch requires the v2 core, a two-dimensional matrix, $N>128$, automatic or out-of-fold shorth normalisation, the loading guard off, and absent protein offsets, subthreshold matrix and isolation interference. Assume fixed design and ancillary data, fixed mask, and preprocessing that retains the same groups and commutes with column shifts up to a common row permutation within groups. Resolve row ties consistently. Assume subsequent fits are deterministic functions of the same centred inputs, with identical handling of any empty runs. Under these conditions, for any finite $\tau\in\mathbb R^N$ in real arithmetic,
$$
 \widehat\beta(Y+\mathbf1\tau^\top)=\widehat\beta(Y).
$$

**Proof.** The relative run ordering subtracts each column's first finite origin in unresolved comparisons. Both values increase by $\tau_i$, so comparisons and masks agree. For every nonempty column of the pooled table let $m_i$ be its observed median. Order statistics commute with a common translation, so the centred matrix satisfies
$$
 C(Y+\mathbf1\tau^\top)_{gi}=Y_{gi}+\tau_i-(m_i+\tau_i)=C(Y)_{gi}.
$$
Missing entries stay missing. This identity already removes both loading subspaces.

`native/iceman_ortho_norm_v4.h` [L17–30](../native/iceman_ortho_norm_v4.h#L17-L30), [L70–127](../native/iceman_ortho_norm_v4.h#L70-L127) and [L128–227](../native/iceman_ortho_norm_v4.h#L128-L227). Let $Q=[\mathbf1/\sqrt N,Q_c]$ be the canonical orthonormal basis for a full rank design containing the intercept. Projecting the same initial shifts $s$ gives the same $s_\perp=(I-QQ^\top)s$ since $Q^\top Q=I$. For preliminary profile $y_g$, restrict to measured rows $O$ and form
$$
 A=Q_O^\top Q_O,\qquad
 b_g=A^{-1}Q_O^\top(y_g-s_\perp)_O,\qquad
 e_{gk}^2={\|(y_g-s_\perp)_O-Q_O b_g\|^2\over |O|-\dim(X)}(A^{-1})_{kk},
$$
where $\dim(X)$ denotes column rank. These are the normal equations and, for $A=LL^\top$, $(A^{-1})_{kk}=\|L^{-1}e_k\|^2$ with $e_k$ the coordinate vector. The C routine uses $K_g\ge2$ if any such protein exists and $K_g\ge1$ otherwise. It checks coverage, rank and positive residual variation. All checks, scores and standard errors are unchanged. With at least three usable profiles the returned shift is $s_\perp+Q_c\widehat\theta$ with a separate mode for each contrast coordinate. Fallbacks retain the same input shift. Thus the final normalised values and any stated downstream contrasts agree for singleton, multi-precursor and mixed tables. $\square$

**Why the assumptions matter.** The native projection alone is insufficient. Before centring, translating fitted coordinates by $c$ translates the unshrunk kernel iterate by $c$ but generally changes its shrinkage factor. Also `native/iceman_ice.c` L37, 8474-8507 tests near duplicates with tolerance $0.002+10^{-8}(|u|+|v|)/2$. Repeat $(10,10.0020002)$ down two precursor profiles across runs. They are separate before a column increment of 20, pooled afterwards, with an unchanged mask. This refutes unconditional preprocessing equivariance. A change in the number of retained precursors alone does not imply a change in every downstream estimate. Very large shifts can also erase representable differences. The end-to-end certificates use exactly representable shifts on 144 runs with 80 proteins and $K=1,3$.

### (c) A local rate and a finite-sample bound

Require $\mathbf 1_N\in\operatorname{col}(X)$ and $\operatorname{rank}(X)=P<N$. The mode calculation concerns rows passing the precursor screen, $|O|\ge\lceil N/2\rceil$, $|O|>P$, the Cholesky pivot test and residual checks. For incomplete core profiles assume arm-balanced MNAR after screening. In particular the projected null error
$$
 [(Q_O^\top Q_O)^{-1}Q_O^\top E_O]_k
$$
must remain centred in the modal score, including the effect of estimating $s_\perp$. Conditional reflection symmetry given the mask and scale suffices when the perpendicular correction contributes no projected error. Equal marginal detection rates alone do not imply this symmetry. Assume a unique unimodal null peak at zero, with negative second derivative in the smooth case. Discrete examples below use the score condition directly.

`native/iceman_ortho_norm_v4.h` [L32–67](../native/iceman_ortho_norm_v4.h#L32-L67) and [L186–223](../native/iceman_ortho_norm_v4.h#L186-L223). The code recursively keeps the shortest consecutive $\lceil m/2\rceil$ sorted observations, breaking equal widths to the left. With three it takes the closer pair unless gaps tie. Let $a_0$ be the final midrange, $d$ the width, $z_i$ the eligible coordinates, $s_i>0$ their standard errors and $h_i=\max(d,1.35s_i)$. Define
$$
 r_i=(z_i-a)/h_i,\quad w_i=s_i^{-2}e^{-r_i^2/2},\quad
 F(a)=\sum_iw_i(z_i-a),\quad H(a)=-F'(a)=\sum_iw_i(1-r_i^2).
$$
The updates are $T(a)=a+F(a)/\sum_iw_i$. The routine uses exactly 15 updates, computes $v=\sum_iw_i^2(z_i-a)^2/\max(H^2,10^{-30})$ at $a_{14}$, and returns
$$
 S(a_{15},v)={a_{15}(a_{15}^2-v)_+\over\max(a_{15}^2+v,10^{-30})}.
$$
This is a shrunk location. It need not maximise a density or solve the score equation.

**Units.** With balanced arms and $q_i=(2x_i-1)/\sqrt N$, the fitted orthonormal coordinate of $\theta x$ is $\sqrt N\,\theta/2$. Write $\ell_N=2/\sqrt N$ for conversion to the arm difference, choosing the orientation accordingly. A rate in arm units must include this conversion. More generally assume $\ell_N\asymp N^{-1/2}$. Work in native coordinates $z_i=a_*+U_i$ where $a_*=\theta_0/\ell_N$ is the null centre. Let the eligible count $m\asymp G$.

**Sufficient conditions.** On an interval about $a_*$ containing the pilot and its iterates with probability tending to one, assume the following.

1. The null residuals have a symmetric unimodal law centred at zero, with conditional symmetry given the standard errors. There is less than half contamination among eligible proteins. The *total weighted score* at $a_*$ is $O_p(\sqrt m)$, and $\sum w_i(a_*)\ge c m$ for a fixed $c>0$.
2. Bandwidths and standard errors are bounded above and away from zero in native units. The empirical update has Lipschitz constant $\rho<1$ on the interval. At the final variance evaluation $|H|\ge c' m$ for some $c'>0$.
3. For $J$ updates assume $\rho^J|a_0-a_*|=O_p(m^{-1/2})$. For the literal $J=15$ this is an additional pilot or contraction requirement. Assume the final denominator floor is inactive with probability tending to one, or $a_*=0$.

Then $\ell_N S(a_J,v)-\theta_0=O_p((GN)^{-1/2})$. In particular the estimate is consistent when $GN\to\infty$ under these assumptions.

**Proof.** Put $D=|F(a_*)|/\sum w_i(a_*)$. Iterating the triangle inequality gives
$$
 |a_J-a_*|\le\rho^J|a_0-a_*|+{1-\rho^J\over1-\rho}D.
$$
Here $D=O_p(m^{-1/2})$. Bounded bandwidths and standard errors imply each squared score is bounded since $|r|e^{-r^2/2}\le e^{-1/2}$. Thus $v=O_p(1/m)$. With inactive floor the shrinkage displacement is at most $\sqrt v$ for $|a|\le\sqrt v$, and otherwise equals $2|a|v/(a^2+v)\le\sqrt v$. With active floor it is at most $10^{-15}$ since shrinkage is towards zero. At $a_*=0$ shrinkage cannot increase absolute error. Multiply by $\ell_N$ to conclude. $\square$

**When the score assumption holds.** For independent rows and fixed bandwidths, bounded individual scores give variance $O(m)$. Symmetry cancels the null mean. The alternatives must have total expected score $O(\sqrt m)$, for example by sign balance or adequate separation. If all have $|U_i|\ge L\ge h_{\max}$, their absolute scores are bounded by $s_{\min}^{-2}L\exp[-L^2/(2h_{\max}^2)]$. Requiring this to be $O(m^{-1/2})$ suffices. Random width requires its own control, for example $d\le1.35\min s_i$ with probability tending to one. With common $h$, $T'(a)=\operatorname{Var}_{w(a)}(z)/h^2$ by differentiation of the weighted mean. For support of diameter $B$, variance is at most $B^2/4$ by comparison with the midpoint. Hence $\rho=B^2/(4h^2)$ works. A concrete fixed-step case is a strict majority atom at zero plus bounded symmetric residuals with $B<h$ and common $s$. The recursion then starts at zero with width zero and the curvature is bounded below throughout the hull. Under independent sampling with atom mass strictly above one half the majority event has probability tending to one.

**Finite-sample bound.** To make all constants explicit take independent identically distributed $U_i$ in an interval of diameter $B<h$ containing zero, with common $s$ and $h=1.35s$. The width is then automatically inactive. Put $c=\exp[-B^2/(2h^2)]$, $\kappa=c(1-B^2/h^2)$ and $\psi(u)=u\exp[-u^2/(2h^2)]$. Let $b_h=E\psi(U)$ and $\sigma_\psi^2=\operatorname{Var}\psi(U)$. For a converged empirical root $\tilde a$ in the hull,
$$
 |E\tilde a-a_*|\le E|\tilde a-a_*|
 \le { |b_h|+\sigma_\psi/\sqrt m\over\kappa}.
$$
For the actual return, a bound in arm units is
$$
 \left|E[\ell_N S]-\theta_0\right|
 \le \ell_N\left[
 \rho^{15} E|a_0-a_*|+
 {1-\rho^{15}\over c(1-\rho)}
 (|b_h|+\sigma_\psi/\sqrt m)+
 {B\over\kappa\sqrt m}+10^{-15}\right].
$$
**Proof.** The mean score after cancelling $s^{-2}$ has derivative at most $-\kappa$ throughout the hull. Its endpoint signs bracket zero. Apply the mean value theorem and $E|\overline\psi-b_h|\le\sigma_\psi/\sqrt m$. For the iterate, the kernel mass is at least $mc$, and the variance estimate is bounded by $B^2/(m\kappa^2)$. Substitute these bounds into the preceding proof. $\square$

**Skewness and contamination.** If the null density $f$ has mode zero, $f'(0)=0$ and $\sup|f'''|\le L_3$, Taylor expansion through the even quadratic and integration against the odd score give
$$
 |b_h|\le(1-p){L_3\over6}\int_{\mathbb R}u^4e^{-u^2/(2h^2)}du+
 p|E_1\psi(U)|
 =(1-p){\sqrt{2\pi}\over2}L_3 h^5+p|E_1\psi(U)|.
$$
The fourth Gaussian moment is three by two integrations by parts. For a population root joined to zero by a segment with negative score derivative of magnitude at least $\kappa_h$, divide this bound by $\kappa_h$. Thus a curvature lower bound proportional to $h^3$ gives $O(h^2)$ null smoothing bias. This last statement is a small-bandwidth result, separate from the fixed native bandwidth. For a direct skew example $f(u)=\phi(u)[1+0.2u^3e^{-u^2/2}]$, the odd perturbation integrates to zero and the score mean is $0.6(2+h^{-2})^{-5/2}>0$. The density is positive since $\max |u|^3e^{-u^2/2}=3^{3/2}e^{-3/2}$. Its derivative has sign $-\operatorname{sign}(u)$ since $0.2|u(3-2u^2)|e^{-u^2/2}\le0.2(3e^{-1/2}+2\cdot3^{3/2}e^{-3/2})<1$.

**Counterexamples to an unconditional rate.** For $U\sim N(d,1)$, completing the square yields $E\psi(U)=d[h^2/(1+h^2)]^{3/2}\exp[-d^2/(2(1+h^2))]$. A minority at $d=1$ with a standard normal null therefore displaces the population root. Even without contamination, the normal population update sends an offset $a$ to $a/(1+h^2)$. Fifteen updates multiply a starting error by a positive constant. Consistency of a pilot without a rate cannot supply the asserted rate by this argument. The code does not test these regularity assumptions.

A direct failure for the 15-step implementation is obtained by repeating a block of eight zeros and two ones with unit standard errors. Denote the number of blocks by $L$. The null distribution is symmetric with a single atom, and the pilot starts at zero with width zero. The first update is at least $0.2\exp[-1/(2\cdot1.35^2)]>0$. The weighted-variance derivative is non-negative, so every later iterate is at least as large. Replication multiplies score and curvature by $L$ and leaves the updates unchanged. The variance term divides by $L$ since the residual range is below the bandwidth and curvature is positive. Thus the returned location stays away from zero as $L$ grows. It misses the arm-scale rate by a factor of order $\sqrt G$ even when $N$ also grows.

### (d) Finite-bandwidth contamination and shrinkage

Take a common bandwidth $b$, common precision weights and an eligible mixture with null $N(0,\sigma^2)$ of weight $1-p$ and alternative $N(\mu_\Delta,\sigma^2+\tau_\Delta^2)$ of weight $p<1/2$. Let $B=b^2+\sigma^2$, $D=B+\tau_\Delta^2$. Completing the square for $Z\sim N(u,s^2)$ gives
$$
 E[(Z-a)e^{-(Z-a)^2/(2b^2)}]
 =\frac{b^3(u-a)}{(b^2+s^2)^{3/2}}
 e^{-(u-a)^2/[2(b^2+s^2)]}.
$$
Let $\epsilon_{\mathrm{bw}}$ be the displacement of the stationary root near zero. For $|\epsilon_{\mathrm{bw}}|\le R<\sqrt B$ the null restoring derivative has magnitude at least $b^3 B^{-3/2}K_R$, where $K_R=(1-R^2/B)e^{-R^2/(2B)}$. The other score has magnitude at most $b^3/(D\sqrt e)$ by maximising $|t|e^{-t^2/(2D)}$. The mean value theorem gives
$$
 |\epsilon_{\mathrm{bw}}|
 \le \frac{p}{1-p}\frac{B^{3/2}}{K_R D\sqrt e}.
$$
If the right side is less than $R$, endpoint signs guarantee a root there. For small $p$ the derivative at the uncontaminated root is non-zero, so implicit differentiation yields
$$
 \epsilon_{\mathrm{bw}}=\frac p{1-p}
 \left(\frac BD\right)^{3/2}\mu_\Delta
 e^{-\mu_\Delta^2/(2D)}+O(p^2).
$$
The leading term in units of $\sigma$ is bounded by $\frac p{1-p}\sqrt{(1+b^2/\sigma^2)/e}$, about $1.019\,p/(1-p)$ at $b=1.35\sigma$. With fixed $B,D,R$ and fixed non-zero arm shift $\bar\delta$, $\mu_\Delta=\sqrt N\,\bar\delta/2$. Bounding the other score on the whole interval by a constant times $(|\mu_\Delta|+R)e^{-(|\mu_\Delta|-R)^2/(2D)}$ for $|\mu_\Delta|>R$ gives exponential decay. A shift $c/\sqrt N$ leaves $\mu_\Delta=c/2$ fixed, hence a potentially non-vanishing offset in studentised units.

For the ideal rational rule $S_v(a)=a(a^2-v)_+/(a^2+v)$ with $S_0(0)=0$, the two cases in (c) give the sharp identity
$$
 \sup_a |S_v(a)-a|=\sqrt v
$$
by taking $|a|=\sqrt v$. For the pointwise risk comparison assume $v/v_m\to_p1$ for deterministic $v_m\asymp m^{-1}$, $(a-a_*)/\sqrt{v_m}\Rightarrow Z\sim N(0,1)$ and uniformly integrable squared standardised errors, ignoring the numerical floor. Under $a_*=h\sqrt{v_m}$ the standardised error converges to $S_1(h+Z)-h$. At $h=0$ the atom at zero has mass $2\Phi(1)-1\simeq0.6827$, and $E S_1(Z)^2<1$ by strict contraction off zero. This pointwise risk gain is sometimes called super-efficiency. The rate stays root-$m$. At fixed non-zero $a_*$ the displacement is $O_p(v_m)$ and the normal limit returns. The atom at $-h$ for finite $h$ proves local non-uniformity of the Leeb–Pötscher type at arm shifts of order $(mN)^{-1/2}$. No uniform normal approximation follows.

### CE 1.1. A majority shift or a moving mask
With four coordinates at zero, six at 16 and unit standard errors the recursive half lies at 16. The opposing kernel weight is $\exp[-16^2/(2\cdot1.35^2)]$ and the return rounds to 16. At five against five the leftmost tie rule selects zero in this ordering. Either cluster can be designated null without extra information. Equivalently, adding a common constant to all true effects and subtracting it from the arm loading preserves every measurement.

For detection above $0.5$, latent values $(0,1,3)$ have observed median 2. Adding one reveals the lowest value and gives median 2 again. The highest observed value after centring changes from 1 to 2. Holding a comparison run fixed changes the resulting contrast.

### CE 1.2. Asymmetric detection on the core

Give null core rows standard normal abundances, probit slope 2 and arm intercepts chosen for detection probabilities $0.8,0.4$. In Theorem 2 take $z_0=\Phi^{-1}(0.2)$ and $z_1=\Phi^{-1}(0.6)$. The observed arm difference converges to $2[\lambda(z_1)-\lambda(z_0)]/\sqrt5=0.550881\ldots$ with balanced runs. Overall coverage tends to $0.6$. If these rows determine the fitted mode, subtracting it from a completely observed null gives negative drift of order $\sqrt N$. This example concerns the input to the projected regression.

## Theorem 2. Heckman dispersion and link conversion

For an arm-homogeneous probit model the population one-step update lies between the selected and latent variances. Two common logistic rescalings give small uniform probability error, yet the deep-tail conditional variances differ.

### (a) Conditional variance and the strict Mills bound

Let $Y\sim N(\mu,\sigma^2)$, $\sigma>0$, and let $\varepsilon\sim N(0,1)$ be independent. Detect when $Z=\alpha+\beta Y+\varepsilon>0$. Define
$$
 d=\sqrt{1+\beta^2\sigma^2},\quad z_0=-(\alpha+\beta\mu)/d,\quad
 \rho=\beta\sigma/d,\qquad \lambda(z)=\phi(z)/\bar\Phi(z).
$$
Then
$$
 E(Y\mid D=1)=\mu+\sigma\rho\lambda(z_0),\qquad
 \operatorname{Var}(Y\mid D=1)=
 \sigma^2\left[1-{\beta^2\sigma^2\over1+\beta^2\sigma^2}
 \lambda(z_0)\{\lambda(z_0)-z_0\}\right].
$$

**Proof.** The standardised $T=(Z-\alpha-\beta\mu)/d$ is normal and detection means $T>z_0$. Since $\phi'(t)=-t\phi(t)$, integration by parts gives
$$
 \int_z^\infty t\phi(t)\,dt=\phi(z),\qquad
 \int_z^\infty t^2\phi(t)\,dt=\bar\Phi(z)+z\phi(z).
$$
Division by $\bar\Phi(z)$ gives mean $\lambda(z)$ and variance $1+z\lambda(z)-\lambda(z)^2$. The conditional variable exceeds $z$ almost surely and is non-degenerate. Hence $\lambda(z)>z$ and its variance is strictly positive. Since $\lambda(z)>0$,
$$
 0<\lambda(z)(\lambda(z)-z)<1\qquad(z\in\mathbb R).
$$
This proves the required inverse Mills bound directly. The standardised $Y$ has covariance $\rho$ with $T$, so its residual after subtracting $\rho T$ is jointly Gaussian and uncorrelated with $T$, hence independent of it. The residual variance is $1-\rho^2$. Add this variance to $\rho^2\operatorname{Var}(T\mid T>z_0)$ and restore units. The variance ratio lies strictly between $1-\rho^2$ and one when $\beta\ne0$. For $\beta=0$ detection is independent and the ratio is exactly one. $\square$

**Implementation and bound.** `native/iceman_ortho_norm_v4.h` [L230–263](../native/iceman_ortho_norm_v4.h#L230-L263) and `iceman/_engine_v8.py` [L3378–3382](../iceman/_engine_v8.py#L3378-L3382). On the eligible unweighted two-group branch with at least five runs per arm and no offset, `ortho_disp` uses observed arm means of `eta_res`, per-run curve parameters and the input variance $s^2$. A non-positive input or an arm without observations leaves it unchanged. For $m$ measured entries let $\widehat r_i$ denote the plug-in variance ratio. The update is
$$
 s_{\rm out}^2=s^2{m\over\sum_{i=1}^m\max(0.55,\widehat r_i)},
 \qquad s^2\le s_{\rm out}^2\le s^2/0.55
$$
in exact arithmetic with exact Mills ratios. Each denominator term lies in $[0.55,1]$, which proves the bound. The upper limit prevents unbounded amplification from a small estimated ratio. The tail denominator in C also has a $10^{-300}$ guard, so extreme numerical tails need not obey the exact Mills identity. Even at known $z_0=0$ and $\beta\sigma=5$, the ratio is $1-(25/26)2/\pi<0.55$. Clipping therefore undercorrects this idealised case. Observed arm means themselves have selection bias by the first identity. The update is a bounded dispersion correction, with no general unbiasedness guarantee.

### (b) Population one-step inequality

Let the variance $\sigma_g^2$ be common across two arms, with constant $(\alpha_j,\beta_j)$ within arm $j$, $\beta_j\ge0$, pure arm means and no additional selection. Let $p_j$ be the arm proportions among detections. With $c_j=\beta_j^2\sigma_g^2$, $t_j=c_j/(1+c_j)$, $L(z)=\lambda(z)(\lambda(z)-z)$ and $\nu_j=1-t_jL(z_j)$, put $s_{g,\mathrm{obs}}^2=\sigma_g^2\sum_j p_j\nu_j$. This is the population within-arm residual variance. Let $s_{g,\mathrm{disp}}^2$ use the native formula with these population inputs.

**Proof.** First $L=\lambda'$ is strictly increasing. For a normal excess $D=T-z$ conditional on $T>z$, its survival $S(x)$ has increasing hazard $\lambda(z+x)$ since $\lambda'>0$. Integration gives $S(x+y)<S(x)S(y)$ for positive $x,y$. Integrating over the quadrant gives $E D^2/2<(E D)^2$. Thus $\operatorname{Var}D=1-L(z)<(\lambda-z)^2$. Differentiating $L$ gives $L'=\lambda[(\lambda-z)^2-(1-L)]>0$.

The observed mean increases by $\sigma_g\sqrt{t_j}\lambda(z_j)$. Put $u=s_{g,\mathrm{obs}}^2/\sigma_g^2\le1$. Then
$$
 \widehat z_j=\frac{z_j-t_j\lambda(z_j)}{\sqrt{1-t_j(1-u)}}\le z_j .
$$
For $z_j\le0$ this follows by signs. For $z_j>0$ use $1-\sqrt{1-t_j(1-u)}\le t_j$ and $\lambda(z_j)>z_j$. Also $\widehat c_j=c_j u\le c_j$. Each clipped retention is therefore at least $\nu_j$ and at most one. Average with the same $p_j$ and divide to obtain
$$
 s_{g,\mathrm{obs}}^2\le s_{g,\mathrm{disp}}^2\le\sigma_g^2 .
$$
The inequality also holds for the probability limits of consistent input moments. A random sample variance can exceed $\sigma_g^2$. Heterogeneous selection within an arm adds between-run mean variation. Neither setting has this unconditional upper guarantee. $\square$

**CE 2.1. Deep selection.** With $\mu=-2,\sigma=1,\alpha=0,\beta=3$, $z=6/\sqrt{10}$. Detection probability is $0.028890$, the observed mean is $0.165494$ and the variance is $0.208526$. The native update at these inputs gives $0.331269$, still below one even with arbitrarily many runs. If selection vanishes so that $t_jL(z_j)\to0$, the two bounds converge to the same variance.

### (c) Probit versus logistic selection

`native/iceman_csva_v3.h` [L1580–1600](../native/iceman_csva_v3.h#L1580-L1600). Put $s(x)=(1+e^{-x})^{-1}$. Matching $k/4=\phi(0)$ gives $k=\sqrt{8/\pi}$. Variance matching uses $k=\pi/\sqrt3$ since the standard logistic variance is $\pi^2/3$ (integrate $2x$ against the two logistic tails, expanding $1/(1+e^x)$ into its alternating exponential series).

To compute the exact Kolmogorov distance, set
$$
 H_k(z)=\log(4\phi(z)/k)+2\log\cosh(kz/2).
$$
The derivative of $\Phi(z)-s(kz)$ has the sign of $H_k$. On $z>0$, $H_k''=-1+(k^2/2)\operatorname{sech}^2(kz/2)$ decreases through zero for both choices. Thus $H_k'$ starts at zero, increases and then decreases to $-\infty$. There is one positive root for the slope match ($H_k(0)=0$) and two for the variance match ($H_k(0)<0<H_k(1)$). By odd symmetry and the limits at infinity the exact distance is $\max_{z>0:H_k(z)=0}|\Phi(z)-s(kz)|$. Bisection gives the rounded values below.

| Match | Positive stationary points | Distance |
|---|---|---|
| Origin slope | 1.731830 | 0.017671 |
| Variance | 0.682761 and 2.374747 | 0.022663 |

Let $\alpha+\beta\mu\to-\infty$ with fixed $\beta,\sigma>0$ and $c=\beta^2\sigma^2$. In standardised coordinates $Y=\mu+\sigma Z$, divide the logistic weight by $e^{k(\alpha+\beta\mu)}$. The ratio tends to $e^{k\beta\sigma Z}$ and is bounded by it, even after multiplication by $1+Z^2$ with the same polynomial envelope. Dominated convergence and completing the square give a shifted unit normal for $Z$. For probit, $\Pr(D>x)\le e^{-zx}$ for $z>0$ by the hazard bound in (b), so $\operatorname{Var}D\le 2/z^2$ and $L(z)\to1$. Hence
$$
 \nu_{\mathrm{log}}\to1,\qquad \nu_{\mathrm{prob}}\to\frac1{1+c}.
$$
A small error in detection probability gives no comparable relative guarantee for the conditional variance.

## Theorem 3. Crossed whitening, censored surrogate variables and Huber alignment

For the specified covariance the two-stage transform whitens exactly. The crossed pilot identifies its covariance components from pair moments under the rank and pair conditions below. Alignment of a contrast with latent factors needs information along every fitted direction. The Dev Wave 7 (`v0.1.0`) iteration checks stationarity on its retained subspace.

### (a) Topology and protected design

`native/iceman_unified_v4.h` [L246–304](../native/iceman_unified_v4.h#L246-L304). Let $z_i$ be the $q$ patient random-effect covariates at visit $i$. Assume centred scores with the covariance in (b), a common patient covariance $\Sigma$, independent patients apart from plate, and no additional off-diagonal covariance. Different patients on the same plate have covariance $\sigma_p^2$. The number of such ordered pairs equals $\sum_b n_b^2-N$ minus the within-patient ordered same-plate count. A positive count identifies this moment. For each unordered within-patient pair $(i,l)$ subtract $\sigma_p^2$ if the plate is shared. The remaining covariance is $z_i^\top\Sigma z_l=u_{il}^\top\operatorname{vech}(\Sigma)$, using diagonal products and sums of the two crossed products off diagonal. Therefore the moment system is injective exactly when
$$
 A=\sum_{(i,l)}u_{il}u_{il}^\top\succ0,\qquad
 \dim A=\frac{q(q+1)}2
$$
where dimension denotes the number of rows. Indeed $v^\top A v=\sum(u_{il}^\top v)^2$. Diagonal moments then give the residual variance. These are conditions for this pilot. Median pooling, truncation, score estimation and finite counts can affect estimation.

**CE 3.1.** One visit per patient gives $A=0$ even if every patient shares a plate. The pilot returns $-3$. A plate unique to each patient instead defeats the between-patient step.

**Protection alone.**
Let $X$ have full column rank, $P_X=X(X^\top X)^{-1}X^\top$, and $Y=X\beta+U\gamma+E$ for one protein across runs. Write $U=XA+U_\perp$ with $X^\top U_\perp=0$. Let any estimated factor matrix $F$ satisfy $X^\top F=0$ and have full rank after redundant columns are removed.

**Proof.** $(I-P_X)Y=U_\perp\gamma+(I-P_X)E$ contains no $XA\gamma$ term. The normal equations for $[X,F]$ are block diagonal, so even a data-dependent $F$ gives
$$
 \widehat\beta=(X^\top X)^{-1}X^\top Y
 =\beta+A\gamma+(X^\top X)^{-1}X^\top E .
$$
If $X^\top X/N$ has a positive definite limit and $X^\top E/N\to_p0$, the last term vanishes in probability. No bias along the protected design has been removed. The same argument applies after applying a common invertible whitening transform to every term and defining orthogonality there. A nonlinear censored fit need not obey the ordinary least squares identity. $\square$

### (b) Exact crossed whitening

For disjoint patient blocks and a plate incidence matrix $P$ with one unit entry per row, suppose
$$
 V=\sigma_\varepsilon^2 I+\operatorname{blockdiag}(Z_j\Sigma_jZ_j^\top)+\sigma_p^2PP^\top,
 \qquad \sigma_\varepsilon>0,\ \Sigma_j\succeq0,\ \sigma_p^2\ge0 .
$$
Factor $\Sigma_j=L_jL_j^\top$. Put $U_j=Z_jL_j/\sigma_\varepsilon$, $U=\operatorname{blockdiag}(U_j)$, $A=I+UU^\top$, $B=A^{-1/2}$, $\tau=\sigma_p^2/\sigma_\varepsilon^2$, $D=\sqrt\tau BP$ and $C=(I+DD^\top)^{-1/2}$. Then $W=CB/\sigma_\varepsilon$ obeys $WVW^\top=I$.

**Proof.** By direct multiplication,
$$
 A^{-1}=I-U(I+U^\top U)^{-1}U^\top,\qquad D^\top D=\tau P^\top A^{-1}P .
$$
For any rectangular $U$, a right eigenvector $v$ of $U^\top U$ with eigenvalue $t>0$ gives a unit left direction $Uv/\sqrt t$ when $v$ is unit. The orthogonal complement of the image is unchanged by $I+UU^\top$. Consequently its power $a=\pm1/2$ is $I+U f_a(U^\top U)U^\top$, where
$$
 f_a(t)={(1+t)^a-1\over t},\quad s=\sqrt{1+t},\quad
 f_{-1/2}(t)=-{1\over s(1+s)},\quad f_{1/2}(t)={1\over1+s}.
$$
Rationalisation gives the last two expressions including their continuous limits at zero. Apply this identity blockwise for $B$ and again with $D$ for $C$. Since $B(V/\sigma_\varepsilon^2)B=I+DD^\top$, conjugating by $C$ proves the claim. Inversion reverses the order. Generally $CB\ne BC$ and $W$ need not be symmetric. $\square$

`native/iceman_unified_v4.h` [L10–25](../native/iceman_unified_v4.h#L10-L25), [L30–130](../native/iceman_unified_v4.h#L30-L130) and [L424–474](../native/iceman_unified_v4.h#L424-L474). The C implementation operates in unit residual variance with one shared positive definite covariance passed to Cholesky, up to three random coefficients and up to 256 plates. It forms the small plate Gram matrix using the displayed inverse, diagonalises both small problems and applies patient then plate factors. The inverse is used on extracted factors. The general heterogeneous formula above requires separate block factors. Whitening is exact for the supplied covariance in exact arithmetic. Estimating it from scores adds a distinct statistical error.

**Spiked residual regime.** Let $P_W$ project onto $\operatorname{col}(W[X,B_{\mathrm{plate}}])$. Factor extraction uses $(I-P_W)W$ followed by row standardisation. A factor in the protected space gives exactly zero after projection. Write $d=N-\operatorname{rank}(W[X,B_{\mathrm{plate}}])$. For interpretation assume $d/G\to\gamma\in(0,\infty)$, fixed retained dimension, approximately isotropic residual noise with bounded fourth moments, and separated technical spikes **after** projection and standardisation. In the unit-noise spiked covariance parametrisation assume population excesses above $\sqrt\gamma$, and explicitly require the corresponding sample roots to clear the chosen software threshold with a gap. These are spectral assumptions. The code compares extracted roots with a supplied threshold. A detectable spike alone does not give a consistent loading basis. Any recovery argument using population loadings additionally needs negligible subspace error or an independent fixed basis. The fitted variance components and rank are treated as fixed. The lagged third-derivative term in the random-effect fit does not prove that approximation error vanishes with a bounded visit count.

### (c) What alignment identifies

For a scalar contrast let $\delta_g=\beta_g+\gamma_g^\top\alpha_0$ be its population value after design protection. Stack loadings as rows of $\Gamma$. Suppose at most $s$ entries of $\beta$ are non-zero.

**Lemma 3a.** In the noiseless model, uniform identification of $\alpha_0$ for every such signal holds if and only if every $h\ne0$ gives more than $2s$ non-zero entries of $\Gamma h$.

**Proof.** Two admissible decompositions imply $\Gamma(\alpha_1-\alpha_2)=\beta_2-\beta_1$, supported on at most $2s$ entries. Conversely if some $\Gamma h$ has support at most $2s$, split this support into sets of size at most $s$. Put $\beta_2$ equal to $\Gamma h$ on the first and $\beta_1$ equal to $-\Gamma h$ on the second, zero elsewhere. Then $(h,\beta_1)$ and $(0,\beta_2)$ yield the same observation. This includes a rank defect when the support is empty. $\square$

Uniform identification requires $2s<G$. This condition suffices for one factor if every loading is non-zero. More generally every subset of $G-2s$ rows must span the loading space. With $\Gamma=(0,0,1)^\top$ and $\delta=(0,0,0.6)^\top$ a strict majority of nulls allows both explanations. Conversely if $\beta=\Gamma h$ is dense, $\delta=\Gamma(\alpha_0+h)$ is observationally identical to pure confounding. Full alignment can remove the whole disease component. A gate weight $\omega$ leaves $(1-\omega)\Gamma h$ when $\alpha_0=0$ and the fitted alignment equals $h$.

**Estimating equation.** `native/iceman_unified_v4.h` [L664–711](../native/iceman_unified_v4.h#L664-L711), [L763–781](../native/iceman_unified_v4.h#L763-L781), [L1032–1226](../native/iceman_unified_v4.h#L1032-L1226) and [L1295–1347](../native/iceman_unified_v4.h#L1295-L1347), `native/iceman_v4.c` [L120–136](../native/iceman_v4.c#L120-L136). Write $d_g=\delta_g+\epsilon_g$, $x_g=\gamma_g+u_g$, with conditionally centred errors and joint covariance
$$
 C_g=\begin{pmatrix}s_g^2&c_g^\top\\c_g&D_g\end{pmatrix}.
$$
The native fit eliminates patient blocks by Schur complements, inverts the remaining joint working curvature and retains its fixed and loading block. This gives a plug-in covariance for the following argument. With $r_g=d_g-x_g^\top\alpha$,
$$
 E[x_g r_g-c_g+D_g\alpha\mid\delta_g,\gamma_g]
 =\gamma_g(\delta_g-\gamma_g^\top\alpha).
$$
Indeed the two noise products have means $c_g$ and $D_g\alpha$ and all linear noise terms vanish. Huber loss has derivative $\psi_{1.345}$, so the ordinary slope score is $w_gx_gr_g$ with $w_g=s_g^{-2}\min(1,1.345/|r_g/s_g|)$, taking the minimum as one at zero. Applying the moment correction inside this weight gives the implemented estimating equation
$$
 \sum_g w_g(x_g r_g-c_g+D_g\alpha)=0,\quad
 A=\sum_g w_g(x_gx_g^\top-D_g),\qquad
 \alpha_{\rm next}=A^+\sum_gw_g(x_gd_g-c_g).
$$
The last expression solves the frozen system on the retained eigenspace. With $m$ estimable rows the code retains eigenvalues exceeding $\lambda_{\max}/\sqrt m$ when the maximum is positive. It stops after at most 60 iterations or a step below $10^{-12}$. Its influence rows are $h_g=A^+w_g(x_g r_g-c_g+D_g\alpha)$ at the last linearisation, with $\widehat V_\alpha=\sum h_gh_g^\top$. The gate requires at least 55% of residuals within $2.5s_g$ and $T^2=\alpha^\top\widehat V_\alpha^+\alpha$ above the tabulated threshold $c_k$. It then uses $t^2(3-2t)$ with $t=\min(1,T^2/c_k-1)$. Otherwise it is zero. This is a frozen-weight calculation. It omits derivatives of the weights and the gate.

**Two independent limitations.** A residual-dependent weight can destroy unbiasedness. At $\alpha=0$ take $x=d$ equal to $-2,0,0,2$ with equal probabilities, $c=2$ and $s=\sqrt2$. Then $E(xd-c)=0$, but $E[w(xd-c)]=(1.345/\sqrt2-1)/2<0$. Even with exact loadings, five unit loadings, unit standard errors and effects $(0,0,0,4,4)$ give the ordinary Huber root $2(1.345)/3$ by balancing three linear and two saturated residuals. A null majority therefore does not prove consistency of this particular algorithm. For a population estimating-equation argument one also needs a vanishing weighted moment at the truth, a uniquely identified stable root and convergence to it.

**Directional loading-weighted null dominance.** For exact loadings write $l_g=v^\top\gamma_g$ for a unit vector $v$, and let $\mathcal N$ denote true nulls. At displacement $tv$ the restoring null score for noiseless nulls is
$$
 D_v(t)=\sum_{g\in\mathcal N}\frac{|l_g|}{s_g}
 \min\left(\frac{t|l_g|}{s_g},1.345\right).
$$
Every alternative contributes at most $1.345|l_g|/s_g$ in absolute value. Thus the sufficient condition $D_v(t)>\sum_{g\notin\mathcal N}1.345|l_g|/s_g$ for all $v$ forces every ordinary Huber solution inside radius $t$. Indeed the radial score is strictly inward at the boundary and non-increasing outwards. In the linear region $D_v(t)=t\sum_{\mathcal N}l_g^2/s_g^2$. This gives the scale on which information must dominate contamination. With noisy or corrected loadings require the same inward margin for the population corrected score and uniform concentration to smaller error. To get consistency the margin must hold at every fixed small radius with probability tending to one. A bound at one radius gives only a bound on displacement.

**CE 3.2.** Give 90 of 100 proteins zero loading and zero effect. Give the other ten loading one and effect two, with no technical alignment. Only these ten inform the slope. The ordinary Huber score has its unique root at two. Full subtraction erases all ten effects. This example concerns the estimating equation with exact loadings. A closed gate can still suppress subtraction.

### (d) The Dev Wave 7 (`v0.1.0`) damping and fallback guarantee

[`c1_residual` and `c1_irls`](../native/iceman_unified_v4.h). Let $T(\alpha)=A(\alpha)^+b(\alpha)$ with the retained inverse and right side above, $R(\alpha)=\|T(\alpha)-\alpha\|_\infty$. In iteratively reweighted least squares (IRLS), corrected row matrices $x_gx_g^\top-D_g$ can be indefinite. No contraction follows from Huber convexity. The candidate tries fractions $1,2^{-1},\ldots,2^{-16}$ along $T(\alpha)-\alpha$, accepting a supported trial only when its **undamped** residual decreases. Hence accepted residuals strictly decrease. A positive-rank success requires $R<10^{-12}$ within 60 residual checks on the main iteration path. The accepted displacement alone never certifies convergence. On a full-rank solve the score norm is at most $\|A\|_\infty R$ by multiplication. At reduced rank this bound applies to the projected score.

If correction stalls, the solver retries ordinary Huber from zero, dropping both covariance terms. Failure of both attempts returns $-4$. Zero initial supported rank closes the gate, and insufficient rows return $-3$. These exit tests guarantee a checked residual or a declared alternative, without ensuring existence of a corrected root. For seven responses $-3$ and five responses $9$, unit loadings and standard errors and $D_g=0.6$, the fallback equation is $7(-3-\alpha)+5(1.345)=0$. Its solution $-2.0392857\ldots$ is reproduced by the candidate.

**Gate regularity.** A stable open gate follows if the modal fraction has limit above $0.55$ and $T^2$ diverges. A stable closed gate needs its own separation condition. At zero alignment a non-degenerate standardised Wald statistic can still exceed a fixed threshold. Near either decision boundary the frozen covariance omits selection variation.

### (e) Variance of the aligned contrast

Let $(\widehat\beta,\widehat\gamma)$ have means $(\beta,\gamma)$ and covariance $C$. Let $\widehat\alpha$ be independent of that pair with mean $\alpha$ and covariance $V_\alpha$. Assume finite second moments and fixed $\omega$. Then for $\widehat\theta=\widehat\beta-\omega\widehat\alpha^\top\widehat\gamma$, $a=(1,-\omega\alpha^\top)^\top$,
$$
 \operatorname{Var}(\widehat\theta)=a^\top C a+
 \omega^2\{\gamma^\top V_\alpha\gamma+\operatorname{tr}(V_\alpha C_{\gamma\gamma})\}.
$$
**Proof.** Conditional on the pair, the mean is $a^\top(\widehat\beta,\widehat\gamma^\top)^\top$ and the variance is $\omega^2\widehat\gamma^\top V_\alpha\widehat\gamma$. Apply total variance and use $E(\widehat\gamma\widehat\gamma^\top)=C_{\gamma\gamma}+\gamma\gamma^\top$. This is an exact independent-product formula. In the first-order delta approximation the product of the two centred errors is omitted, removing the trace. With dependence, the linearised variance also contains $-2\omega a^\top\operatorname{Cov}((\widehat\beta,\widehat\gamma),\widehat\alpha)\gamma$. For example, let $\widehat\beta=\widehat\alpha$ be the same random sign, $\widehat\gamma=1$ and $\omega=1$. The result is identically zero while the independence expression gives two. $\square$

`native/iceman_unified_v4.h` [L1334–1373](../native/iceman_unified_v4.h#L1334-L1373) uses shared influence rows across contrasts and contracts each covariance block with the fitted loading outer product plus its covariance. For contrast rows $i,j$ this replaces the scalar multiplier by $\omega_i\omega_j$ and the quadratic form by $a_i^\top C a_j$. The same proteins can enter both stages. The cross-sectional algorithm in `native/iceman_csva_v3.h` [L1341–1438](../native/iceman_csva_v3.h#L1341-L1438) differs from the unified routine. It uses an elemental shorth search and bisquare weights in automatic mode, with Huber weights in the control-based branch. The formula describes the implemented plug-in calculation and gives no exact repeated-sampling guarantee for that reuse.

## Theorem 4. Measured-cell variance floor and the HC2 sandwich

For a common scale and a positive semidefinite information increment, measured-only covariance dominates the augmented inverse in Loewner order. Independently, the scalar maximum enforces a floor whenever a valid measured block is stored. Neither statement centres a misspecified score.

### (a) Expected, observed and measured information

Let $Y=\mu+\sqrt v\,Z$ with $Z$ standard normal, $v>0$, and fixed detection probability $p(y)=\pi/(1+\exp[-a-by])$, $0<\pi\le1$. An independent additional retention step keeps detections with probability $\tau\in(0,1]$. Conditional on fixed parameters suppose runs are independent. Define $d_j=E[p(Y)Z^j]$ for $j=0,1,2$, $q=1-d_0$ and $q_\tau=1-\tau d_0$. In units of standardised location the missing score, missing observed information and unconditional expected information are
$$
 u_\tau=-{\tau d_1\over q_\tau},\qquad
 J_\tau={\tau(d_2-d_0)\over q_\tau}+u_\tau^2,\qquad
 F_\tau=\tau d_2+q_\tau u_\tau^2.
$$

**Proof.** The measured density is the Gaussian density times $\tau p(y)$, so its standardised location score is $Z$ and negative second derivative is one. At fixed $y$ the first two derivatives of the Gaussian density in standardised location equal that density times $Z$ and $Z^2-1$. Polynomial Gaussian envelopes justify differentiation under the integral locally in location. Thus the missing probability has derivatives $-\tau d_1$ and $-\tau(d_2-d_0)$. Differentiate $\log q_\tau$ to obtain $u_\tau$ and $J_\tau$. Integrate the squared score over measured and missing outcomes to obtain $F_\tau$. Substitution also gives $F_\tau=\tau d_0+q_\tau J_\tau$. $\square$

Let $h=\tau q/q_\tau$. Substituting $d_1=-q u_1$ yields
$$
 u_\tau=h u_1,\quad J_\tau=h[J_1-(1-h)u_1^2],\quad
 F_\tau=\tau[F_1-(1-h)q u_1^2].
$$

`native/iceman_csva_v3.h` [L251–277](../native/iceman_csva_v3.h#L251-L277), [L315–349](../native/iceman_csva_v3.h#L315-L349) and [L434–456](../native/iceman_csva_v3.h#L434-L456). The program uses numerical moments, sometimes interpolated, and a positive information guard. The negative term can make **observed information negative**, meaning positive curvature of the missing log likelihood. Negative log-likelihood curvature in the sense $(\log q_\tau)''<0$ would instead give positive information.

For design $M$ and measured indicators $R_i$, the three matrices are $M^\top\operatorname{diag}(w_i)M$ with respective weights
$$
 w_i^F=F_{\tau,i}/v_i,\qquad
 w_i^O=[R_i+(1-R_i)J_{\tau,i}]/v_i,\qquad
 w_i^M=R_i/v_i .
$$
This follows from the chain rule for $\mu_i=M_i b$. With $\pi=1$, $\mu=0$, $v=1$, logistic intercept 3, slope 1 and $\tau=0.8$, the numerical integrals give $J_\tau\simeq-0.105955$. Take six rows with intercept and alternating $-1,+1$ and remove one row of each sign. The matrices are approximately $4.304843 I_2$, $3.788091 I_2$ and $4I_2$ respectively. Expected precision exceeds both alternatives. With all six measured, observed precision is $6I_2$ and the comparison reverses. Changing only the intercept to 2 in the four-measurement example puts expected information between observed and measured information. For positive definite $F\succ O$, diagonalising $O^{-1/2}FO^{-1/2}\succ I$ and taking reciprocal eigenvalues gives $F^{-1}\prec O^{-1}$. No general ordering holds across masks.

**Retention estimation.** `native/iceman_csva_v3.h` [L351–356](../native/iceman_csva_v3.h#L351-L356), [L411–432](../native/iceman_csva_v3.h#L411-L432) and [L1709–1715](../native/iceman_csva_v3.h#L1709-L1715). When curves were not supplied and common balancing fails, the code forms $w_i=R_i/p(Y_i)$, defined as zero when missing. Since $E(w_i\mid Y_i)=\tau$, the sample mean estimates retention for fixed correct curves. With $s=\sum w_i>0$ the implemented estimate is
$$
 \widehat\tau=\min\left(1,{s\over N}+\sqrt{2\log G}\,
 \sqrt{\max(0,\sum w_i^2-s^2/N)\over N(N-1)}\right).
$$
It sets $\widehat\tau=1$ if $s=0$. This is a thresholded inverse-probability estimate. Treating this same-row estimate as fixed suppresses its sampling uncertainty. For comparison, in a regular joint likelihood with nuisance information $D\succ0$ and cross block $B$, elimination from the block normal equations gives $F-BD^{-1}B^\top\preceq F$ since the subtracted quadratic form is a squared norm. This comparison is illustrative. The actual estimate is not a likelihood profile.

### (b) Domination and the selective variance-floor rule

Let $I_{\mathrm{obs}}=M_O^\top W_O M_O\succ0$ denote **measured-only** information for design $M=[X,Z]$, and let $I_{\mathrm{full}}=I_{\mathrm{obs}}+I_{\mathrm{miss}}$ with $I_{\mathrm{miss}}\succeq0$. Require $n_{\mathrm{obs}}>P+k$, positive residual degrees of freedom after screening cost, successful pivots and $(I_{\mathrm{obs}})_{jj}(I_{\mathrm{obs}}^{-1})_{jj}(P+k)\epsilon_{\mathrm{mach}}<1$ on every coordinate. Inverting $I+I_{\mathrm{obs}}^{-1/2}I_{\mathrm{miss}}I_{\mathrm{obs}}^{-1/2}$ gives eigenvalues at most one. Congruence, common positive scaling and the same contrast extraction give
$$
 C_{\mathrm{full}}\preceq C_{\mathrm{obs}} .
$$
For $\Delta=C_{\mathrm{obs}}-C_{\mathrm{full}}$, $a^\top\Delta a\ge0$ and $\operatorname{tr}(V_\alpha\Delta_{\gamma\gamma})\ge0$ since the latter is the trace of a positive semidefinite congruence when $V_\alpha\succeq0$. These are exactly the changing terms in the aligned variance $V(C)$ of Theorem 3. A common strict-mode addition cancels. The conditional theorem does not order an expectation over masks against every realised mask.

`native/iceman_csva_v3.h` [L536–594](../native/iceman_csva_v3.h#L536-L594), [L660–701](../native/iceman_csva_v3.h#L660-L701), [L1181–1208](../native/iceman_csva_v3.h#L1181-L1208), [L1352–1366](../native/iceman_csva_v3.h#L1352-L1366), [L1533–1560](../native/iceman_csva_v3.h#L1533-L1560) and [L1709–1715](../native/iceman_csva_v3.h#L1709-L1715). In Dev Wave 7 an unconditional `bound = rows[g].measured` call was evaluated, but our pre-launch 105-matrix re-sweep ([FAFO_V010.md](FAFO_V010.md)) showed that forcing the floor onto proteins with unit retention wiped out 431 of 446 low-abundance MNAR true positives. `ICEMAN v0.1.0` therefore restores the selective rule `bound = (retention && retention[g] < 1) ? rows[g].measured : NULL` (verified by `4.selective_floor` in [verify_proofs.py](verify_proofs.py)), applying the measured-cell floor whenever extra protein-specific retention thinning is active on incomplete retained-factor fits (`k && obs < in->N`). The destination on complete rows remains zero-initialised. With $m_{\mathrm{screen}}$ screened rows, the retained-factor support check uses $\nu=[n_{\mathrm{obs}}-P-k-k(N-P-k)/m_{\mathrm{screen}}]_+>0$. The zero-factor fit has a separate path.

For a valid retained-factor fit (excluding any common strict-mode addition), the aligned variance rule is
$$
 \mathrm{SE}^2 = \begin{cases}
 \max\{V(C_F),V(C_{\mathrm{obs}})\}, & k>0,\ n_{\mathrm{obs}}<N,\ \widehat\tau_g<1,\\
 V(C_F), & \text{otherwise.}
 \end{cases}
$$
The packed lower triangle doubles the off-diagonal quadratic and trace terms. The maximum dominates each argument even if the matrix order fails. In the six-row example above it can remain below the inverse of the realised full negative Hessian. In particular $\tau\pi<1$ permits negative missing curvature as the missing probability levels off. If all non-zero missing increments are negative the realised information decreases on their span. The measured block uses a common fitted scale and model-based weights. Severe unbalanced heteroskedasticity can still invalidate it.

**CE 4.1.** Take independent standard normal arms with missingness completely at random within arm at rates $q_0=0.8,q_1=0.1$. Fit a unit-variance censored model with common detection $s(4y)$ and separate means. At zero the measured score has mean zero but the missing log probability $h(\mu)=\log E[1-s(4(\mu+Z))]$ has $h'(0)<0$. Expected arm scores are $q_j h'(0)$. At any common finite maximiser one would have $\mu=q_j h'(\mu)/(1-q_j)$ for both arms, impossible since $h'<0$. Each objective attains a finite maximum by its measured quadratic term. With convergence to distinct optima and standard errors of order $n_{\mathrm{obs}}^{-1/2}$, coverage of zero tends to zero.

### (c) Run-score HC2

`native/iceman_ortho_score_v4.h` [L1–27](../native/iceman_ortho_score_v4.h#L1-L27) and `native/iceman_ice.c` [L14522–14676](../native/iceman_ice.c#L14522-L14676), [L14736–14832](../native/iceman_ice.c#L14736-L14832) and [L16164–16183](../native/iceman_ice.c#L16164-L16183). With accepted inverse $K$, last coefficient vector $e_P$, run score $u_s$ and included run curvature $H_s$, define
$$
 \begin{aligned}
 D(h)&=\max(10^{-8},1-\max(0,h)),\\
 S&=\sum_s\frac{(e_P^\top K u_s)^2}{D(\operatorname{tr}(KH_s))},\\
 V_{\mathrm{new}}&=v+\frac{\nu-25}{\nu+25}(S-v)_+,\qquad \nu>25.
 \end{aligned}
$$
This is the heteroskedasticity correction HC2 with clipped leverage. Accumulating the run contributions before squaring retains their cross terms. Ascertainment enters the influence but the run leverage call passes a null curvature pointer. When the shared term is inactive, including the $N>128$, $\log p_{00}<-60$ truncation, its omission is exact. Otherwise this is a working leverage. The caller skips the update at lower degrees of freedom. For $E S=v$ and fixed $v$, $E(S-v)_+=E|S-v|/2$. Thus the positive part alone can raise the mean. If $\sqrt{\nu}(S/v-1)$ has a uniformly integrable normal limit of variance two, the increase is asymptotic to $v/\sqrt{\pi\nu}$.

For a usual sandwich limit one additionally needs a centred score at the target, independent runs or appropriate cluster aggregation, a central limit theorem, consistent bread and meat, growing degrees of freedom and controlled leverage, for example vanishing maximum leverage. Under those assumptions the Taylor expansion of the score yields the inverse derivative times the score sum to first order. The maximum rule can retain a larger working variance. The rule by itself gives no coverage theorem.

## Theorem 5. Scale-anchored accelerated failure time inference

For the Firth-anchored AFT model, the `v0.1.0` working information (introduced in Dev Wave 7) for a scalar exposure slope is strictly positive at every finite identified parameter point. Under the active-rank and scale assumptions in (b), the anchored log likelihood plus half the log of this information tends to $-\infty$ in both slope tails, even along varying nuisance sequences. A continuous finite nuisance profile on $\mathbb R$ therefore attains a finite penalised maximum.

### (a) The Dev Wave 6 observed-information problem

Use $b=\beta$ for the tested slope. The following definitions of $H$, $I$ and $L_F$ describe the **reference** implementation where its profile is regular.

`native/iceman_aft_v4.h` [L5–10](../native/iceman_aft_v4.h#L5-L10), [L71–100](../native/iceman_aft_v4.h#L71-L100), [L502–595](../native/iceman_aft_v4.h#L502-L595), [L937–1141](../native/iceman_aft_v4.h#L937-L1141), [L1162–1186](../native/iceman_aft_v4.h#L1162-L1186), [L1229–1255](../native/iceman_aft_v4.h#L1229-L1255), [L1352–1358](../native/iceman_aft_v4.h#L1352-L1358) and [L1441–1475](../native/iceman_aft_v4.h#L1441-L1475). Let $X$ have full column rank $P$ including an intercept. It describes the nuisance covariates. The tested scalar $b$ multiplies a separate exposure $y$. Assume positive scales, fixed patient-specific curves, a common selected family, invariant inclusion decisions, unique corresponding optima, positive definite nuisance curvature and positive profile information. Use a regular interior profile with four continuous derivatives. Hold the exposure orientation fixed.

Model the exposure as $N(X_i\eta,\tau^2)$ and the log-time location as $X_i\xi+b y$. For log time $t$, scale $\sigma=e^s$ and event indicator $e$, put $z=(t-X_i\xi-b y)/\sigma$. The Weibull log-time contribution is $e(z-s)-\exp z$. The log-normal contribution is $\log\phi(z)-s$ at an event and $\log\bar\Phi(z)$ otherwise. For a missing exposure integrate the likelihood contribution against its Gaussian density times the non-detection probability. For measured exposure the detection factor is constant in the fitted parameters. With complete exposure the exposure-only likelihood can be omitted.

Let $s_0$ be the null time fit and $H_0$ its negative Hessian in time coefficients and log scale. With $d_{\rm obs}$ measured events, the anchor subtracts $\lambda(s-s_0)^2/2$ with $\lambda=10/[d_{\rm obs}(H_0^{-1})_{ss}]$. Write $L$ for this anchored log likelihood, $\nu$ for all nuisance parameters, $\ell(b)=L(\nu(b),b)$ for its profile and $H=-\nabla^2 L$. Define
$$
 t_b=\binom{-H_{\nu\nu}^{-1}H_{\nu b}}{1},\quad
 I=t_b^\top H t_b,\quad L_F=\ell+\tfrac12\log I,\quad
 r_F=\operatorname{sign}(\widehat b)\sqrt{\max(0,2[L_F(\widehat b)-L_F(0)])}.
$$
This one-dimensional penalty omits the nuisance determinant of a full multiparameter adjustment.

At a log-normal event, put $r=e^{-s}$. Direct differentiation of $-s-z^2/2$ gives the observed location and log-scale block
$$
 H_i=\begin{pmatrix}r^2&2rz\\2rz&2z^2\end{pmatrix},
 \qquad\det H_i=-2r^2 z^2<0\quad(z\ne0).
$$
Indefiniteness of a row permits failure of the sum. The [separation fixture](verify_proofs.py) uses an intercept, 20 events with log times $0.25\sin(1.7i)$ and 30 survivors with log times $2+0.2\cos i$. Exposure is $-1$ on events and $1$ on survivors. At the fitted null the observed Schur complement is $-10.355453\ldots$ for the log-normal case. The direct solver needs the base log penalty at zero and returns `AF_INFORMATION` (6). Switching sign, adding $0.1\sin i$ before sign reversal and testing both families gives eight paired direct checks. The candidate fits all eight. The public 40-event cohort guard still excludes this fixture.

### (b) The global working expected-Fisher penalty

[`af_block`, `af_latent_block`, `af_fisher` and the profile solver](../native/iceman_aft_v4.h). For the remainder of (b) and (c) let $L$ denote the **likelihood** including the anchor, $a_0=\lambda>0$, $c_0=s_0$, and let $\theta$ denote time coefficients. Keep finite records with at least one measured event, full active measured rank $\operatorname{rank}[X_o,y_o]=P+1$ and finite log times. If a verified event-free direction has been removed, work throughout on the remaining time subspace. In joint mode require $m>1$ measured exposures, full rank for their Gaussian regression and strictly positive residual sum of squares. Write its coefficient and standard deviation as $\lambda_y,\tau$. Assume a fixed non-detection function in $[0,1]$ with positive marginal likelihood on missing records. All scales are positive.

In `v0.1.0` (from Dev Wave 7), ICEMAN keeps the observed likelihood equations and changes the penalty matrix. Use the event blocks
$$
 F_{\mathrm{LN}}=\begin{pmatrix}r^2&0\\0&2\end{pmatrix},\qquad
 F_{\mathrm W}=\begin{pmatrix}r^2&r c\\r c&\pi^2/6+c^2\end{pmatrix},
 \qquad c=1-\gamma_E ,
$$
where $\gamma_E$ is Euler's constant. For a normal event take expectations in (a) under a standard normal residual. For a Weibull event $W=e^z$ has unit exponential law. Its observed entries are $r^2 W$, $r(W-1+Wz)$ and $z(W-1+Wz)$. Differentiating $E W^a=\Gamma(1+a)$ gives $E[Wz]=c$, $E[z(W-1)]=1$ and $E[Wz^2]=\pi^2/6-1+c^2$. For instance the log Gamma derivatives at 1 are $-\gamma_E$ and $\sum_{j\ge1}j^{-2}=\pi^2/6$ by log differentiation of the Euler product, and $\Gamma(x+1)=x\Gamma(x)$ gives the values at 2. The determinants are $2r^2$ and $r^2\pi^2/6$.

For a right-censored survivor use $k(z)(r,z)^\top(r,z)$, where $k(z)=\lambda_{\mathrm{Mills}}(z)(\lambda_{\mathrm{Mills}}(z)-z)$ for log-normal and $e^z$ for Weibull. This rank-one Gauss–Newton block omits derivatives of the residual Jacobian in the penalty. Lift a time direction $(v,h,b')$ to $(x_i^\top v+y_i b',h)$ in each block. For a missing exposure average the lifted block over its conditional density proportional to Gaussian exposure density times non-detection probability times time likelihood. Add $a_0$ on log scale. The orthogonal complete Gaussian exposure information cancels from the slope Schur complement. Its parameters still affect the conditional weights. This defines a working Jeffreys-type adjustment. It does not specify a censoring-time law or equal observed-data Fisher information in general.

**Positivity.** Every contribution is positive semidefinite. Zero total quadratic form forces $h=0$ by the anchor. On each measured row the remaining coefficient of $(x_i^\top v+y_i b')^2$ is strictly positive, even for finite survivor residuals by Theorem 2. Full active rank forces $(v,b')=0$. Thus the time matrix $F$ is positive definite and
$$
 I(\beta)=F_{\beta\beta}-F_{\beta\nu}F_{\nu\nu}^{-1}F_{\nu\beta}
 =\min_{v,h}(v,h,1)^\top F(v,h,1)>0 .
$$
This follows by completing the nuisance square. It holds for every real $\beta$ at finite nuisance values and is unchanged by subtracting a nuisance combination from the slope column. A positive quadrature average preserves the sign when evaluated without degeneracy.

### (c) Tail coercivity with continuous integrals

Write $t_i$ for log time as in (a) and let $d$ count active events. Factor each time likelihood as $r^{e_i} f_i(z)$ with $f_i$ a standard density or survivor. Write $k_i=1$ on events and use the survivor $k$ above otherwise. Both $f_i$ and $k_i f_i$ are bounded. For normal survivors use $0<k<1$. For Weibull survivors use boundedness of $e^z e^{-e^z}$. Denote by $p_i$ the normalised row factor $f_i$ on measured rows, or its integral against the Gaussian density times non-detection on missing rows.

Because $I\le F_{\beta\beta}$, each measured summand is bounded using $p_i^2 r^2 k_i y_i^2$. On a missing row the product $p_i^2$ cancels the posterior denominator once, leaving
$$
 p_i r^2 \int y^2 k_i(z) f_i(z)\Pr(R_i=0\mid y)
                  \phi_\tau(y-x_i^\top\lambda_y)\,dy
 \le C p_i r^2(1+\|\lambda_y\|^2+\tau^2),
$$
where $\phi_\tau$ denotes the centred Gaussian density of standard deviation $\tau$. Thus **one factor of every $p_i$ can be retained** in the bound. Multiplying the remaining rows, the anchor and measured exposure likelihood gives
$$
 \begin{aligned}
 L^2 I &\le C r^{2d+2}e^{-a_0(s-c_0)^2}
 \tau^{-2m}e^{-\|y_o-X_o\lambda_y\|^2/\tau^2}\\
 &\qquad{}\times(1+\|\lambda_y\|^2+\tau^2)\prod_i p_i .
 \end{aligned}
$$
Omit the exposure factors for complete data. The factor $r^{2d+2}e^{-a_0(s-c_0)^2}$ vanishes at both extremes of $s$. The measured residual norm squared is at least $S_{\min}+c_1\|\lambda_y-\widehat\lambda_y\|^2$ for $S_{\min},c_1>0$ by least squares and rank. Maximising a quadratic times a Gaussian in $(\lambda_y-\widehat\lambda_y)/\tau$ leaves at most $C(1+\tau^2)\tau^{-2m}e^{-S_{\min}/\tau^2}$, vanishing at either scale boundary. At bounded positive scales the Gaussian dominates diverging coefficients.

Suppose on a sequence with $|\beta|\to\infty$ that $L^2 I$ stays above a positive constant. The bounds force both scales into compact positive intervals and the exposure coefficients into a bounded set. Every $p_i$ is bounded away from zero and $L$ is bounded above. A missing event is impossible on this sequence. Changing variables from $y$ to $z$ gives $p_i\le C/(r|\beta|\tau)$ since its standard density integrates to one.

Take a further subsequence. All measured event residuals are bounded. Each measured survivor residual either stays bounded or tends to $-\infty$, since its survivor probability stays positive. On the bounded rows $B$, $X_B(-\theta/\beta)\to y_B$ by the definition of $z$. Finite-dimensional column spaces are closed, so choose fixed $\gamma$ with $X_B\gamma=y_B$. Evaluate the Schur minimum at $(-\gamma,0,1)$. Every row in $B$ contributes zero. All remaining measured survivors have $k(z)\to0$.

For each missing survivor pass to a subsequence where $(t_i-x_i^\top\theta)/\beta$ has an extended-real limit and the sign of $\beta$ is fixed. Except possibly at the single limiting threshold, $z$ goes to one of the two infinities. In either case $k(z) f_i(z)\to0$. The numerator of its trial form is dominated by $C(1+y^2)e^{-c_2 y^2}$ for some $c_2>0$ by compactness of the exposure parameters. Dominated convergence and the positive lower bound on $p_i$ show that the trial form tends to zero. Consequently $I\to0$, a contradiction since $L$ is bounded above. This proves
$$
 \log L+\tfrac12\log I=\tfrac12\log(L^2I)\longrightarrow-\infty
 \qquad (|\beta|\to\infty).
$$
On a continuous finite profile a compact interval therefore contains a global maximiser by continuity. The argument imposes no exponential rate on an integrated survivor. It does not guarantee continuous nuisance selection, uniqueness, a successful local search, or absence of numerical underflow. $\square$

### (d) Calibration and scope

In a regular fixed-dimensional regime let $d_{\mathrm{obs}}\to\infty$ with measured fraction of events bounded away from zero and null scale information proportional to total events. Then $a_0=O_p(1)$. Suppose the ordinary profile has local expansion $hZ_n-h^2/2+o_p(1)$ in standard information units uniformly on compact $h$, $Z_n\Rightarrow N(0,1)$, and the penalised maximiser is tight in those units. Assume the log-scale displacement is $O_p(d_{\mathrm{obs}}^{-1/2})$ locally and $\log I$ has bounded-in-probability slope derivative there with slope increments of that order. The change in the anchor and log penalty is then $o_p(1)$. Maximising the local quadratic gives twice the penalised gain $Z_n^2+o_p(1)\Rightarrow\chi^2_1$. This first-order argument gives neither a finite-event exact $F$ law nor full multiparameter Firth bias removal.

**CE 5.1.** With half of $N$ records events and only 15 measured events as $N\to\infty$, null scale information of order $N$ gives $a_0\asymp N$. A fixed displacement of log scale now costs order $N$. Neither the bounded-anchor argument nor growing measured-event information applies. The effective-event check is separate.

**CE 5.2.** Two disjoint event-free categorical levels allow two independent increases in their time predictors without affecting any event. Their survivor probabilities approach one. Profiling a single supplied indicator removes at most one direction. A remaining escaping nuisance coefficient can prevent finite attainment at fixed slope. The public reference wrapper supplies no escape indicator. Full rank of $X_o$ alone also fails to rule out $y_o\in\operatorname{col}(X_o)$.

### Technical details for the reference certificates

#### Reciprocal corrections near zero

Let $r\ne0$, $u(r)=q_{\rm Rao}/r>0$, and $r^*=r+\log u(r)/r$. Then $r^*$ is bounded near zero if and only if $\log u=O(|r|)$, equivalently $u=1+O(|r|)$. It is $O(|r|)$ if and only if $u=1+O(r^2)$. If $u\to c\in(0,\infty)$ with $c\ne1$, then $r r^*\to\log c$, giving a simple reciprocal divergence in magnitude.

**Proof.** Multiply by $r$ to get $r r^*=r^2+\log u$. For the two boundedness statements, apply the mean value theorem to logarithm near one and exponential near zero. For the last limit use continuity at $c$. In particular $u=1+r$ gives $r^*\to1$, refuting the proposed necessity of a quadratic match for removability. For $u=|r|$ the divergence exceeds any constant times $1/|r|$. A non-positive ratio has no real logarithm. $\square$

**Archived failure.** `lane_c3_powered_aft/prepare.py` L5-38, `clinical.py` L2-13, `iceman_aft_v4.h` L1023-1030 and 1049-1065 in that pilot. The pancreatic ductal adenocarcinoma panel `PDAC2` is the second stratified outcome shuffle. Of 97 retained IDs, 71 had events. At row index 3160 there were 35 measured exposures and 28 measured events. `results/PDAC2.npz` and `clinical_calls.csv` L12 give
$$
 r=-0.09128740686421792,\quad q_{\rm Rao}=-0.746380336981842,\quad
 u=8.176158822125574,\quad r^*=-23.10894702561987 .
$$
The pilot standardised the penalised null score by the square root of its penalised curvature and used a separate small-root branch for $|r|<10^{-3}$. This observed ratio explains the amplification at that point. It does not establish a limit as $r\to0$, a different underlying score, or a clinical association. The release uses the direct signed root (`native/iceman_v4.c` [L232–271](../native/iceman_v4.c#L232-L271) and `native/iceman_aft_v4.h` [L1169–1186](../native/iceman_aft_v4.h#L1169-L1186)).

#### Nuisance recoding, patient order and the Dev Wave 6 tangent

Return to the notation in (a), with $I$ the reference observed Schur complement.

**Profile derivative lemma.** $I=-\ell''$. With $k=DH[t_b]t_b$ the first two information derivatives are
$$
 I'=t_b^\top k,\qquad
 I''=t_b^\top D^2H[t_b,t_b]t_b-3k_\nu^\top H_{\nu\nu}^{-1}k_\nu .
$$
**Proof.** Differentiate $L_\nu(\nu(b),b)=0$ to obtain $t_b$ and $(Ht_b)_\nu=0$. Differentiate the profile twice. The nuisance score term vanishes, giving $-\ell''=I$. The terms involving $t_b'$ in $I'$ vanish because its last component is zero. Differentiating the nuisance orthogonality gives $(t_b')_\nu=-H_{\nu\nu}^{-1}k_\nu$. Differentiate the resulting third derivative contraction. Symmetry makes the three tangent derivative terms equal, giving the displayed formula. Hence
$$
 L_F'=\ell'+I'/(2I),\qquad -L_F''=I-\tfrac12[I''/I-(I'/I)^2].
$$
The code estimates the directional Hessian derivatives at steps $\pm0.004/\sqrt I$ and applies a local nuisance correction. These are numerical approximations. $\square$

**Proof of invariance.** For $M\in{\rm GL}(P)$, replace $X$ by $XM$ and each of $\eta,\xi$ by its image under $M^{-1}$. This bijection leaves both predictors unchanged pointwise in $y$, hence also every integral and the unanchored time fit. Under this linear transformation the Hessian transforms by congruence. Inverting that congruence leaves the log-scale diagonal of $H_0^{-1}$ unchanged since scale is untouched. Thus both the anchor and the entire function $\ell(b)$ are unchanged. So are $I$, $L_F$, the optimum and the signed root. Simultaneous permutation of patients, exposures, curves, events and design rows simply reorders the sums. An event-free indicator used for a profile limit must also be carried along, with the same direction in the design space.

For the measured subset of size $m$, let $C_i$ be the negative second derivative in log scale of each null time contribution. Writing $u=-\partial_z\ell_i$, $k=\partial_z u$ for its shape part gives the log-scale score $zu-e$ and $C_i=z(u+zk)$ since $\partial_s z=-z$. For Weibull $(u,k)=(\exp z-e,\exp z)$, for normal events $(z,1)$ and for normal survivors $(\lambda(z),\lambda(z)(\lambda(z)-z))$. The last derivative follows by the quotient rule. Consequently
$$
 d_{\rm eff}=\max\{d_{\rm obs},\min(m,\tfrac12\sum_{\rm measured,active} C_i)\}
$$
and $d_{\rm eff}-P$ are unchanged. The implementation uses the approximate $F(1,d_{\rm eff}-P)$ reference distribution. The cohort-level check uses all rows instead. $\square$

**Implementation boundaries.** `native/iceman_aft_v4.h` [L686–754](../native/iceman_aft_v4.h#L686-L754), [L1213–1255](../native/iceman_aft_v4.h#L1213-L1255) and [L1372–1438](../native/iceman_aft_v4.h#L1372-L1438). Sorting, canonical projected axes and rounding to multiples of $2^{-40}$ improve numerical agreement. They cannot give exact invariance to every floating-point recoding. For $X=[1,x,z]$ with binary $x$, replace the second column by $1+2^{-46}x$. The map is invertible, but at 112 rows the residual length is below the $10^{-13}$ relative pivot threshold and C returns rank failure. Negating the tested exposure itself reverses the signed root for a complete fit. The verifier exercises both families on complete and incomplete synthetic data under a nuisance recoding, a permutation and their composition.

In `v0.1.0` (Dev Wave 7 onward) the working matrix also transforms by congruence. The variational formula in (b) gives invariance by a bijection of trial directions. Its $I$ generally differs from $-\ell''$. The solver differentiates the working log information along a nuisance path computed with the observed Hessian.

#### Analyticity and panelwise quadrature

`native/iceman_aft_v4.h` [L101–116](../native/iceman_aft_v4.h#L101-L116), [L177–199](../native/iceman_aft_v4.h#L177-L199), [L241–249](../native/iceman_aft_v4.h#L241-L249), [L284–373](../native/iceman_aft_v4.h#L284-L373), [L374–497](../native/iceman_aft_v4.h#L374-L497), [L529–545](../native/iceman_aft_v4.h#L529-L545), [L1287–1351](../native/iceman_aft_v4.h#L1287-L1351) and [L1489–1520](../native/iceman_aft_v4.h#L1489-L1520). The integration variable is a **standard normal exposure**, with a logistic detection curve. There is no inverse logistic or inverse probit coordinate transform in this code.

Let $u$ be standard normal, $y=\mu+\tau u$, $z=z_c-ku$ with $z_c=(t-X_i\xi-b\mu)/\sigma$, $k=b\tau/\sigma$, and let $A=a_d+b_d\mu$, $B=b_d\tau$. For detection ceiling $\pi_d$, the integral of interest is
$$
 \int_{\mathbb R} f(u)\,du,\qquad
 f(u)=\phi(u)\left[1-\pi_d+{\pi_d\over1+\exp(A+Bu)}\right]g(z_c-ku).
$$
For Weibull $g(z)=\exp[e(z-\log\sigma)-\exp z]$. For log-normal data $g(z)$ is $\phi(z)/\sigma$ or $\bar\Phi(z)$ according to event status. Exposure-only fitting takes $g=1$.

**Strip lemma.** A guaranteed open strip of analyticity has $|\Im u|<\pi/|B|$ if $B\ne0$. For constant detection the exact integrand is entire. A hypothetical probit detection factor would also be entire.

**Proof.** The complex normal density is entire and integrating its everywhere convergent power series gives an entire extension of $\Phi$. Exponentials and compositions of entire functions are entire. The only possible finite singularities here are the logistic poles $(-A+(2j+1)i\pi)/B$ for integer $j$. This argument concerns likelihoods before taking a logarithm. It implies no global bound on complex growth or on the logarithm near zeros. $\square$

For a log-normal event $u^2+(z_c-ku)^2=Q(u-kz_c/Q)^2+z_c^2/Q$, $Q=1+k^2$. The event density therefore factors into $\phi(z_c/\sqrt Q)/(\sigma\sqrt Q)$ and a dropout expectation under exposure mean $\mu+\tau k z_c/Q$ and standard deviation $\tau/\sqrt Q$. Apply the strip bound with this new standard deviation. For constant detection the log-normal survivor expectation is $\bar\Phi(z_c/\sqrt Q)$, by taking a linear combination of independent standard normals. This explains the analytic branch.

**Panel bound.** For a fixed panel $[m-d,m+d]$, $d>0$, use the $n$-node Gauss-Legendre rule $Q_n$ mapped from $[-1,1]$. Choose $\rho>1$ with
$$
 d(\rho-\rho^{-1})/2<\pi/|B|
$$
using infinite right side for $B=0$. Write $M_\rho$ for an upper bound on $|f|$ on the mapped Bernstein ellipse $u=m+d(w+w^{-1})/2$, $|w|=\rho$. Then
$$
 \left|\int_{m-d}^{m+d}f(u)\,du-Q_n(f)\right|
 \le {8d M_\rho\,\rho^{1-2n}\over\rho-1}.
$$

**Proof.** The ellipse and its interior lie inside the strip. The composed function has a Laurent expansion on an annulus containing $\rho^{-1}\le|w|\le\rho$. Invariance under $w\mapsto w^{-1}$ pairs coefficients of orders $\pm j$. The contour integral formula bounds the positive coefficient by $M_\rho\rho^{-j}$. On $|w|=1$ the paired powers are twice $\cos(j\theta)$, a polynomial of degree $j$ in $\cos\theta$ by the cosine recurrence. Truncation at $2n-1$ therefore has uniform error at most $2M_\rho\rho^{1-2n}/(\rho-1)$.

For completeness the degree-$n$ Legendre polynomial is orthogonal to lower degrees by $n$ integrations by parts in its derivative representation proportional to $(d/dx)^n(x^2-1)^n$. Boundary terms vanish. It must have $n$ distinct interior sign changes, since otherwise multiplication by the product of its interior sign-change factors would give a lower-degree test with nonzero integral. Divide any polynomial of degree at most $2n-1$ by it. The quotient term integrates to zero and vanishes at the nodes. The remainder is interpolated exactly. Integrating the cardinal polynomials gives the interpolatory weights. Applying exactness to their squares proves positivity, and the weights sum to two. Integral and quadrature thus each have norm two on the reference interval. Multiply the error by $4d$ to finish. $\square$

**Truncation and rounding.** The program starts the refined mesh with cuts $-12,-4,4,12$ and adds transition cuts, skipping zero-width contributions in the mathematical sum. For real $u$, the non-detection factor and survivors are at most one. On event rows the normal density is bounded by $1/(\sigma\sqrt{2\pi})$, and $\exp(z-\exp z)/\sigma$ by $1/(e_{\rm nat}\sigma)$ with $e_{\rm nat}=\exp(1)$, by differentiating in $z$. Thus with $K=1$ on non-event rows and $K=\max(1,1/\sigma)$ on events the discarded mass is at most
$$
 2K\bar\Phi(12)<2K\phi(12)/12.
$$
The bound follows by replacing one by $u/12$ on the upper tail. Add this to the panel bounds for the full integral. For the transformed event branch multiply the standard normal tail by the marginal event density. As a numerical example on $[-4,4]$ with $A=0,B=0.4,g=1,\pi_d=1$, choose $\rho=2$. The imaginary height is three and $0.4\cdot3<\pi/2$, so the logistic denominator has modulus at least one. $M_\rho=e^{9/2}/\sqrt{2\pi}$ suffices. The exact integral is $\Phi(4)-1/2$ by symmetry.

For any fixed finite mesh with fixed parameters this proves geometric convergence to the **truncated** integral. The difference of two rules is bounded by the sum of their errors. Conversely agreement is no error certificate by itself. A polynomial formed by squaring the product of all linear node factors of both rules vanishes at all nodes and has positive integral. Narrow strips, large complex Weibull values, underflow and tiny marginal probabilities also preclude an unconditional relative or log-error guarantee. For positive $a,b$, $|\log a-\log b|\le|a-b|/\min(a,b)$ by the mean value theorem.

The Dev Wave 6 reference uses a 15-node Gauss-Hermite pilot and selective 61-node refinement, with a 121-node comparison. The audit checks absolute integral differences plus an allowance of $3\cdot10^{-16}K$ and absolute sums of log differences against $10^{-10}$. Its allowance is an implementation choice. The analytic theorem does not certify that constant uniformly. The Weibull loop also skips $\exp z>800$ or non-finite values. The numerical certificates compare the native integrals against direct integration and check polynomial moments through degrees 121 and 241 for the two tables.

**Independent derivative check.** For a latent integrand $w(y)>0$ at fixed $y$, set $S=\nabla\log w$ and $H=-\nabla^2\log w$. On compact parameter neighbourhoods with positive scales, Gaussian tails dominate the polynomial factors from the exposure derivatives. The normal survivor derivatives are Gaussian densities times polynomials, and exponential powers from the Weibull derivatives are bounded on the right by the survival exponential and grow at most polynomially on the left after multiplication by the likelihood. Thus differentiation may pass through the integral. Normalising $w$ to mass one gives
$$
 \nabla\log\int w=E_w S,\qquad -\nabla^2\log\int w=E_w H-\operatorname{Cov}_w(S).
$$
Indeed $\nabla w=wS$ and $\nabla^2 w=w(SS^\top-H)$. The verifier uses these identities at fixed abundance to test all five native score components and the 15 distinct negative Hessian entries in both families, for events and censored times.

## Theorem 6. Physical TMT co-isolation and unsequenced background

### (a) Linear superposition and coupling

`native/iceman_isopure_v2.h` [L45–85](../native/iceman_isopure_v2.h#L45-L85) and [L239–309](../native/iceman_isopure_v2.h#L239-L309). Assume additive pre-log reporter current without saturation or coalescence. With known positive background $b_{ij}$, relative target $s_{gj}=2^{d_{gj}}$, and isolation covariate $u_{ij}\ge0$, put
$$
 q_{ij}=\min(0.88,\kappa u_{ij})\le q_{\max}<1,\qquad
 m_{ij}=(1-q_{ij})s_{gj}+q_{ij}b_{ij}.
$$
Differentiating $\log_2 m_{ij}$ in $d_{gj}$ gives $J_{ij}=(1-q_{ij})s_{gj}/m_{ij}>0$. At $q=1$ sensitivity vanishes. Log-scale averaging of the components does not implement this mixture.

For identification consider calibrated linear means at two distinct unsaturated $u$ within a protein and channel, common known background $b$ and calibrated precursor scales. The intercept of $m=s+\kappa u(b-s)$ gives $s$ and its slope divided by $b-s$ gives $\kappa$ when $s\ne b$. With fitted row offsets, require an injective profiled mean or an equivalent separation condition after removing those offsets. Spread and signal must coincide on informative rows. For a consistent loss minimiser require a growing informative panel and uniform convergence to a loss with a strictly positive gap outside every neighbourhood of the true coupling. Once the uniform error is below one third of that gap, every point outside the neighbourhood has empirical loss more than one third of the gap above the loss at the truth. The native screen favours at least two precursors and spread at least $0.05$ when enough proteins qualify. Its fixed grid of step $0.05$, improvement test and local interpolation need not realise this asymptotic minimiser.

**CE 6.1.** Under a global null with $s_{gj}=b_{ij}$ everywhere, $m_{ij}=b_{ij}$ for all $\kappa$. Any fit of the coupling has the same mean prediction. Zero is the default when the loss improvement test fails. Noisy fitted losses need not be flat.

### (b) The conditional Herfindahl floor

Let $\mathcal F_{\mathrm{MS1+ID}}$ contain the survey measurements and identified spectra, including the unknown species' current shares $w_{im}$ as fixed or measurable quantities. Suppose known background is measurable and the unsequenced reporter vectors have common conditional covariance $\Sigma_{\mathrm{bg}}\succ0$ on the channel contrast space $\mathbf1^\perp$, with zero conditional cross-covariances. Write $B_i$ for known background plus their weighted sum. For $M_i$ finite contributors and total unsequenced share $\theta_i>0$,
$$
 \operatorname{Cov}(B_i\mid\mathcal F_{\mathrm{MS1+ID}})
 =H_i^{\mathrm{unseq}}\Sigma_{\mathrm{bg}}\succ0,\qquad
 H_i^{\mathrm{unseq}}=\sum_m w_{im}^2\ge\theta_i^2/M_i
$$
on that space. For any predictor measurable in this information set the conditional error second moment equals this covariance plus the outer product of its conditional bias. Thus the best prediction still leaves the covariance. If only aggregate current is measured, conditioning further on the shares first gives an expected within-share covariance plus the covariance of the conditional means. A log-scale error floor follows by the delta method along contrasts with non-zero background sensitivity, with derivatives proportional to $1-J$ for log background.

To prove the covariance identity, relabel one scan's shares as currents in common units. For tandem mass tag (TMT) reporters let $M\ge1$, $f_u\ge0$, $F=\sum_{u=1}^M f_u>0$. Conditional on currents $f$, suppose the unknown ions' linear reporter vectors $R_u$ are independent with common covariance $\Omega_{\rm clean}$ and finite second moments. Conditional uncorrelatedness suffices. Then
$$
 \operatorname{Cov}\left(\sum_u f_uR_u\,\middle|\, f\right)
 =F^2 H\Omega_{\rm clean},\qquad H={\sum_u f_u^2\over F^2},
 \qquad {1\over M}\le H\le1.
$$

**Proof.** Centre each vector by its conditional mean. Distribute the outer product of the weighted sum and take conditional expectations. All terms with different ion indices vanish, leaving $\sum_u f_u^2\Omega_{\rm clean}$. The identity $\sum(f_u-F/M)^2\ge0$ gives the lower bound, with equality for equal fractions. The expansion $F^2=\sum f_u^2+2\sum_{u<v}f_uf_v$ gives the upper bound, with equality for one non-zero contributor. At $F=0$ the covariance is zero and $H$ can be assigned zero by convention. If every ion shares the same random reporter vector, the covariance becomes $F^2\Omega_{\rm clean}$ even with equal currents. Counting isotope peaks as independent ions can therefore understate variance. $\square$

**Source boundary.** The `v0.1.0` source tree contains no `iceman_tmt_raw_v4.h`. `iceman/tmt.py` [L49–60](../iceman/tmt.py#L49-L60) describes the release reporter roll-up and [`docs/METHODS_AND_BENCHMARKS.md`](METHODS_AND_BENCHMARKS.md#scope-falsified-hypotheses-and-physical-boundaries) records the pilot's retirement. In archive mode the verifier compiles the separate `lane_b2_tmt_unmix/iceman_tmt_raw_v4.h`, SHA-256 `a4db5924dd815312ace6078b840ec8c10efea80194ed5904fdcea85c5aa2b1a4`. L60-105 group bracketing survey peaks, accumulate unassigned current and squared current and compute $H$. L106-142 apply the covariance multiplier. A peak is the algorithm's proxy for an ion. The theorem needs the stated physical assumptions.

For a positive reporter vector $y$ of unit sum, count $n$, and no known neighbours, the pilot adds $(\operatorname{diag}y-yy^\top)/n$ to $F^2H\Omega_{\rm clean}$. This is the covariance of the mean of $n$ independent categorical unit vectors with probabilities $y$, since a unit vector's outer product is diagonal. Independent additive errors justify covariance addition. For positive output shares $o_i$ the log-base-two delta covariance divides entry $ij$ by $(\log 2)^2o_io_j$ from the two derivatives of the logarithm. The exact covariance statement above concerns the linear scale.

**CE 6.2.** At fixed total share $\theta>0$, $M$ independent equal shares have $H^{\mathrm{unseq}}=\theta^2/M\to0$. Compression in the mean persists at positive $q$. No strictly positive bound uniform in $M$ follows.

### (c) Why a variance correction cannot identify a directional mean

Let $c$ be an arm contrast and $m_u=E(R_u\mid f)$. An unmodelled residual $\sum f_uR_u$ adds $\sum f_uc^\top m_u$ to the conditional mean contrast. This follows from linearity. A non-zero sum persists under a change confined to the covariance of an unchanged estimator. A common additive bias $b$ across measurements also survives every fixed weighted average with weights summing to one, since $\sum w_i b=b$. Reweighting heterogeneous biases can change their average. There is no guarantee it removes them.

**Constructive ambiguity.** A null target $(0.5,0.5)$ of mass $0.8$ and unknown ninefold profile $(0.1,0.9)$ of mass $0.2$ give shares $(0.42,0.58)$. The second-minus-first contrast is $0.16$ and the log ratio is $\log_2(29/21)$. A target $(0.4,0.6)$ and a flat unknown $(0.5,0.5)$ at the same masses give exactly the same observed shares with a different true target effect. In both worlds the unknowns may be deterministic with zero covariance. No estimator using only these shares, masses and common covariance can return the correct target in both worlds. Additional measurements or assumptions on the missing profiles would be needed. For random shares the expected log ratio need not equal the log ratio of expectations.

## Theorem 7. Centred sufficient statistics and Chebyshev quadrature for large cohorts

**Setting.** `native/iceman_ice.c` [L157–176](../native/iceman_ice.c#L157-L176), [L2093–2128](../native/iceman_ice.c#L2093-L2128), [L3453–3491](../native/iceman_ice.c#L3453-L3491), [L3560–3596](../native/iceman_ice.c#L3560-L3596), [L14498–14676](../native/iceman_ice.c#L14498-L14676) and [L14736–14832](../native/iceman_ice.c#L14736-L14832). Consider $N$ active runs in $A$ arms with repeated design rows $x_a^\top\in\mathbb R^{1\times P}$ and means $\mu_a=x_a^\top b$. Write $O_a,M_a$ for the measured and missing sets and $n_a,m_a$ for their counts. Assume one precursor, unit ion weight, hard observations, zero technical covariance, no protein offset, soft ions or frailty, and common latent variance $v=\tau^2>0$. Then the measured estimate is $y_s$, its covariance block is $vI$, and no missing-ion term remains on a measured run. Exclude active ascertainment for the sandwich decompositions. Work with fixed detection slope $\beta$, floor and cell scale, with run intercepts $\alpha_s=\bar\alpha+\Delta t_s$, $|t_s|\le1$. Use separate groups for differing fixed parameter combinations. If $\Delta=0$, one evaluation per arm suffices.

### (a) Exact observed block

Store $(n_a,\bar y_a,S_{2c,a})$ with $S_{2c,a}=\sum_{O_a}(y_s-\bar y_a)^2$ in a centred pass. Omit empty arms from measured sums. Put
$$
 Q_a=S_{2c,a}+n_a(\bar y_a-\mu_a)^2,\quad
 w_a=e_P^\top Kx_a,\quad \kappa_a=x_a^\top Kx_a
$$
where $K$ is the accepted full inverse information for the sandwich. With $D$ as in Theorem 4,
$$
 \begin{aligned}
 \ell_{\mathrm{obs}}&=-\tfrac12\sum_a[n_a\log(2\pi v)+Q_a/v],\\
 \nabla\ell_{\mathrm{obs}}&=\sum_a n_a(\bar y_a-\mu_a)x_a/v,\\
 H_{\mathrm{obs}}&=\sum_a n_a x_ax_a^\top/v,\\
 M_{\mathrm{obs}}&=\sum_a Q_a x_ax_a^\top/v^2,\\
 S_{\mathrm{obs}}^{\mathrm{HC2}}&=\sum_a (w_a/v)^2 Q_a/D(\kappa_a/v).
 \end{aligned}
$$
Here $H$ denotes negative Hessian and $M$ the sum of score outer products.

**Proof.** Write $y_s-\mu_a=(y_s-\bar y_a)+(\bar y_a-\mu_a)$. Summing its square cancels the cross term. Substitution in the Gaussian log density and two differentiations give the first three formulas. The run score is $x_a(y_s-\mu_a)/v$. Its outer product and squared projected score have the same sum of squares, and leverage is constant within arm. This proves the last two formulas. After preparation the cost is $O(AP^2)$, or $O(A)$ for fixed $P$. There is zero algebraic error and no subtraction of large raw second moments. Ordinary rounding remains. In the verifier the raw expansion loses the entire residual sum $4.34375$ at a common offset $2^{30}$. $\square$

### (b) Analytic strips, convolution and interpolation error

Let $Y=\mu+\tau Z$ with $Z$ standard normal or a fixed positive quadrature rule of total mass one. Write $F=E p_{\mathrm{miss}}(\alpha,Y)$ and $h=\operatorname{Log}F$. For logistic detection take $p_{\mathrm{miss}}=1-\pi_c s(\alpha+\beta Y)$ with ceiling $0<\pi_c\le1$ and logistic function $s$. For probit take
$$
 p_{\mathrm{miss}}=p+(1-p)\Phi(-(\alpha+\beta Y)/d),
 \qquad d=\sqrt{1+\beta^2\sigma_{\mathrm{cell}}^2},\quad p=\pi_0\in(0,1).
$$
Here $p$ is the missingness floor. The reference missing-ion branch substitutes cell variance $10^{-4}$ when the supplied value is at most $10^{-12}$ or invalid. This convention is separate from observed technical variance.

**Logistic strip.** For real $u$ and $0<|v'|<\pi$ the imaginary part of $1-\pi_c s(u+iv')$ equals
$$
 -\frac{\pi_c e^{-u}\sin v'}{|1+e^{-u-iv'}|^2}.
$$
Its strict sign is independent of $u$. Positive averaging preserves that sign, while on the real axis $F>0$. On each closed narrower strip the denominator modulus is bounded below by a positive constant times $1+e^{-u}$, by squaring the modulus. This bounds the kernel and its derivatives and justifies analytic integration. Hence $F$ avoids the non-positive real axis and $h$ and its mean derivatives are analytic for $|\operatorname{Im}\alpha|<\pi$. A point mass gives a pole of $F$ at $\alpha=-\beta\mu+i\pi$, so this uniform width is sharp.

**Probit strip.** A sufficient half-width in the standardised argument is
$$
 \delta_{\mathrm{prob}}(p)=\min\left(1,
 \frac{\pi}{2\sqrt{1+2\max(0,\log((1-p)/p))}}\right).
$$
The maximum with zero has no effect for $p\le1/2$. To prove this, write $z=u+iv'$ with $0<|v'|\le\delta_{\mathrm{prob}}$ and $u_0=\pi/(2|v'|)$. The real part of $\Phi(-z)$ is
$$
 e^{(v')^2/2}\int_u^\infty\phi(t)\cos(tv')\,dt .
$$
This follows by integrating the entire density along the horizontal ray. For $u\ge u_0$ its absolute value is at most $e^{(v')^2/2}\bar\Phi(u_0)$. On $[-u_0,u_0]$ the derivative is non-positive so the same negative lower bound holds. For $u<-u_0$ use reflection about $1/2$. Since $u_0\ge\pi/2$,
$$
 e^{(v')^2/2}\bar\Phi(u_0)
 <\frac{\exp(((v')^2-u_0^2)/2)}{\sqrt{2\pi}u_0}
 <\frac p{1-p}.
$$
The last inequality follows from $u_0^2-(v')^2\ge 2\max(0,\log((1-p)/p))$. Thus the averaged kernel has positive real part for $|\operatorname{Im}\alpha|<d\delta_{\mathrm{prob}}(p)$. Gaussian derivatives times polynomials are bounded on narrower strips, justifying differentiation. This is an explicit guaranteed width. No maximality is assumed.

**Owen convolution for one missing ion.** For independent standard normals $U,Z$,
$$
 E\Phi(-(\alpha+\beta(\mu+\tau Z))/d)
 =\Pr(dU+\beta\tau Z\le-\alpha-\beta\mu)
 =\Phi(-(\alpha+\beta\mu)/d_*),\quad
 d_*=\sqrt{d^2+\beta^2\tau^2}.
$$
Thus one exact normal probability suffices for the continuous integral, with guaranteed strip $d_*\delta_{\mathrm{prob}}$. It need not equal a finite Gauss–Hermite sum. For either link let $F_i=\partial_\mu^i F$. In the same averaging measure, put $s=s(\alpha+\beta Y)$, $z=(\alpha+\beta Y)/d$ and $b_0=\beta/d$. Direct differentiation yields
$$
 \begin{aligned}
 F_1^{\mathrm{log}}&=-\pi_c\beta E[s(1-s)],&
 F_2^{\mathrm{log}}&=-\pi_c\beta^2 E[s(1-s)(1-2s)],\\
 F_1^{\mathrm{prob}}&=-(1-p)b_0 E\phi(z),&
 F_2^{\mathrm{prob}}&=(1-p)b_0^2 E[z\phi(z)],\\
 g&=\partial_\mu h=F_1/F,&
 h_c&=-\partial_{\mu\mu}h=g^2-F_2/F .
 \end{aligned}
$$
For the convolved probit formula use $d_*$ and $Y=\mu$ directly.

**Bernstein ellipse bound.** Let $\delta$ be a proved strip width in $\alpha$, $a=\delta/\Delta$ for $\Delta>0$, and $1<\rho_*<a+\sqrt{1+a^2}$. The ellipse $t=(w+w^{-1})/2$, $|w|=\rho_*$ has imaginary height $(\rho_*-\rho_*^{-1})/2<a$. For $f=h,g,h_c$ let $M_{\rho_*}$ bound $|f(\bar\alpha+\Delta t)|$ there. If $P_n$ interpolates at the $n+1$ first-kind roots, then
$$
 \|f-P_n f\|_\infty\le\frac{4 M_{\rho_*}}{\rho_*-1}\rho_*^{-n}.
$$
In particular the requested $\frac{4 M_{\rho_*}}{\rho_*-1}\rho_*^{-M}$ holds for **degree $M$**. For **$M$ nodes** the same bound holds for $1<\rho_*\le2$ within the strip by the sharper argument below. For arbitrary admissible $\rho_*$ use $n=M-1$.

**Proof.** On the annulus, symmetry pairs Laurent coefficients $c_{\pm j}=c_j$. The Chebyshev series has coefficients $2c_j$ for $j\ge1$ and $|c_j|\le M_{\rho_*}\rho_*^{-j}$ by the contour formula. At root angles $(2l+1)\pi/(2(n+1))$, folding frequencies modulo $2(n+1)$ aliases every higher $T_j$ to zero or a signed lower polynomial of norm at most one. Hence the error is bounded by $4M_{\rho_*}\sum_{j>n}\rho_*^{-j}$, as claimed. For $M$ roots, $T_M$ aliases to zero, so its error norm is just one. Orthogonality on the outer circle gives $\sum_{j\ge M}|c_j|^2\rho_*^{2j}\le M_{\rho_*}^2$. Cauchy–Schwarz therefore bounds the error by
$$
 2 M_{\rho_*}\rho_*^{-M}\sqrt{1+4/(\rho_*^2-1)}.
$$
For $1<\rho_*\le2$, $(\rho_*-1)^2+4(\rho_*-1)/(\rho_*+1)\le 1+4/3<4$, proving the stated refinement. For $f=T_M$ the $M$-node error is one, whereas substituting $\rho_*=5$ and $M_{\rho_*}=(5^M+5^{-M})/2$ in the unrestricted degree-$M$ expression gives less than one. Thus a node convention matters even for entire functions. Multiply a per-run bound by $m_a$ for a summed scalar error. $\square$

### (c) Exact contraction of the interpolants

Precompute $R=2M-1$ moments per arm,
$$
 c_{a,r}=\sum_{s\in M_a} T_r(t_s),\quad 0\le r<R .
$$
The recurrence $T_0=1,T_1=t,T_{r+1}=2tT_r-T_{r-1}$ gives a single $O(NR)$ pass. If active arm totals are cached, subtract measured moments when cheaper. For $L$ nodes let $\theta_l=(2l+1)\pi/(2L)$ and
$$
 \widehat f_{a,k}=\frac{2-\mathbf1_{\{k=0\}}}{L}
 \sum_{l=0}^{L-1} f(\bar\alpha+\Delta\cos\theta_l,\mu_a)\cos(k\theta_l),
 \qquad 0\le k<L .
$$
Cosine orthogonality gives the interpolant coefficients. For $L=M$ write $c_a^{(M)}$ for the first $M$ moments. Exchanging finite sums gives
$$
 \begin{aligned}
 \widehat\ell_{\mathrm{miss}}&=\sum_a \widehat h_a^\top c_a^{(M)},\\
 \nabla\widehat\ell_{\mathrm{miss}}&=\sum_a x_a\,\widehat g_a^\top c_a^{(M)},\\
 \widehat H_{\mathrm{miss}}&=\sum_a x_ax_a^\top\,\widehat h_{c,a}^\top c_a^{(M)} .
 \end{aligned}
$$
The nodes are parameter-independent, so these derivatives commute with interpolation. For squared scores, $T_jT_l=(T_{j+l}+T_{|j-l|})/2$ by cosine addition, giving the exact arm sum
$$
 \tfrac12\sum_{j,l<M}\widehat g_{a,j}\widehat g_{a,l}
 (c_{a,j+l}+c_{a,|j-l|}).
$$
Multiplication by $x_ax_a^\top$ gives that arm's score outer-product sum. If the score error is at most $\epsilon$, the error per square is at most $2\|g\|_\infty\epsilon+\epsilon^2$.

For varying leverage the HC2 denominator is generally non-polynomial. At a fixed accepted $K$ interpolate the **whole** function
$$
 \psi_a(\alpha)=\frac{w_a^2 g(\alpha,\mu_a)^2}{D(\kappa_a h_c(\alpha,\mu_a))}
$$
with $L=R$ nodes. The resulting missing HC2 sum is exactly $\sum_a\widehat\psi_a^\top c_a$. For constant denominator one may instead scale the squared-score identity. Exponential HC2 accuracy requires an analytic branch, with the active denominator non-zero on the chosen ellipse. Split intervals at clipping transitions or check the error directly. The product identity alone cannot remove a varying divisor.

The contractions cost $O(AM)$ and $O(A(2M-1))$ respectively for fixed design dimension after coefficients are available. Direct transforms and the displayed double sum are quadratic in order. For a linear contraction including node values, precompute the transpose cosine transform of each moment vector once and dot against new function evaluations. This costs $O(AM^2)$ once and $O(AMQ)$ per step with $Q$ quadrature nodes, or $O(AM)$ after exact convolution. The same construction applies to $R$ for HC2. The certificates use $M=16,R=31$ and test the summed quantities at a fixed parameter point. They give no uniform error bound for refitted optima, active ascertainment or arbitrary intercept ranges.

## Theorem 8. Broad biology, technical confounding and control-anchored cSVA

The target includes disease-associated modules as well as direct effects. With only the measured design, a shared residual direction can make that target unidentifiable. Informative controls identify the technical alignment under explicit separation assumptions. Diagnostics describe removed contrast energy or design overlap, neither of which identifies biological origin.

### (a) Distributional equivalence and the zero-leverage null paradox

Let $Y$ have samples in rows and proteins in columns. Write
$$
 \begin{aligned}
 Y&=X\beta^\top+U\Gamma^\top+B\Delta^\top+E,\\
 U&=XA_U+U_\perp,\qquad B=XA_B+B_\perp,\qquad
 X^\top[U_\perp,B_\perp]=0 .
 \end{aligned}
$$
Here $X$ has full column rank, $U$ is technical and $B$ biological. Protein $g$ has loading columns $\gamma_g,\delta_g$ given by transposing the corresponding rows of $\Gamma,\Delta$. For contrast $c$ let $a_U=A_U^\top c$, $a_B=A_B^\top c$,
$$
 \Theta_{\mathrm{bio}}=\beta+\Delta A_B^\top,\quad
 \theta_g^*=(\Theta_{\mathrm{bio}}c)_g,\qquad
 d_g^*=\theta_g^*+\gamma_g^\top a_U .
$$
Keep the error distribution and the conditional observation kernel $P(R\mid Y,X)$ fixed.

**Proof of non-identifiability.** Suppose $U_\perp u=B_\perp b\ne0$ and $a_U^\top u\ne0$. For any non-zero protein vector $\varphi$ replace
$$
 (\beta,\Gamma,\Delta)\mapsto
 (\beta-\varphi(A_Uu-A_B b)^\top,\ \Gamma+\varphi u^\top,\ \Delta-\varphi b^\top).
$$
The change in the mean is $(U_\perp u-B_\perp b)\varphi^\top=0$. Hence the law of $Y$ is identical and integrating the same observation kernel gives the same joint law of $(Y_{\mathrm{obs}},R)$ even under MNAR. The biological contrast changes by $-\varphi a_U^\top u$. Residual overlap alone need not change this particular contrast if the projection is zero. Even with disjoint spaces, unrestricted labels allow all columns of $[U,B]$ to be called technical, leaving the same mean and deleting $\Delta A_B^\top$ from the target. $\square$

**Zero-leverage null paradox.** Suppose a blind fit retains both residual spaces in known compatible coordinates. Take zero direct contrasts, no noise and full column rank of $L=[\Gamma,\Delta]$. Then $d^*=L(a_U^\top,a_B^\top)^\top$. Any positive-weight residual loss uniquely minimised at zero residual has this exact-fit solution, which is unique by rank. The non-module rows have $\delta_g=0$, hence contribute zero directional information $\sum w_g(v^\top\delta_g)^2$ along the module. At full subtraction the entire projected module disappears for every prevalence $\pi_{\mathrm{bio}}\in(0,1)$ compatible with rank. Replicating nulls cannot change the minimiser. With noisy fits the same limit requires consistent recovery of that solution and an open gate. Prevalence alone cannot guarantee factor retention, convergence of a redescending iteration, or a gate weight of one.

### (b) Control identification, rate and finite-panel variance

Let $\mathcal C$ contain $G_0$ prescribed negative controls with zero direct contrast and zero module loadings. Work conditional on a fixed or independently learned basis $Z$, with $X^\top Z=0$ and $Z^\top Z=(N-P)I$. Suppose $U_\perp=Z R_U^\top$ for invertible $R_U$. Put $\ell_g=R_U\gamma_g$ and $\alpha_*=R_U^{-\top}a_U$. For a technical-only fit require that the module residual does not enter the estimated technical loadings, for instance $Z^\top B_\perp=0$ in complete ordinary least squares. In weighted fits require the corresponding orthogonality in the fitting metric, including design protection. Otherwise a target's estimated loading can contain biology even with perfect controls.

For each fitted pair $(d_g,x_g)$ assume mean $(d_g^*,\ell_g)$ and covariance
$$
 C_g=\begin{pmatrix}s_g^2&c_g^\top\\c_g&D_g\end{pmatrix}.
$$
Use deterministic positive weights $w_g$ and define the errors-in-variables (EIV) system
$$
 A=\sum_{\mathcal C} w_g(x_g x_g^\top-D_g),\quad
 b=\sum_{\mathcal C} w_g(x_g d_g-c_g),\quad
 \widehat\alpha=A^{-1}b .
$$
Assume fixed dimension, bounded weights, uniformly bounded fourth moments of pairs, independent control errors, fixed covariance blocks and $\lambda_{\min}(G_0^{-1}\sum_{\mathcal C} w_g\ell_g\ell_g^\top)\ge c_*>0$. A corresponding concentration assumption suffices under dependence.

**Proof of rate.** On controls $d_g^*=\ell_g^\top\alpha_*$. Expanding products gives $EA=\sum w_g\ell_g\ell_g^\top$ and $E(b-A\alpha_*)=0$. Each entry of $A-EA$ and of $b-A\alpha_*$ has variance $O(G_0)$ by the fourth-moment assumption. Chebyshev's inequality in fixed dimension gives fluctuations $O_p(\sqrt{G_0})$. The minimum eigenvalue of $A$ therefore exceeds $G_0 c_*/2$ with probability tending to one by its Rayleigh quotient. It follows that
$$
 \widehat\alpha-\alpha_*=A^{-1}(b-A\alpha_*)=O_p(G_0^{-1/2}).
$$
A sandwich based on outer products of the individual centred estimating contributions has order $O_p(G_0^{-1})$ after multiplication on both sides by $A^{-1}$. If mean score errors per row are $O(N^{-1})$ and the same concentration and rank hold, add $O_p(N^{-1})$ to the rate. Such an error bound for a censored fit needs separate justification.

**Zero biological absorption.** In the population $d_g^*-\ell_g^\top\alpha_*=\theta_g^*$ exactly. At fixed upstream inputs changing a non-control protein cannot change a fit learned entirely on controls. For an independent target with unbiased fitted pair, full subtraction gives
$$
 E[d_g-x_g^\top\widehat\alpha]-\theta_g^*
 =-\ell_g^\top(E\widehat\alpha-\alpha_*).
$$
This vanishes exactly for unbiased alignment, including the fixed exact-loading linear case. If the only biological change adds a contrast to $d_g$ leaving $x_g$ unchanged, that change also passes through exactly for every fitted alignment. A random inverse Gram need not be unbiased. For three independent controls with $d_i=1$, $x_i=1\pm1/4$ equiprobably, $D_i=1/16$, $c_i=0$ and unit weights, enumeration gives $E\widehat\alpha=1.05238095\ldots$ for $\alpha_*=1$ despite a centred score. Thus the rate alone cannot prove exact finite-panel unbiasedness.

**Law of total variance.** For any finite $G_0$ assume independent target and alignment, finite second moments, fixed $\omega$, $E\widehat\alpha=\bar\alpha$ and $\operatorname{Cov}(\widehat\alpha)=V$. Set $a=(1,-\omega\bar\alpha^\top)^\top$ and $\widehat a=(1,-\omega\widehat\alpha^\top)^\top$. Conditional on alignment the variance of $\widehat\theta=d_g-\omega x_g^\top\widehat\alpha$ is $\widehat a^\top C_g\widehat a$, with mean $a^\top C_g a+\omega^2\operatorname{tr}(V D_g)$. The conditional mean has variance $\omega^2\ell_g^\top V\ell_g$. Adding gives
$$
 \operatorname{Var}(\widehat\theta)=a^\top C_g a+
 \omega^2[\ell_g^\top V\ell_g+\operatorname{tr}(V D_g)] .
$$
This also follows by reversing the conditioning in Theorem 3. For the pre-floor C99 plug-in form with true covariance inputs,
$$
 \begin{aligned}
 \widehat V_{\mathrm{plug}}&=\widehat a^\top C_g\widehat a+
 \omega^2[x_g^\top Vx_g+\operatorname{tr}(VD_g)],\\
 E\widehat V_{\mathrm{plug}}&=\operatorname{Var}(\widehat\theta)
       +2\omega^2\operatorname{tr}(V D_g)\ge\operatorname{Var}(\widehat\theta).
 \end{aligned}
$$
Indeed $E x_gx_g^\top=\ell_g\ell_g^\top+D_g$. The excess is non-negative by positive semidefiniteness and is generally strictly positive. Equality requires a vanishing trace contribution or zero gate. An integrable unbiased control-only estimate of $V$ independent of the target also suffices when $C_g$ is fixed. Estimated target covariance, shared factor learning or a data-dependent gate can break these expectations. $\square$

**Implementation.** [`ice_cs_anchor`, `ice_cs_risk`](../native/iceman_csva_v3.h) and [`c1_debias_masked`](../native/iceman_unified_v4.h). The anchored estimator uses $w_g=s_g^{-2}$, at least $k+2$ usable controls and a positive corrected Gram with smallest eigenvalue greater than $10^{-10}$ times the largest. `anchor_factors` also restricts factor learning to controls and requires at least 50 screened rows in the profile path. `anchor_align` learns factors jointly. Controls receive $p=1$. Differentiating $A\widehat\alpha=b$ at fixed weights and covariance gives
$$
 J_g=w_g A^{-1}[x_g,\ (d_g-x_g^\top\widehat\alpha)I-x_g\widehat\alpha^\top],
 \qquad \widehat V_\alpha=\sum_{\mathcal C}J_g C_g J_g^\top .
$$
This is a first-order delta estimate. The exact excess above describes the plug-in formula with correct covariance inputs. It provides no finite-sample coverage guarantee for this estimated $\widehat V_\alpha$.

### Corollary 8.1. Spectral separation with jointly extracted factors

In a fixed joint basis suppose the control loading space is the technical coordinate space and biology occupies its orthogonal complement. Assume $m$ usable controls, fixed dimension and
$$
 A=m\begin{pmatrix}S&0\\0&0\end{pmatrix}+E_m,\qquad
 c I\preceq S\preceq C I,\qquad \|E_m\|_{\mathrm{op}}=O_p(\sqrt m).
$$
The same scaling for a jointly estimated basis is an assumption on its error. It need not follow from disjoint protein labels.

**Proof.** Every unit Rayleigh quotient moves by at most $\|E_m\|_{\mathrm{op}}$. Applying the min-max characterisation on the technical and null spaces puts technical eigenvalues at order $m$ and all other eigenvalues at $O_p(\sqrt m)$. A threshold $\lambda_{\max}/\sqrt m$ has the noise order itself. A noise eigenvalue $2\sqrt m$ against leading eigenvalue $m$ passes it. The RUV threshold $\lambda_{\max}m^{-1/4}$ has order $m^{3/4}$, so with probability tending to one it retains exactly the technical rank. Truncated inversion annihilates the **discarded empirical directions** exactly.

If $(u,v)$ is a retained unit eigenvector, its lower block satisfies $\lambda v=[E_m\binom{u}{v}]_{\mathrm{lower}}$. Hence $\|v\|\le\|E_m\|_{\mathrm{op}}/\lambda=O_p(m^{-1/2})$. A bounded fitted alignment has biological projection of that order. Exact zero on the population biological axes additionally requires invariant blocks, for example zero cross-block noise. The matrix with diagonal $(m,2\sqrt m)$ and off-diagonal $\sqrt m/2$ shows the residual tilt. The pooled RUV branch of `ice_cs_adjust` uses this cutoff. The separate known-null solver `ice_cs_anchor` requires full rank and rejects a deficient empirical Gram matrix. $\square$

### (c) EIV energy and alignment diagnostics

Over $G_{\mathrm{ok}}$ usable rows let $\langle f\rangle=G_{\mathrm{ok}}^{-1}\sum_g w_g f_g$ for fixed weights. Unit weights measure squared contrast in physical units. Inverse-variance weights measure standardised squared contrast. With $b=\omega\widehat\alpha$ and $a_b=(1,-b^\top)^\top$, define **unclipped** moments
$$
 \begin{aligned}
 E_0&=\langle d_g^2-s_g^2\rangle,&
 E_1&=\langle(d_g-x_g^\top b)^2-a_b^\top C_g a_b\rangle,\\
 s&=\langle x_g d_g-c_g\rangle,&
 S&=\langle x_g x_g^\top-D_g\rangle .
 \end{aligned}
$$
Expanding both squares, including the cross covariance, gives
$$
 E_0-E_1=2b^\top s-b^\top S b .
$$
For $b=S^+s$ the identity $S^+SS^+=S^+$ gives $b^\top S b=b^\top s$ and therefore $E_0=E_1+b^\top S b$. This algebra survives a singular Gram. Interpretation as non-negative projected energy needs a positive semidefinite Gram. The identity is pointwise for fitted $b$. Consistency for a physical energy fraction additionally needs correct noise moments, concentration on the chosen rows, convergent alignment and a positive limiting denominator.

Take $D_0=\max(E_0,10^{-30})$. For $S=\sum_j\mu_j v_jv_j^\top$ define the proposed `R2_align`, per-component `R2_align_j` and root-mean-square `signal_attenuation_ratio` as
$$
 \begin{aligned}
 R^2_{\mathrm{align}}&=\operatorname{clip}_{[0,1]}
        ((2b^\top s-b^\top S b)/D_0),\\
 R^2_{\mathrm{align},j}&=
 \frac{2(v_j^\top b)(v_j^\top s)-\mu_j(v_j^\top b)^2}{D_0},\\
 \mathrm{SAR}&=1-\sqrt{1-R^2_{\mathrm{align}}}.
 \end{aligned}
$$
The per-component quantities sum to the raw ratio by orthogonality. They can be signed and depend on the basis within tied eigenspaces. Report low or non-positive $E_0$ as insufficient signal for interpretation. Only when $E_0\ge10^{-30}$ and $0\le E_1\le E_0$ does the last expression reduce directly to $1-\sqrt{E_1/E_0}$. This removes fitted measurement noise at fixed alignment, without the propagated control variance.

The implementation reports SAR with unit weights across testable targets, using a fixed fitted alignment. With retained factors, insufficient baseline energy gives NaN and the flag `insufficient_signal`. With no factors it returns zero. The component energy decomposition is a mathematical diagnostic only.

**The implemented overlap warning.** The profile fit measures overlap separately. Write $v=X(X^\top X)^{-1}c$, $q=v/\|v\|$, $d_\perp=N-P$ and $u_j=b_j/(\|v\|\sqrt{d_\perp})$. After conditioning on nuisance design directions, normalised aligned columns are $Z/\sqrt{d_\perp}+qu^\top$. Their Gram is $I+uu^\top$ and their inner products with $q$ are $u$. Projection gives
$$
 R^2_{X,j}=\frac{u_j^2}{1+u_j^2},\qquad
 R^2_{X,\mathrm{joint}}=u^\top(I+uu^\top)^{-1}u
 =\frac{\|u\|^2}{1+\|u\|^2}.
$$
The unified helper uses its actual design Gram. The `absorption_risk` flag means joint overlap at least $0.10$. The actual subtraction is $x_g^\top b$. Large overlap or removed energy can reflect either technical or biological variation by part (a).

## Proposition 9. The Pareto bound for marginal linear kinase contrasts

Consider $M$ active hosts of equal slope leverage $1/M$, a fixed baseline with zero influence correction and $1\le r<M$ responding hosts. Let $z_h$ be each host's slope contribution divided by its leverage. For a pure signal supported on $r$ hosts, the moderated cluster-robust (CR2) Wald statistic with finite prior degrees of freedom $d_0\ge0$ obeys
$$
 |t_j|\le\sqrt{\frac{r(M-1+d_0)}{M-r}} .
$$
For fixed bounded additive errors this is a limit superior as the common response magnitude tends to infinity, with fixed leverage, baseline and $d_0$.

**Proof.** The fitted slope is $\bar z$. The CR2 influence is $(z_h-\bar z)/(M\sqrt{1-1/M})$. Both the inverse trace-bound degrees of freedom in A6 and the exact slope geometry in A_EB give $M-1$. For the latter, the normalised score Gram is $(I-\mathbf1\mathbf1^\top/M)/(M-1)$ with squared Frobenius norm $1/(M-1)$. Thus for prior variance $T_j\ge0$,
$$
 U_j=\frac{\sum_h(z_h-\bar z)^2}{M(M-1)},\qquad
 \mathrm{SE}_j^2=\frac{(M-1)U_j+d_0 T_j}{M-1+d_0}.
$$
Cauchy–Schwarz on the supported hosts gives $M^2\bar z^2\le r\sum_h z_h^2$. Subtract $M\bar z^2$ from the lower bound on $\sum_h z_h^2$ and discard the non-negative prior term. This proves the ceiling for positive standard error. For equal responses $\Delta$ on those hosts, $\bar z=r\Delta/M$ and $\sum(z_h-\bar z)^2=r(M-r)\Delta^2/M$. With $T_j=o(\Delta^2)$ the ceiling is attained in the limit. Bounded background errors disappear after division by $|\Delta|$. The A6 variance uses $d_0=6$ even though its reference tail uses the unaugmented degrees of freedom. Estimation of the prior is held fixed in this comparison.

Conversely, using only a fixed homoskedastic null variance $\sigma_0^2/M$ gives $|Z|=|\Delta|/(\sigma_0\sqrt M)$ for one responding host, which diverges. A single aberrant host and a sparse true response can produce exactly the same marginal summary. Studentisation limits both. Dropping $U_j$ loses that protection. This comparison does not cover unequal leverage, growing baseline influence, or all possible kinase tests. It motivates holding marginal inference for post-v0.1.0 evaluation of a leave-one-host-out jackknife minimum and joint multi-kinase deconvolution. Neither proposal is validated here. $\square$

## Reproduction and scope

Run `python docs/verify_proofs.py` from the repository root with Python 3.10 or later, NumPy, pandas and a C99 compiler with OpenMP. The script blocks SciPy, uses four OpenMP threads and a single BLAS thread, and prints JSON to standard output. It uses temporary build directories and returns a non-zero status on failure. Every check is tagged by category (`compiled_c99` for checks invoking compiled local C99 code or `iceman.de`, `package_runtime` for shipped Python helper routines, source boundary, engine origin and the zero-SciPy guard, `numerical_lemma` for pure-NumPy/rational mathematical lemma, quadrature, bound and counterexample witnesses, and `archived_recount` when `ICEMAN_PROOF_ARCHIVE` is set). Set `ICEMAN_PROOF_ARCHIVE` to the research archive root containing `wave13_v2_build`, `wave17_v4` and `wave18_v41` to add the 42 archived patient, simulation, mixture and prototype checks. The output records file hashes. Without `ICEMAN_PROOF_ARCHIVE` the repository contains everything needed for all 336 standalone checks.

| Result | Compiled C99 | Runtime | Numerical lemma | Standalone total | With archive | Main comparison |
|---|---:|---:|---:|---:|---:|---|
| 1 | 24 | 7 | 38 | 69 | 69 | Population roots, masked shifts, bandwidth and shrinkage |
| 2 | 14 | 0 | 13 | 27 | 27 | Selection moments, native updates and link extrema |
| 3 | 34 | 0 | 13 | 47 | 54 | Dense whitening, alignment, damping and fallback |
| 4 | 28 | 0 | 3 | 31 | 31 | Information, missing scores and paired floor branches |
| 5 | 86 | 0 | 14 | 100 | 105 | Event determinants, separation, integral derivatives and profile invariance |
| 6 | 0 | 1 | 7 | 8 | 30 | Background covariance, unmixing and null invariance |
| 7 | 0 | 0 | 19 | 19 | 19 | Direct sums, convolution, interpolation, HC2 and the alias index |
| 8 | 1 | 0 | 18 | 19 | 19 | Equivalent means, control recovery, variance, spectral separation and energy |
| 9 | 0 | 0 | 16 | 16 | 24 | Equal-leverage bound and archived host contrasts |
| **Passed** | **187** | **8** | **141** | **336/336** | **378/378** | **100.0% in both runs** |

Archived recounts cover paired simulation panels, discovery sample identifiers and protein filters, a stratified survival shuffle and reporter mixture call sets. They check reproducibility of those archived calculations. No new cohort was fitted here. Equality budgets are recorded per check. The new parity checks use absolute errors. The 50,000-run test uses 30,000 missing runs, two arms, intercepts in $[-1.5,-1.1]$, extended-precision moment accumulation and a binary64 normal distribution function. These finite computations do not establish universal accuracy, calibration, clinical utility or a release decision.

