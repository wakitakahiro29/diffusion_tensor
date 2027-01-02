# v5 — Roughness versus independent diffusion factors

Date: 2027-01-02. Exploratory model selection, not predictive validation. Same SPX fitted SSVI dataset, fixed log-forward moneyness coordinates, ATM Gaussian/short-maturity exponential metric, maturities and train/holdout split as v1–v4.

## Model and snapshot protocol

Under Q, independently driven forward variance:
```math
d\xi_t(T)/\xi_t(T)=\sum_{a=1}^2 K_a(T-t)\,dW_t^a.
```
The two variance Brownian motions are independent; the spot Brownian motion has correlations rho*cos(angle) and rho*sin(angle) to them, and an independent component of size sqrt(1-rho^2). The exponential model uses K_a(u)=omega_a exp(-k_a u). The hybrid uses K_1(u)=eta sqrt(2H) u^(H-1/2), K_2 exponential. It is a rough-plus-smooth *two-independent-shock* specification, not an assertion that all two-factor rough Bergomi model definitions coincide.

Match the earlier one-dimensional snapshot profiling to avoid introducing extra latent-state fitting degrees of freedom. Let theta=sigma^2, x=log(v/theta), w_a(u)=exp(-k_a u) for exponential and w_1(u)=(1+u/delta)^(H-1/2) for rough. The conditional forward curve is
```math
\xi_t(t+u)=\theta\exp\left(x[\beta w_1(u)+(1-\beta)w_2(u)]+c_1(u)+c_2(u)\right),
```
where c_a(u)=omega_a^2/(4k_a) [w_a(u)-w_a(u)^2] for exponential and zero for rough. Profile x from each date's observed surface by weighted least squares. This is only a family of conditional snapshots, not a closed state manifold and not a historical reconstruction. We differentiate the full conditional IV functional G under independent forward-curve perturbations K_a, not the derivative of the scalar snapshot profile:
```math
B_t^{ia}=\sqrt{g_i}\,D_{K_a}G^i[\xi_t],\qquad A^{ij}_t=\sum_a B_t^{ia}B_t^{ja}.
```
At fixed (k,tau), the normalized option is priced by conditional MC: simulate the two independent variance processes using exact OU increments and rough hybrid/FFT (exact first-cell Gaussian plus Brownian projection for older lags), condition out the independent spot Brownian component; normalize sampled conditional forward to its sample mean as in v3/v4. Instantaneous shock gradients are analytic pathwise price derivatives divided by BS vega. Central-bump relative L2 errors at illustrative parameters with 1e-4 perturbations: 4.65e-6, 7.25e-6 for exponential, 4.50e-6, 7.86e-6 for hybrid. The PSD tensor construction is exact for the numerical loading approximation.

## Calibration and holdout

2012–2018 train; 2019, 2020 holdout. Static fit minimizes weighted IV squared error (sample every fifth training date); joint2 fit adds a two-mode covariance score with weight 0.7. Fixed parameter bounds and starts are in code. Approximate bounded Powell and coordinate search (256/512 QMC draws); final independent scramble 2,048 paths, 1.25-day steps for both 2F models. Alternative independent scramble, 2.5-day steps: 2019 Mode 2 projected amplitude ratio moves by up to ~0.112, Mode 1 by less than .02. Prior 1F static results use their original resolution (Bergomi 2.5d, rough 1.25d). New 1F joint2 alternatives are separately optimized with the same score.

For each date use 100 nearest *training* surfaces (exclude +/-10 sessions) to estimate local covariance eigenvectors E=(e1,e2), eigenvalues L=(lambda1,lambda2); kernel weights and elapsed-day normalization as v3/v4. Let z=E^T DeltaX, P=Delta t E^T A E, C=P+0.03 Delta t diag(L). Minimize mean log(det C)+z^T C^-1 z (lower is better; dimensionful additive constant cancels); the fixed 3% train-local ridge is a modeling/evaluation choice, not an estimated measurement-noise covariance. The same objective and ridge are used across candidates. Also report projected amplitude ratios, the annual aggregate eigenmode shares/cosines and static IV RMSE. The local 2D score does not test the entire 45-dimensional covariance tensor. An aggregate rank-1 model can show nonzero Mode 2 from variation in its direction across dates.

## Results

### Static calibration

| Model | 2019 Mode 1 ratio | 2020 Mode 1 ratio | 2019 aggregate Mode 2 share | 2020 aggregate Mode 2 share | 2019–20 2D score |
|---|---:|---:|---:|---:|---:|
| Market | 1.000 | 1.000 | 2.179% | .461% | — |
| Bergomi 1F | 1.863 | 1.047 | .105% | .042% | 25.306 |
| Rough 1F | 1.451 | .858 | .121% | .101% | 23.869 |
| Bergomi 2F | 1.829 | 1.069 | .996% | .377% | 8.982 |
| Rough+exp 2F | 1.760 | 1.053 | .278% | .101% | 16.095 |

Exponential 2F improves Mode 2 share substantially, but 2019 Mode 2 weighted cosine is only .310 (hybrid .589). In 2020 cosines are .874 and .904, respectively. Median instantaneous mode2 shares (2019) 1.014% exp and .222% hybrid. The rough-plus-exponential static fit selects k2=2.84, yielding less separation between its kernel directions than the exponential 2F model. Rough 1F remains better on 2019 Mode 1 amplitude than either two-factor static fit.

### Joint2 calibration (separately optimized, 2012–18 only)

| Model | 2019–20 score | 2019 Mode 2 share | 2020 Mode 2 share | 2019–20 static IV RMSE (pp) |
|---|---:|---:|---:|---:|
| Bergomi 1F | 32.584 | .103% | .084% | .943 |
| Rough 1F | 29.428 | .170% | .318% | 1.160 |
| Bergomi 2F | -.511 | 4.236% | 2.843% | .996 |
| Rough+exp 2F | 3.239 | .810% | .698% | 1.212 |

Both 2F joint candidates improve the score markedly, but exp 2F overshoots aggregate Mode 2 amplitude, especially 2020. The 2019 Mode 2 cosine remains .340 for exp 2F. Its calibrated fast/slow k=11.62/.288 imply half-lives ~22/~877 days. Its fast vol-of-vol and rho parameters hit search bounds, as do hybrid joint long-run vol and rho. The joint objective can exploit overdispersion on the second direction; score is not synonymous with matching the annual eigenmode amplitude. Geometry-weighted annual leading directions remain close (cosines >.995 for 2F).

### Stability

For static fits the 2D score change versus matched 1F (lower better), pooled holdout:
- Exp 2F − exp 1F = -16.323, descriptive paired circular 20-session block bootstrap 95% interval [-25.507,-7.669].
- Hybrid 2F − rough 1F = -7.775 [-13.476,-2.880].
- Hybrid 2F − exp 2F = +7.112 [3.271,12.290].
- Joint2 hybrid − exp 2F = +3.750 [1.304,7.546].
These are descriptive intervals, not formal hypothesis tests. With common ridge varied from 1% to 30% (fixed fitted parameters), exp 2F joint2 remains best among tested candidates. Score gaps compress with larger floor. At 30%, the static comparisons become close and the hybrid static score no longer improves over rough 1F. No claim that exponential kernels are universally superior: one restricted snapshot family, approximate parameter search, no tuning/validation on raw intraday quotes, daily increments mix drift and measurement errors, and training/local selection and proxies are not direct observations of instantaneous covariance. Different kernel/state families could change the rankings.

## Visualizations

![Mode 1 loading surfaces](Bergomi_2F_mode1_surface.png)

![Mode 2 loading surfaces](Bergomi_2F_mode2_surface.png)

Loading = sqrt(annual aggregate eigenvalue) times eigenvector, divided by sqrt(weight), in IV percentage points/sqrt(year); model sign aligned to market. The visually larger differences in far-maturity regions are downweighted by the chosen geometry.

## Reproduce

From research/spx, with existing data/dependencies:
```bash
python bergomi_2f_fit.py
python bergomi_1f_joint2.py
python bergomi_2f_plots.py
python bergomi_2f_sensitivity.py
```
JSON order: (k1 or H, sigma, omega1 or eta, rho, k2, omega2, angle, beta [, logdelta]). Units annualized. See logs, holdout, daily, modes, bootstrap and ridge sensitivity CSV. The 504-session combined 2019–20 sample includes the year-boundary transition; annual subsets contain 251 and 252 sessions.

Next: diagnose why empirical Mode 2 has an asymmetrical short-maturity skew loading versus the model's mainly maturity-tilt direction; test under alternative observable forward-curve profiling and independent skew/spot shock structures before making model selection claims.
