# SPX Mode 1 — Rough Bergomi (v4)
2027-01-02 / exploratory research

## Motivation
Exponential Bergomi's state-dependent loading helped model the 2020 volatility regime but overestimated calm-regime dynamics. Here the full rough Bergomi power-law kernel is used to price options and compute the observable instantaneous IV diffusion direction. The snapshot reconstruction is deliberately restricted to one scalar profiled state (same dimension as v3), not an inferred latent history.

## Model and methodology
For fixed T>t, forward variance satisfies
$$
d\xi_t(T)=\xi_t(T)\eta\sqrt{2H}(T-t)^{H-1/2}dW_t,\quad 0<H<1/2.
$$
Source: Bayer, Friz, Gatheral, Pricing under rough volatility (2016), https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2554754 . Given the current forward curve, future variance at t+s is its conditional initial value multiplied by the Wick exponential of the Riemann–Liouville Gaussian innovation with the above power-law kernel. Equity return uses rho correlation with the variance Brownian, plus independent Brownian. At fixed log-forward moneyness the homogeneous model IV surface depends on the forward variance curve and fixed model parameters; its instantaneous diffusion has one Brownian loading even though the state is infinite-dimensional. Spot variance itself need not be a semimartingale.

To avoid using hidden historical state predictors, profile the daily observed surface onto a one-dimensional family
$$
\xi_t(t+s)=\theta\exp[x_t(1+s/\delta)^{H-1/2}],\qquad
x_t=\log(v_t/\theta).
$$
Here the snapshot parameter v_t is selected by weighted least squares in the common IV geometry. This family is only a daily curve reconstruction, NOT an invariant one-dimensional state manifold of the rough model. It is not the entire space of possible rBergomi forward curves. The five global parameters (H, sqrt(theta), eta, rho, log(delta)) are trained on 2012–18 only. No time-series recursion or inference of the physical drift is used. The conditional Q evolution is the actual power-law Volterra model, not a finite exponential-factor approximation.

The derivative of the conditional IV price functional along the rough shock is calculated by perturbing the log initial forward curve by epsilon eta sqrt(2H)s^(H-1/2); discretization uses cell-average kernel to handle s=0 singularity. Differentiate conditional Black–Scholes price and divide by Black–Scholes vega. Weighted loading B=sqrt(G) times this derivative (in IV pp/sqrt(year)); diffusion tensor B B^T. Central difference with shock=±1e-5 at (H=.10,sqrt(theta)=.23,eta=1.9,rho=-.75,delta=.04) gives relative L2 derivative error 4.90e-5 using 512 Sobol paths and 2.5-day step.

Conditional Monte Carlo integrates out independent spot Brownian; use exact first-cell stochastic kernel integral jointly with Brownian increment, coarser cells use conditional projection on Brownian increments via FFT convolution. Lognormal correction uses actual approximate Gaussian variance, preserving the forward variance mean. Integrated variance/stochastic integral use left endpoints, finite-sample conditional forward normalization. Train with 256-path 5-day grid and bounded Powell, refine with 512-path 2.5-day grid; re-evaluate with independent scrambled Sobol 2048 paths, 1.25-day step; numerical sensitivity 2048 paths, different scramble, 2.5-day step. Profiling grid 101 log-spaced v in [.00005,3] at final evaluation. No proof of global optimum.

Same SSVI data, train/holdout split, geometry, local training direction, and QLIKE as v2/v3. Annual 3D surface is sqrt(lambda_1) G^(-1/2) e_1 from aggregate covariance, sign aligned with positive level. It is not instantaneous rank.

## Results
| Model | 2019 projected amplitude ratio | 2020 ratio | 2019 IV RMSE (pp) | 2020 IV RMSE (pp) | QLIKE delta vs Heston static 2019 | 2020 |
|---|---:|---:|---:|---:|---:|---:|
| Heston static | 1.967 | .690 | .713 | 1.704 | 0 | 0 |
| Bergomi static | 1.863 | 1.047 | .668 | 1.142 | -.098 | -.717 |
| Rough Bergomi static | 1.451 | .858 | .855 | 1.308 | -.409 | -.818 |
| Bergomi joint | 1.585 | .918 | .722 | 1.396 | -.313 | -.796 |
| Rough Bergomi joint | 1.309 | .798 | .940 | 1.326 | -.506 | -.819 |

Static fit: H=.15055, sqrt(theta)=.34157, eta=1.72521, rho=-.93997, delta=exp(-3.20039) yr. Joint fit (same weight 2 as v3): H=.13479, sqrt(theta)=.32114, eta=1.60387, rho=-.97 (bound), delta=exp(-3.44513) yr. Rough static is better than normal Bergomi in calm regime, but still overestimates amplitude there; it underestimates crisis fluctuations. Annual direction cosines of rough static .99762/.99937 (2019/2020). Under 2.5-day independent numerical check, static ratios 1.458/.8583 and joint 1.319/.7992. IV RMSE shifts more than amplitudes; interpret static error comparisons cautiously. Training IV weighted RMSE rough static .594, ordinary Bergomi .754, Heston .650. Estimated H is only a profiled calibration of this restricted snapshot family, not a statistical high-frequency roughness estimate.

Paired daily QLIKE rough static minus Bergomi static: 2019 -.310, 2020 -.101, combined -.206. 20-session circular block bootstrap (2000 draws) descriptive percentile intervals [-.389,-.206], [-.311,.174], [-.331,-.037]. The CI is conditional on frozen calibrations and empirical directions; it does not capture training/quote uncertainty or adjust for model exploration. 2020 interval crosses zero. No general superiority claim.

![Mode 1 loading surfaces](Rough_Bergomi_mode1_surface.png)

The local instantaneous rank is one (in fixed forward-moneyness coordinates); averaging different states can produce higher aggregate rank. 2019 rough static aggregate mode2 share ~.121%, observation ~2.179%; roughness alone has not reproduced this second-mode energy. Market drift, jumps, daily sampling and fitted-surface quote noise remain confounders. Data is fitted market proxy, not direct quotes; no P/Q drift inference.

## Reproduction
Run after v3 inputs and outputs:
```bash
python rough_bergomi_fit.py
python rough_bergomi_modes.py
python rough_bergomi_bootstrap.py
```
Params, daily predictions, holdout metrics, regime bins, mode surfaces, bootstrap summary, and raw calibration log are included. Same requirements.txt.
