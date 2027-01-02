# SPX volatility surface diffusion tensor — research log

## Research question

Can the **observable quadratic covariation structure** of implied-volatility surfaces distinguish stochastic-volatility models independently of their drift? The objective is exploratory model selection and education, not a test of predictive accuracy under the physical measure or a trading strategy.

Let $\sigma_t(k,\tau)$ be the implied volatility at fixed log-forward moneyness and residual maturity. On a common grid, define $X_t^i=\sqrt{g_i}\,\sigma_t^i$, with positive geometry weights $g_i$ concentrated near ATM and short maturities. For continuous diffusion,

$$
dX_t^i=\mu_t^i\,dt+B_t^{ia}\,dW_t^a,\qquad
A_t^{ij}=\frac{d[X^i,X^j]_t}{dt}=B_t^{ia}B_t^{ja}.
$$

Under an equivalent Girsanov transform, the pathwise quadratic covariation and its density (where it exists) are invariant. The same is not generally true of conditional or unconditional averages under different probability measures. Daily increments give a finite-step, noisy proxy.

## Research history

| Date | Experiment | Main finding | Record |
| --- | --- | --- | --- |
| 2027-01-01 | Weighted local geometry, Heston rank and orthogonal residual | Mode 1 direction aligns with Heston; a persistent short-tenor skew/curvature residual motivates a second direction | [v1 methodology and results](RESEARCH_NOTE.md) |
| 2027-01-01 | Heston Mode 1 amplitude, static vs joint fit | Heston's amplitude has too weak state dependence; scalar state-power correction is a diagnostic, not an arbitrage-free model | [v2 methodology and results](AMPLITUDE_NOTE.md) |
| 2027-01-01 | Exponential Bergomi 1F vs Heston 1F | Bergomi better captures 2020 volatility regime but overstates calm-regime amplitude | [v3 methodology and results](BERGOMI_NOTE.md) |
| 2027-01-02 | Rough Bergomi (Volterra kernel) | Improved calm-regime Mode 1 amplitude and pooled daily QLIKE; rank-one residual remains | [v4 methodology and results](ROUGH_BERGOMI_NOTE.md) |
| 2027-01-02 | Exponential versus rough-plus-exponential, 1F/2F | Two independent shocks improve projected covariance score; Mode 2 shape mismatch remains | [v5 methodology and results](BERGOMI_2F_NOTE.md) |

### Static-surface calibration (v3–v5)

Train 2012–2018; holdout 2019 and 2020. Annualized projected Mode 1 amplitude ratio (market = 1):

| Model | 2019 | 2020 | 2019 weighted IV RMSE (pp) | 2020 weighted IV RMSE (pp) |
| --- | ---: | ---: | ---: | ---: |
| Heston 1F | 1.967 | 0.690 | 0.713 | 1.704 |
| Bergomi 1F | 1.863 | 1.047 | 0.668 | 1.142 |
| Rough Bergomi | 1.451 | 0.858 | 0.855 | 1.308 |
| Bergomi 2F | 1.829 | 1.069 | 0.765 | 0.778 |
| Rough+exp 2F | 1.760 | 1.053 | 0.820 | 0.811 |

![Market vs Bergomi variants Mode 1 loading surfaces](Rough_Bergomi_mode1_surface.png)

### Latest comparison — Mode 2 (v5)

| Model | 2019 static-fit Mode 2 share | 2020 | 2019–20 projected 2D score |
| --- | ---: | ---: | ---: |
| Market | 2.179% | 0.461% | — |
| Bergomi 1F | 0.105% | 0.042% | 25.306 |
| Rough 1F | 0.121% | 0.101% | 23.869 |
| Bergomi 2F | 0.996% | 0.377% | 8.982 |
| Rough+exp 2F | 0.278% | 0.101% | 16.095 |

![Mode 2 2-factor loading surfaces](Bergomi_2F_mode2_surface.png)

The 2D score uses a common fixed 3% train-local covariance ridge. Exponential 2F joint2 achieved the best score but overstates aggregate Mode 2 share. See v5 for score sensitivity, direction mismatch and calibration limitations.

The displayed annual eigenmodes are the first or second eigenvectors of the aggregate covariance, scaled by the square roots of their eigenvalues, and expressed in original IV coordinates. They are not the instantaneous eigenmodes at a single state. Parameter search is approximate and the static Bergomi fit reaches its vol-of-vol upper bound. No significance claim follows from these descriptive comparisons. The rough model uses a one-parameter profile of the conditional forward variance curve on each date, not a reconstruction of its full historical state. Its pooled daily QLIKE is lower than exponential Bergomi by 0.206; the 2020 difference is uncertain under a descriptive block bootstrap. The estimated Hurst parameter is 0.151 (static calibration).

## Data

- 2,055 SPX daily SSVI fitted surfaces, 2012-10-31 through 2020-12-31.
- Source: [Porrini et al., Econometrics-Volatility-Surface-Dynamics](https://github.com/aporrini/Econometrics-Volatility-Surface-Dynamics); see [data license](SSVI-LICENSE.txt). `ssvi-data.json` contains selected source columns and converted dates.
- Grid: 60, 120, 240, 365, 540 days; log-forward moneyness −10% to +10%, nine nodes. Gaussian ATM width 5% and exponential maturity decay length 120d. Trapezoid quadrature and normalization.
- Fitted surface data are not raw option quotes. Daily increments contain finite-step drift, jumps and observation error; no intraday rank claim.

## Reproduce

Python 3.12; exact dependency versions used are in `requirements.txt`. Run in this directory:

```bash
python -m pip install -r requirements.txt
python research.py              # v1, uses stored Heston parameters
python empirical_field.py
python residual_modes.py
python amplitude.py             # v2, bounded calibration
python amplitude_bootstrap.py
python bergomi_fit.py           # v3, conditional QMC calibration
python bergomi_modes.py
python rough_bergomi_fit.py     # v4, conditional Volterra pricing
python rough_bergomi_modes.py
python rough_bergomi_bootstrap.py
python bergomi_2f_fit.py        # v5, two independent shocks
python bergomi_1f_joint2.py
python bergomi_2f_plots.py
python bergomi_2f_sensitivity.py
```

Source, parameter JSONs, CSV outputs, bootstrap summaries, calibration logs and mode plots are included. Run in a copy if preserving the original numerical snapshot; scripts write results into this directory. Calibration may differ slightly across numerical environments.

## Next experiments

- Refine Bergomi 1F calibration with wider-bound and higher-resolution sensitivity; distinguish directional accuracy from amplitude accuracy.
- Compare Heston 2F and alternative observable curve profiles with the same geometry; examine the unexplained short-tenor skew loading.
- Estimate spot–surface joint covariation and derive SSR; existing SSVI dataset alone cannot identify spot joint covariance.
- Investigate raw quotes/intraday observation errors before interpreting empirical residual modes as instantaneous rank.
