# SPX Mode 1: exponential Bergomi 1F vs Heston 1F

Exploratory study, 2027-01-01. Same dataset and observable geometry as AMPLITUDE_NOTE.md: 2,055 daily SPX SSVI fitted surfaces, 2012-10-31 to 2020-12-31, grid 60/120/240/365/540d x log-forward moneyness -10% to +10%, weight proportional to exp[-k²/(2·0.05²)] exp[-(τ-60d)/120d] with trapezoidal quadrature. 2012–18 training, 2019/20 holdout. No scenario-path overlap with empirical data.

## Model
Exponential 1F Bergomi flat long-run curve subclass: dX=-κXdt+ωdW, forward variance ξ_t(t+τ)=θ exp[e^{-κτ} X_t - (ω²/4κ)e^{-2κτ}]. Thus v_t=ξ_t(t), dσ_t diffusion=(ω/2)σ_t dW. Parameter vector (κ, sqrt θ, ω, ρ) is fixed. Each observed IV surface is projected onto the model IV curve using the same weighted metric as Heston; no historical factor trajectory is fitted. Conditional QMC with exact joint OU increment and Wiener increment, left-rule integration of realized variance and stochastic integral, conditional Black–Scholes pricing. Small sample forward martingale normalization; IV inversion and derivative via differentiation of conditional option price. Weighted instantaneous IV diffusion B=ω∂_X (G^(1/2) IV). Compare covariance B Bᵀ, not P or Q drift.

Mode 1 projected load ratio R=sqrt(sum_i p_i/sum_i q_i); q_i=(e_i·ΔX_i)^2, where e_i is the local empirical first eigenvector computed from 100 nearest training surfaces excluding ±10 sessions, p_i=(e_i·B_i)^2 Δt_i. Yearly 3D surface: estimate yearly covariance from increments and average model covariance, display sqrt(λ1) G^(-1/2)e1 in original IV pp/sqrt(year) coordinates, sign aligned with positive IV level. The yearly mode is an aggregate, not local instantaneous rank.

## Results
Static fit: κ=2.6840, sqrt θ=.2395, ω=4.0, ρ=-.9290; prescribed search bound on ω is attained. Joint static+QLIKE fit (weight 2, same objective scaling as Heston): κ=3.2883, sqrt θ=.2179, ω=3.6594, ρ=-.96 (boundary). Fixed parameters selected using training only, approximate coarse QMC optimization and local refinement; evaluate with 2048 paths, 2.5-day integration, separate scramble. Numerical repeat with 2048 paths, 5-day integration yields static R=1.851/1.054 and joint R=1.577/.926 (2019/2020), close to primary results. Static RMSE is more sensitive to discretization. See bergomi.log and CSVs.

| Model | 2019 R | 2020 R | 2019 weighted IV RMSE (pp) | 2020 weighted IV RMSE (pp) |
|---|---:|---:|---:|---:|
| Heston static |1.967|.690|.713|1.704|
| Bergomi static |1.863|1.047|.668|1.142|
| Heston joint 2 |1.502|.591|.799|1.738|
| Bergomi joint 2 |1.585|.918|.722|1.396|

Bergomi static annual mode1 direction cosine 0.99746 (2019), 0.99936 (2020); Heston static 0.99783 and 0.99172. Bergomi improves 2020 loading materially, but still overstates calm/medium volatility regime and understates the highest-volatility bins; no inference of superiority of the full Bergomi family or formal validation. 2020 contains regime shift; holdout aggregate calibration is not enough for model validation. Only 6 observations have ATM60 >50%; bin estimates noisy. Static fit train weighted IV RMSE .754 vs .650 Heston. QLIKE improvements relative to Heston static, by year, -0.098/-0.717 (Bergomi static); -0.313/-0.796 (joint). SSVI surfaces are fitted market proxies and include quote/fitting error; finite increments include drift. No measure conversion attempted. One-factor state reconstruction is profiling, not use of hidden states as additional predictors. Full flexible initial forward curve and multi-factor Bergomi are not tested.

Run python bergomi_fit.py and python bergomi_modes.py in this directory (numpy/scipy/pandas/matplotlib). Input ssvi-data.json original licensing in SSVI-LICENSE.txt. Model code and data inputs that reproduce benchmark are included. Model equation provided above.
