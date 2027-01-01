# SPX diffusion research v2: Mode 1 amplitude calibration
2027-01-01

## 結論
静的 Surface fit の Heston は、Mode 1 の方向は良いが amplitude の State dependence が弱い。2012–18で学習した correction s(σ)=0.765189(σ/20%)^2.60292 は、2019・2020年の Market Mode1 への射影 loading 比を 1.967→1.120, 0.690→1.057 に改善した。一定倍率の correction と真の Heston parameter recalibration では、2020年の過小評価が残る。2020年高vol域は学習範囲外であり、年間比率の改善自体は local forecast の正しさを意味しない。

## Method
入力は Porrini et al. の SPX SSVI fitted surface (https://github.com/aporrini/Econometrics-Volatility-Surface-Dynamics)、2012-10-31〜2020-12-31、2055 surface。60,120,240,365,540d × log-forward moneyness −10〜+10% の9点。ATM Gaussian 幅5%、短期への exponential decay 120d、trapezoid quadratureを含む normalized geometry weight。x=IV in pp、X=G^(1/2)x。

2012–18 の開始・終了日の双方が訓練期間にある1549日次 transition を使用。各日の start surface を query とし、訓練 data 内の geometry-nearest 100日から加重 covariance を計算。Reference 前後10営業日を除外。Gaussian neighborhood weight bandwidth=0.65×100番目の距離。最大固有ベクトル e_i を得る。2019/20 についても訓練データだけで e_i を計算。比較する全モデルで e_i は共通。q_i=(e_iᵀΔX_i)^2、Model p_i=Δt_i(e_iᵀB_i)^2 (ACT/365)、B_i=ξ sqrt(v̂_i)G^(1/2)∂v IV、v̂ は observed surface の weighted Heston static projection。Calibrationは Drift を推定せず、L=mean(log p_i+q_i/p_i) の Gaussian quasi-likelihood / QLIKE を最小化。有限日次 increment と jump・noise を含むので精密な instantaneous variance の likelihood ではない。

Amplitude ratio = sqrt(Σp_i/Σq_i)。これとは別に、年間の covariance 行列を作り固有値分解し、exact Mode1 loading ratio と cosine similarity も算出する。

## Calibrations
1. Heston static: 以前の train surface fit 固定 (κ=1.220675, √θ=.25938, ξ=.603325, ρ=-.87609)。
2. Constant scale: s=.2732941 (variance倍率); Heston curve を変更せず、tensor だけ補正。
3. State power: s=s0(σ_60dATM/.20)^β、s0=.765189、β=2.602924。Geometry direction は同じ。近傍 state によって amplitude を調整した reduced-form diagnostic であり、arbitrage-free pricing model としての Heston ではない。
4. True Heston ξ-only fit: ξ=.334834 (他パラメータ固定、毎回 curve と derivative を再計算、train QLIKE 最小化)。
5. True Heston joint: goal=static weighted IV MSE / baseline static training MSE + ω × (QLIKE − baseline training QLIKE)、ω=2,8 の2仕様。static fit は5営業日間隔の train surface、QLIKE はtrain全1549 increment。各2 starts の bounded Powell optimization。大域最適性は保証しない。
6. Direct empirical power: projected instantaneous variance =538.33(σ/.20)^4.3904 pp²/year。2020 loading比2.05で過大推定（高volの外挿が危険）。

## Results
| Model | 2019 projected loading ratio | 2020 ratio | 2019–20 ratio | 2019 weighted IV RMSE pp | 2020 weighted IV RMSE pp |
|---|---:|---:|---:|---:|---:|
| Heston static | 1.967 | .690 | .850 | .713 | 1.704 |
| Constant scale | 1.028 | .361 | .445 | .713* | 1.704* |
| State power | 1.120 | 1.057 | 1.061 | .713* | 1.704* |
| Heston ξ-only | 1.029 | .371 | .453 | 1.675 | 2.454 |
| Heston joint ω=2 | 1.502 | .591 | .698 | .799 | 1.738 |
| Heston joint ω=8 | 1.272 | .493 | .586 | 1.048 | 1.865 |
*scalar tensor correction does not reprice the curve.

Exact aggregate Mode1 ratio for State power: 2019 1.126, 2020 1.061. Exact Mode1 cosine similarity .998, .989. QLIKE delta (lower better) vs static: -.704 and -.889. Block percentile 95% descriptive intervals in amplitude_bootstrap.json. 2020 interval crosses zero, do not assert statistical significance.
Block bootstrap of training power exponent [1.764, 3.448] with fixed baseline and empirical directions; not a complete calibration uncertainty inference. Training ATM range 8.596–26.057%, 2020 test max69.113%; 2020 139/252 starts with ATM≥25%. A single annualized ratio can hide local errors. 2020 power-corrected State bins 20–25% still overpredict projected loading (24.77 vs 16.50 pp/√year).

## Mechanism
In Heston, d√v has instantaneous diffusion coefficient ξ/2 (Itô), independent of v. Short-tenor IV tends toward √v as expiry shrinks; although 60d IV is not spot volatility, the Heston amplitude grows much more slowly with volatility than historical projected Mode1. For a CEV-type variance diffusion dv=...+ν v^γ dW, assuming σ≈√v, dσ diffusion amplitude ~σ^(2γ−1). Power correction to Heston amplitude ~σ^1.30 suggests more State-dependent volatility-of-volatility. A new model must reprice surfaces and recalibrate jointly.

## Reproduce
Python 3 with numpy/scipy/pandas: python amplitude.py (includes Heston CF/IV and numerical joint calibration, several minutes); python amplitude_bootstrap.py. Uses research.py and parameters.json from v1; input SSVI license included.
CSV: amplitude_holdout, amplitude_state_bins, amplitude_daily. amplitude_params.json contains calibrated p and scale values. amplitude_bootstrap.json records conditional bootstrap. No online data, no P→Q drift conversion; this is historical diffusion diagnostic, not a pricing backtest.
