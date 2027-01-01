# SPX Vol surface: Observable geometry に基づく Diffusion model selection
2027-01-01 / Exploratory research, v1

## 結論
日次の SSVI fitted surface で、低ボラ状態における第2方向は、State neighborhood の幅を縮め、Reference の前後10営業日を除外しても残る。さらに、Heston の各日の接線への直交残差を測ると、有限な State 近傍の方向回転とは分離できる。2019 holdout で Static-fit Heston の接線外に約3.01%の geometry-weighted increment energy が残り、2017年末近傍で得た主残差方向と2019年の主残差方向は weighted direction cosine 0.939 で整合した。もっとも、SSVI fitted surface の日次推定誤差を無視できず、真の瞬間 Rank ≥ 2 を統計的に証明したわけではない。

## 1. Measure invariant な量
共通 log-forward moneyness k と residual maturity τ の grid で、IV の percentage-point vector を x とする。Geometry weight g は正で総和1、G=diag(g)、X=G^(1/2)x。
Diffusion: dX = μ dt + B dW、A=BBᵀ。Equivalent measure の Girsanov change は連続局所 martingale の quadratic covariation を変えない。したがって A（同じ path の dt-a.e. density）は不変。

Heston の構造 parameter θ は固定し、各観測日には決定論的に X を 1-dimensional Model curve Fθ(v) に射影する。
v̂(x)=argmin_v ||X−G^(1/2)Fθ(v)||²
u(x)=normalized tangent [G^(1/2)∂vFθ(v̂(x))]。
P⊥(x)=I−uuᵀ。
Heston model の Diffusion tensor は局所的に tangent に沿うため、理想的な continuous model では tr(P⊥A)=0。

新しい診断 R⊥ は
R⊥ = Σ_i w_i ||P⊥(X_i) ΔX_i||² / Σ_i w_i ||ΔX_i||²。
同じ path に沿った high-frequency limit では、分子は ∫tr(P⊥d[X])、分母は ∫tr(d[X]) の weighted path functional になる。有限近傍内で tangent が回転しても、開始時点ごとに projection するため混合 Rank の問題を軽減する。日次は離散近似であり、Drift、Jumps、tangent rotation within interval と observation noise を含む。粗い観測 state に条件付けた母集団 conditional expectation 自体は一般に measure invariant とは限らない。

Curve の曲がりだけが生む残差の benchmark として、同じ開始・終了日の model projection を結ぶ ΔFθ を用いた同様の ratio を報告。これは simulation でも Heston の statistical null distribution でもない。

## 2. Data & geometry
- Source: Porrini, Amarilli, Introzzi, Frigerio, SSVI Volatility Surface Dynamics, S&P 500 Options (2010–2020)。https://github.com/aporrini/Econometrics-Volatility-Surface-Dynamics
- 2012-10-31–2020-12-31 の2055日、各日45座標。k∈[-0.10,0.10] 9点、τ=60,120,240,365,540日。源データの報告された日次観測領域内、SSVI formulaから再構成。実際の raw quotes や出来高ではない。
- g(k,τ) ∝ exp(−k²/(2×0.05²)) exp(−(τ−60)/120)、trapezoid quadrature を含め normalize。
- distance²=Σg(x−x')²、nearest N days を選択、Gaussian sample weight w=exp(−d²/(2h²))、h=0.65×N番目の距離。
- Reference 自身を除く。感応度検証ではさらに前後10営業日を exclude する。全期間の retrospective matching と、2012–18 train / 2019–20 holdout を明確に区別。
- PCA にも同じ metric G を適用した結果を primary とする。既存 App は PCA に等ウェイトを使うため、数値は異なる。CSVに両方を併記。Eigenvalue share は metric-dependent（rank 自体は正定値 metric による congruence で不変）。

## 3. Heston calibration
CF の Lewis inversion、384-point Gauss–Legendre quadrature、Black–Scholes IV bisection。v の log-spaced grid181点、v∈[0.0005,1]、区分線形 weighted projection、解析的価格微分から IV derivative。Default parameter の ATM IV と derivative を既存 JS Simpson implementation と確認（v≈.040386、IV差 <0.00008 pp）。

| Parameters | κ | √θ | ξ | ρ | Train weighted IV RMSE pp | 2019–20 holdout RMSE pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 2 | .20 | .45 | -.70 | 1.253 | 1.928 |
| Static fit | 1.221 | .2594 | .6033 | -.8761 | .650 | 1.307 |
| Tangent fit | .828 | .2817 | 1.0999 | -.4751 | 1.797 | 2.074 |

Static fit: 2012–18 の5営業日間隔の surface を対象に profiled least squares。Tangent fit: 同期間の日次 increment の R⊥を最小化する比較。Powell 2 starts、制約 κ[.15,8]、√θ[.07,.45]、ξ[.04,1.1]、ρ[-.98,.3]。大域的最適性は保証しない。Tangent fit は ξ が上限付近であり、感応度確認以上には解釈しない。Feller condition は強制していない。Q drift を simulation せず、開始日 surface の projection から tangent を計算。

## 4. Neighborhood の広さを変えた結果
全2055 Reference。前後10営業日を除外。ATM 60d IV<15% の1508 Reference、median。

| N | RMS distance (pp) | Observation mode2 (%) | Static Heston mode2 (%) | Heston tangent-orthogonal energy (%) |
| ---: | ---: | ---: | ---: | ---: |
| 25 | .228 | 3.175 | .0024 | 6.824 |
| 50 | .281 | 3.076 | .0042 | 6.619 |
| 100 | .360 | 3.067 | .0074 | 6.407 |
| 200 | .467 | 2.835 | .0134 | 5.790 |

N=100 の regime 別 median:

| ATM 60d | Reference days | Distance (pp) | Obs mode2 (%) | Heston mode2 (%) |
| --- | ---: | ---: | ---: | ---: |
| <15% | 1508 | .360 | 3.067 | .0074 |
| 15–25% | 406 | .824 | 1.020 | .0101 |
| >25% | 141 | 2.224 | .329 | .0149 |

高ボラの mode2 share が小さいのは大きな level move と乏しい近傍データに影響され得る。2020-03-23 の100近傍は RMS distance 11.24 pp であり、局所推定の根拠として弱い。

## 5. Holdout: model tangent に対する残差
2019年内の251 transition。Static Heston に対する日次 R⊥=3.007%、curve secant benchmark=.0585%。20-session circular block bootstrap (2000 draws) の descriptive percentile interval は[2.005%,5.253%]。これは model null に対する p-value ではない。

| Horizon (trading sessions) | R⊥ (obs %) | Model secant (%) |
| ---: | ---: | ---: |
| 1 | 3.007 | .0585 |
| 2 | 2.887 | .063 |
| 5 | 2.803 | .158 |
| 10 | 2.542 | .173 |

単純な noise の寄与のみなら horizon 延長で速く消える可能性があるが、日次SSVI推定誤差は時系列相関を持ち得るため、この結果から noise を排除することはできない。h>1 returns overlap; block resampling で依存を部分的に反映。2019–20全期間の静的 fit は3.341%（secant .0167%）、default 2.632%、tangent fit 3.858%。Static calibration は Surface fit を改善するものの、2020を含む energy-weighted direction error は default より悪化。静的 fit と dynamic fit は別の課題。

## 6. どの direction が不足するか？
![Leading orthogonal residual mode](residual_modes.png)

2017-12-29 の近傍（100日、±10営業日 exclusion）と 2019 holdout の Heston tangent-orthogonal residual covariance の leading eigenvector を比較。Weighted direction の符号を合わせた cosine = 0.9394。主 mode が residual trace に占める割合は前者66.48%、後者63.43%。主 loading は短期の positive log-forward-moneyness 側で大きく負、negative 側で正、長期は緩やかな正の level component。符号は任意。短期 Skew/Curvature と term-structure の複合的変形を追加 factor とする仮説が自然。

注意: この heatmap は geometry-weighted PCA の loading を元の IV 単位へ戻しているため、wing の小さな metric weight を逆変換すると loading が大きく表示され得る。各 mode の eigenvalue share と併読。

## 7. Model-agnostic empirical rank benchmark (2019 holdout)
Train 2012–18 の day-start surface から nearest 100 を選び、increment conditional covariance の top1/top2 eigenvectors を推定。各2019 test日の観測 surface のみに条件付け、全未来の test increment を用いず方向を選択する。実測 test increment に対する投影残差を評価。

| Direction | Unexplained weighted energy (%) |
| --- | ---: |
| Heston static-fit tangent | 3.007 |
| Empirical local rank1 | 3.114 |
| Empirical local rank2 | 1.187 |

第2 empirical direction は holdout でも residual energy を約62%減らす（rank1 baseline 比）。Rank2 は自由度が大きいため正の改善自体は当然であり、noise-controlled significance や具体的な2-factor pricing model の優越性は未確立。

## 8. 次の research question
1. Raw quotes と intraday surface で observation error (e.g., bid–ask induced error) を分離し、finite-step vs instantaneous rank の識別を改善する。2019 static Heston orthogonal increment RMS は約 .106 pp、源データ日次 quote fit RMSE median は .395 pp。ただし後者は surface increment の measurement noise の標準偏差そのものではない。
2. Heston 2F／Bergomi 2F で静的 shape を同条件で fit、各日の tangent-plane Π(Σ) を作り、R⊥、residual mode、amplitude covariance error を holdout 評価。At most rank2 の model の自由度を追加する経済的価値を測る。
3. Spot return を加え joint diffusion tensor を推定し、SSR に接続。現在の SSVI parameter データだけでは joint covariance は測れない。

## Related literature
- Cont and da Fonseca (2002), Dynamics of implied volatility surfaces, Quantitative Finance 2, 45–60. https://doi.org/10.1088/1469-7688/2/1/304 — market IV increments の empirically identified eigenmodes。
- Jacod and Podolskij, A test for the rank of the volatility process: the random perturbation approach. https://arxiv.org/abs/1212.5490 — high-frequency rank testing（本研究の日次診断とは別）。
- Fissler and Podolskij, Testing the maximal rank of the volatility process for continuous diffusions observed with noise. https://arxiv.org/abs/1410.6698 — observation noise を考慮する rank test。

## Reproducibility
Python 3.12 / numpy / scipy / pandas / matplotlib。解凍後、同じ directory で
`python research.py`（parameters.json があれば保存 calibration を再利用。再最適化するなら180秒程度を確保し別名に退避）、`python empirical_field.py`、`python residual_modes.py`。
- parameters.json: Heston parameters (κ, √θ, ξ, ρ)
- holdout_tangent.csv: horizon と model 別の日次接線外比率、secant benchmark、block percentile interval
- neighborhood_sensitivity.csv: 2055 reference × 4 N × 2 exclusion、weighted / unweighted Mode2 等
- oos_empirical_field.csv: train only 方向推定による test residual energy
- residual_modes.csv, residual_modes_summary.json, residual_modes.png: leading residual mode
- ssvi-data.json, SSVI-LICENSE.txt: 公開 dataset 由来の入力、original MIT license
