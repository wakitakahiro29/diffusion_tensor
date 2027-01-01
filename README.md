# diffusion_tensor

Exploratory research on the diffusion tensor of implied-volatility surfaces and its application to model selection.

## Research

- [SPX volatility surface diffusion tensor — methodology, research log, reproducible code and results](research/spx/README.md)

The central diagnostic is the local quadratic covariation of the observable implied-volatility surface under a common geometry. Pathwise quadratic covariation is invariant under equivalent measure changes; empirical estimates from daily fitted surfaces require careful qualification.

Current experiments: Heston 1F (rank, direction and Mode 1 amplitude), exponential Bergomi 1F (same holdout and geometry). Two-factor comparisons and spot–surface joint covariance are next research questions.
