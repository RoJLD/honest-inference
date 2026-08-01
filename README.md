# honest-inference

**Domain-agnostic primitives for honest statistical inference** — the discipline that turns a seductive
single-window narrative into disciplined negatives. numpy-only, zero other dependencies, MIT.

The value of a research program is not a single finding — it is the credibility of its negatives. This
package bundles the small, reusable core that makes that credibility mechanical:

- **Moving-block bootstrap** — autocorrelation-preserving resampling (`moving_block_bootstrap`,
  `block_resample_index`, `bootstrap_ci`).
- **Multiple-testing / FWER control** — because a peak selected over a search, or the best of K strategies,
  is inflated by selection:
  - `max_statistic_null` / `escapes_null` — look-elsewhere: a null calibrated on the *maximum* over the
    search grid, not a per-point band.
  - `romano_wolf` — stepdown FWER-adjusted p-values under arbitrary dependence.
  - `reality_check` — White's Reality Check: does the best of K strategies beat the benchmark,
    snooping-aware?
  - `benjamini_hochberg` — FDR step-up for small pre-specified families.
- **Uniform-placement negative control** — is an observed alignment nearer its targets than chance?
  (`uniform_placement_null`, `alignment_vs_null`).
- **Pre-commitment guard** — encode "no fishing" in code: a feature set fixed *before* looking
  (`PreCommitment`, `HonestInferenceError`).

## Install

```bash
pip install "honest-inference @ git+https://github.com/RoJLD/honest-inference.git@v0.1.0"
```

## Example

```python
import numpy as np
from honest_inference import moving_block_bootstrap, bootstrap_ci, romano_wolf

x = np.random.default_rng(0).normal(5.0, 1.0, size=400)
boot = moving_block_bootstrap(x, np.mean, n_iter=1000, block_len=10, seed=1)
print(bootstrap_ci(boot))                      # CI that respects short-range autocorrelation

stats = np.array([6.0, 0.3, -0.2, 0.1])        # observed test statistics (only #0 is real)
null = np.random.default_rng(1).standard_normal((2000, 4))   # centred null draws
print(romano_wolf(stats, null)["reject"])      # FWER-controlled rejections under dependence
```

## Scope

Deliberately small and general. Backtest-specific statistics (deflated Sharpe, PBO, Diebold-Mariano,
walk-forward harness, reproducibility manifests) live in the sibling package **honest-backtest**, which
builds on this foundation. Provenance: extracted from a multi-year quantitative-research program whose
durable asset is its disciplined-negatives methodology.

*Research software — not financial advice.*
