"""honest-inference -- reusable, domain-agnostic honest-inference primitives.

The discipline that turns a seductive single-window narrative into disciplined negatives:
- moving-block bootstrap (autocorrelation-preserving resampling),
- multiple-testing / FWER & FDR control: max-statistic/look-elsewhere + Romano-Wolf stepdown +
  White Reality Check + Benjamini-Hochberg,
- uniform-placement negative control (is an alignment nearer than chance?),
- pre-committed feature sets (no fishing).
numpy-first, zero-dependency.
"""
from honest_inference.bootstrap import (
    block_resample_index,
    bootstrap_ci,
    moving_block_bootstrap,
)
from honest_inference.multiple_testing import (
    benjamini_hochberg,
    escapes_null,
    max_statistic_null,
    reality_check,
    romano_wolf,
)
from honest_inference.negative_control import alignment_vs_null, uniform_placement_null
from honest_inference.precommit import HonestInferenceError, PreCommitment

__version__ = "0.1.0"

__all__ = [
    # bootstrap
    "block_resample_index",
    "bootstrap_ci",
    "moving_block_bootstrap",
    # multiple testing / FWER & FDR
    "max_statistic_null",
    "escapes_null",
    "romano_wolf",
    "reality_check",
    "benjamini_hochberg",
    # negative control
    "alignment_vs_null",
    "uniform_placement_null",
    # pre-commitment
    "HonestInferenceError",
    "PreCommitment",
]
