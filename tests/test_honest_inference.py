import numpy as np
import pytest

from honest_inference import bootstrap as bs
from honest_inference import multiple_testing as le  # look-elsewhere lives in multiple_testing now
from honest_inference import negative_control as nc
from honest_inference import precommit as pc


def test_block_resample_index_length_and_range():
    rng = np.random.default_rng(0)
    idx = bs.block_resample_index(27, 3, rng)
    assert len(idx) == 27
    assert idx.min() >= 0 and idx.max() < 27


def test_moving_block_bootstrap_ci_covers_mean_and_deterministic():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 1.0, size=400)
    b1 = bs.moving_block_bootstrap(x, np.mean, n_iter=500, block_len=10, seed=1)
    b2 = bs.moving_block_bootstrap(x, np.mean, n_iter=500, block_len=10, seed=1)
    assert np.array_equal(b1, b2)               # deterministic at a fixed seed
    lo, hi = bs.bootstrap_ci(b1, alpha=0.05)
    assert lo < 5.0 < hi                        # CI brackets the true mean


def test_moving_block_bootstrap_default_block_len_preserves_length():
    x = np.arange(27.0)
    seen = {}

    def stat(r):
        seen["len"] = len(r)
        return 0.0

    bs.moving_block_bootstrap(x, stat, n_iter=1, block_len=None, seed=0)
    assert seen["len"] == 27                    # resample length == n regardless of block_len


def test_bootstrap_ci_all_nan_is_nan():
    lo, hi = bs.bootstrap_ci(np.full(10, np.nan))
    assert np.isnan(lo) and np.isnan(hi)


def test_escapes_null_flags_peak_over_threshold():
    stats = np.array([0.02, -0.09, 0.11, 0.03])
    r = le.escapes_null(stats, threshold=0.10)
    assert r["peak_index"] == 2
    assert r["peak"] == 0.11
    assert r["peak_abs"] == 0.11
    assert r["escapes"] is True
    assert le.escapes_null(stats, threshold=0.20)["escapes"] is False


def test_max_statistic_null_controls_family_wise_escape_rate():
    # Under the null (target independent of every grid context), the family-wise escape rate over a
    # K-point search must stay ~alpha, NOT inflate to ~1-(1-alpha)^K. block_len=1 => iid bootstrap.
    rng = np.random.default_rng(3)
    n, K, alpha = 200, 8, 0.10
    ctx = rng.normal(size=(K, n))

    def grid_for(xb):
        xb0 = xb - xb.mean()
        return np.array([np.corrcoef(xb0, c)[0, 1] for c in ctx])

    x0 = rng.normal(size=n)
    thr = le.max_statistic_null(x0, grid_for, n_iter=400, block_len=1, seed=0, alpha=alpha)

    escapes, trials = 0, 150
    for _ in range(trials):
        xt = rng.normal(size=n)
        if le.escapes_null(grid_for(xt), thr)["escapes"]:
            escapes += 1
    rate = escapes / trials
    # uncorrected would be ~1-(1-0.10)^8 = 0.57; corrected must be comfortably bounded well under that
    assert rate <= 0.25


def test_uniform_placement_null_nearest_distance():
    d = nc.uniform_placement_null([0.0, 12.0, 25.0], [10.0, 20.0, 30.0])
    assert np.allclose(d, [10.0, 2.0, 5.0])     # nearest of {10,20,30}


def test_alignment_vs_null_flags_aligned_vs_random():
    targets = np.array([10.0, 20.0, 30.0])
    grid = np.arange(0.0, 41.0, 1.0)
    aligned = np.array([10.0, 20.0, 30.0, 19.5, 30.5])   # sit on / next to targets
    r = nc.alignment_vs_null(aligned, grid, targets, within=1.0)
    assert r["closer_than_chance"] is True
    assert r["obs_median"] < r["null_median"]
    assert r["obs_within"] > r["null_within"]
    far = np.array([5.0, 15.0, 25.0, 35.0])              # midpoints -> farthest from any target
    assert nc.alignment_vs_null(far, grid, targets)["closer_than_chance"] is False


def test_precommitment_validate_and_guard():
    p = pc.PreCommitment(features=("a", "b"), rationale={"a": "reason a", "b": "reason b"})
    p.validate(available=["a", "b", "c"])        # ok: all present + documented
    p.guard(used=["a", "b"])                     # ok: only committed features used
    with pytest.raises(pc.HonestInferenceError):
        p.guard(used=["a", "z"])                  # z not pre-committed -> fishing
    with pytest.raises(pc.HonestInferenceError):
        p.validate(available=["a"])               # b missing from data
    with pytest.raises(pc.HonestInferenceError):
        pc.PreCommitment(("a",), {"a": ""}).validate(["a"])   # empty rationale


def test_public_api_is_flat():
    import honest_inference as hi
    for name in [
        "block_resample_index", "moving_block_bootstrap", "bootstrap_ci",
        "max_statistic_null", "escapes_null",
        "romano_wolf", "reality_check", "benjamini_hochberg",
        "uniform_placement_null", "alignment_vs_null",
        "PreCommitment", "HonestInferenceError",
    ]:
        assert hasattr(hi, name), name


def test_worked_example_look_elsewhere_collapse():
    # Miniature of the paper's 4/9->1/9: K grid points, one carries a modest REAL effect, the rest are
    # noise. The max-statistic threshold is stricter than a per-point band, and the real effect is the
    # selected peak.
    import honest_inference as hi
    rng = np.random.default_rng(7)
    n, K = 250, 10
    x = rng.normal(size=n)
    ctx = rng.normal(size=(K, n))
    ctx[0] = 0.25 * x + np.sqrt(1 - 0.25 ** 2) * ctx[0]   # inject a real corr at grid point 0

    def grid(xb):
        xb0 = xb - xb.mean()
        return np.array([np.corrcoef(xb0, c)[0, 1] for c in ctx])

    obs = grid(x)
    per_point_hi = []
    for k in range(K):
        boot = hi.moving_block_bootstrap(
            x, (lambda kk: lambda xb: np.corrcoef(xb - xb.mean(), ctx[kk])[0, 1])(k),
            n_iter=200, block_len=1, seed=k,
        )
        per_point_hi.append(hi.bootstrap_ci(np.abs(boot), alpha=0.10)[1])
    thr = hi.max_statistic_null(x, grid, n_iter=400, block_len=1, seed=0, alpha=0.05)
    # Both sides are the 95th percentile: bootstrap_ci upper at alpha=0.10 -> 0.95 quantile;
    # max_statistic_null at alpha=0.05 -> 0.95 quantile. Fair family-wise-vs-per-point comparison.
    assert thr > np.mean(per_point_hi)                      # correcting for K points is stricter
    assert hi.escapes_null(obs, thr)["peak_index"] == 0     # the injected real effect is the peak


def test_escapes_null_all_nan_is_safe():
    r = le.escapes_null(np.full(5, np.nan), threshold=0.1)
    assert r["escapes"] is False
    assert np.isnan(r["peak"])
    assert r["peak_index"] == -1


def test_package_import_is_zero_dep():
    # Headline invariant: importing the package must pull neither pandas nor scipy (numpy-only). Check in
    # a CLEAN interpreter (the pytest session may already have them loaded), inheriting PYTHONPATH.
    import os
    import subprocess
    import sys

    code = (
        "import sys; import honest_inference as hi; "
        "assert 'pandas' not in sys.modules, 'importing honest_inference pulled pandas'; "
        "assert 'scipy' not in sys.modules, 'importing honest_inference pulled scipy'; "
        "assert hi.moving_block_bootstrap is not None"
    )
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
