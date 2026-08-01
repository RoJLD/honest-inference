"""Romano-Wolf stepdown + White Reality Check + Benjamini-Hochberg."""

from __future__ import annotations

import numpy as np

from honest_inference import multiple_testing as mt


def test_romano_wolf_rejects_strong_controls_nulls():
    rng = np.random.default_rng(0)
    K = 6
    stats = np.array([6.0, 0.3, -0.2, 0.1, 0.4, -0.3])  # only hypothesis 0 is real
    boot = rng.standard_normal((2000, K))  # centred null draws
    res = mt.romano_wolf(stats, boot, alpha=0.05)
    assert res["reject"][0]  # the strong one is rejected
    assert not res["reject"][1:].any()  # none of the nulls rejected


def test_romano_wolf_controls_fwer_under_all_null():
    rng = np.random.default_rng(1)
    K = 8
    stats = rng.standard_normal(K)  # all null
    boot = rng.standard_normal((2000, K))
    res = mt.romano_wolf(stats, boot, alpha=0.05)
    assert res["reject"].sum() == 0  # typically no rejection under all-null


def test_romano_wolf_adj_p_is_monotone_in_stat_order():
    rng = np.random.default_rng(2)
    stats = np.array([5.0, 4.0, 0.2, 0.1])
    boot = rng.standard_normal((1500, 4))
    res = mt.romano_wolf(stats, boot, alpha=0.05)
    order = np.argsort(-np.abs(stats))
    p_in_order = res["adj_p"][order]
    assert np.all(np.diff(p_in_order) >= -1e-12)  # non-decreasing along the stepdown


def test_reality_check_detects_real_edge():
    rng = np.random.default_rng(3)
    T, K = 800, 5
    d = 0.02 * rng.standard_normal((T, K))
    d[:, 2] += 0.03  # strategy 2 has a genuine positive edge
    res = mt.reality_check(d, n_boot=500, seed=0)
    assert res["best"] == 2
    assert res["p_value"] < 0.05


def test_reality_check_no_edge_is_not_significant():
    rng = np.random.default_rng(4)
    T, K = 800, 5
    d = 0.02 * rng.standard_normal((T, K))  # all zero-mean: no real edge
    res = mt.reality_check(d, n_boot=500, seed=0)
    assert res["p_value"] > 0.1  # snooping the max does not manufacture significance


def test_benjamini_hochberg_known_cutoff():
    # n=5, alpha=0.05 -> BH thresholds i/n*alpha = [0.01,0.02,0.03,0.04,0.05].
    # sorted p = [0.001,0.013,0.021,0.05,0.5]; largest i with p<=thresh is i=3 (0.021<=0.03).
    p = np.array([0.021, 0.5, 0.001, 0.05, 0.013])  # deliberately unsorted
    out = mt.benjamini_hochberg(p, alpha=0.05)
    # reject the three smallest (0.001, 0.013, 0.021), in original positions 2,4,0
    assert list(out["reject"]) == [True, False, True, False, True]
    assert out["adj_p"].shape == (5,)
    assert np.all((out["adj_p"] >= 0) & (out["adj_p"] <= 1))


def test_benjamini_hochberg_all_null_rejects_nothing():
    p = np.array([0.4, 0.6, 0.8, 0.95, 0.99])
    out = mt.benjamini_hochberg(p, alpha=0.05)
    assert not out["reject"].any()


def test_benjamini_hochberg_adjp_monotone_in_p_order():
    p = np.array([0.001, 0.01, 0.02, 0.2, 0.9])  # already sorted
    out = mt.benjamini_hochberg(p, alpha=0.05)
    assert np.all(np.diff(out["adj_p"]) >= -1e-12)  # non-decreasing with increasing p
