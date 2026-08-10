# Changelog

All notable changes to **honest-inference** are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).
This package is the foundation of the `honest-*` core family; the cross-repo dependency map lives in the
Quant-lab repo's `docs/PLATFORM.md`.

## [0.1.0] — 2026-08-01

Initial public release. The domain-agnostic honest-inference stat-core (numpy-only), extracted from the
Quant-lab research program as the shared foundation of the core family (platform "Move 2").

### Added
- **`bootstrap`** — moving-block bootstrap (autocorrelation-preserving resampling): `moving_block_bootstrap`,
  `block_resample_index`, `bootstrap_ci`.
- **`multiple_testing`** — FWER / FDR control against selection inflation:
  look-elsewhere / max-statistic (`max_statistic_null`, `escapes_null`), Romano-Wolf stepdown (`romano_wolf`),
  White Reality Check (`reality_check`), Benjamini-Hochberg (`benjamini_hochberg`).
- **`negative_control`** — uniform-placement null (`uniform_placement_null`, `alignment_vs_null`).
- **`precommit`** — pre-commitment guard for pre-registered analyses.

[0.1.0]: https://github.com/RoJLD/honest-inference/releases/tag/v0.1.0
