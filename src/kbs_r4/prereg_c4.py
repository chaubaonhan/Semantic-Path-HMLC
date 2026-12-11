"""Concern 4 analysis rules, written 2026-12-04 BEFORE any E12/E13/E14/E15 result existed.

Common
  * Final configuration from Concern 2: gated F+S (r4_Fgate_FS / sph_gated_FS).
  * Controlled runs: the five pre-registered (split, seed) pairs of prereg.ZS_RUNS.
  * Metrics: restricted (ZSL) accuracy over the held-out test paths, AUSUC (zs_tests.ausuc),
    GZSL seen / unseen accuracy and their harmonic mean H.
  * Inference: paired document-level randomization test, held-out-path cluster bootstrap
    (95% interval and one-sided 5th percentile), Holm over all tests of one experiment.
  * Every experiment run is reported, whatever its result.

E12 (same-code comparison)
  Pairs FS - MLP and FS - label-free, ZSL and AUSUC. Non-inferiority of FS against MLP uses the
  margins already fixed in prereg.ZS_NI_MARGIN (ZSL 0.039, AUSUC 0.034): non-inferior iff the
  5th percentile of (FS - MLP) > -margin. Superiority over label-free iff the 95% interval > 0.

E13 (calibration, dev only)
  Unseen set U = held-out dev + test paths. Calibrated stacking: subtract gamma from the scores
  of all paths outside U. gamma is chosen on DEV ONLY = seen-validation documents + documents
  of the held-out DEV paths, to maximise the harmonic mean H of seen and unseen accuracy, over a
  grid of 401 values in [-10, 10] (temperature-scaled log-probabilities). The chosen gamma is
  applied unchanged to the test documents. Reported: raw and calibrated seen acc., unseen acc.,
  H, unseen top-3 / top-5 GZSL accuracy, for FS, MLP and label-free.

E14 (strict insertion)
  The insertion initialisation ("parent" or "zero") is chosen per configuration on the mean
  restricted accuracy of the held-out DEV paths over the five runs (ties -> "parent").
  Pairs: strict FS - strict MLP, strict FS - strict label-free, strict FS - known-taxonomy FS
  (cost of removing the known-taxonomy assumption). Same tests as E12; E13 calibration applied
  identically.

E15 (temporal emergence)
  Train 2019-2024, validation 2025, test 2026; new paths = paths with no 2019-2024 document.
  Insertion init chosen on the 2025 new paths (restricted accuracy, mean over seeds).
  Calibration gamma chosen on 2025 (seen-path docs + new-path docs), applied to 2026.
  Reported per configuration (FS, MLP, label-free; seeds 13, 21, 42): seen-path accuracy,
  new-path GZSL raw and calibrated accuracy, H, restricted accuracy over the 2026 new paths.
  Pairs FS - MLP and FS - label-free with cluster bootstrap over new paths (3 seeds paired).
"""
GAMMA_GRID = (-10.0, 10.0, 401)
INIT_TIE = "parent"
