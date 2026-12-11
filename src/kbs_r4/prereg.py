"""Margins and decision rules for the Round-4 analyses, fixed BEFORE the new runs.

Supervised equivalence margins (two one-sided tests, alpha = 0.05, i.e. the 90% interval
of the difference must lie inside (-delta, +delta)):
    delta = 2 x pooled between-seed SD of the four existing complete-path configurations
    under the 12-epoch protocol (gated injection 5 seeds, label-free 5, Path-HMLC 3,
    MLP fusion 3), rounded UP to the next 0.05 point.
        macro-F1_sup : pooled SD 0.478 pt -> 0.956 -> 1.00 pt
        exact acc.   : pooled SD 0.083 pt -> 0.167 -> 0.20 pt
        hier-F1      : pooled SD 0.070 pt -> 0.141 -> 0.15 pt
    The smallest effect interpreted anywhere in the paper is the 4.2-point macro-F1 penalty
    of MLP fusion, so these margins are well below any effect of practical interest.

Zero-shot non-inferiority margins (retention of effect, as in non-inferiority trials):
    a simplified configuration must retain at least HALF of the transfer advantage of the
    full gated configuration (F+S+A) over the label-free configuration, measured on the
    five runs of Table 10 (Round-3 analysis, Table J.2):
        restricted (ZSL) accuracy : advantage +0.078 -> margin 0.039
        AUSUC (test-only held-out group, stored probabilities): advantage +0.068 -> margin 0.034
    Non-inferiority holds if the one-sided 95% lower bound (5th percentile) of
    (simplified - full) from the held-out-path cluster bootstrap is above -margin.

Decision rule for the final configuration (applied in this order):
    1. F only (gated injection, no S, no A) if it is non-inferior to F+S+A on BOTH
       zero-shot metrics;
    2. otherwise F+S (no A) if it is non-inferior on both;
    3. otherwise keep F+S+A and report the zero-shot contribution of S and A.
    The chosen configuration is then compared with the label-free configuration and with
    Path-HMLC by TOST on the supervised metrics (5 seeds each).
"""
SUPERVISED_DELTA = {"macro_f1": 0.0100, "exact": 0.0020, "hier_f1": 0.0015}
POOLED_SEED_SD = {"macro_f1": 0.00478, "exact": 0.00083, "hier_f1": 0.00070}
ZS_FULL_ADVANTAGE = {"zsl": 0.078, "ausuc": 0.068}
ZS_NI_MARGIN = {"zsl": 0.039, "ausuc": 0.034}
SEEDS_SUPERVISED = (13, 21, 42, 7, 99)
ZS_RUNS = ((3107, 13), (3107, 21), (3107, 42), (4219, 13), (5323, 13))
ZS_RUNS_EXTRA = ((4219, 21), (5323, 21))
