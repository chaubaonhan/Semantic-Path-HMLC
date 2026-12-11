"""Concern 4 addendum E16b (new-node label amplification). Written 2026-12-04 ~22:20 local, AFTER the E12
results and AFTER the E16 dev grid (not its test results) were seen, and BEFORE any E16b value was computed.
Post-hoc and exploratory; reported in full whatever the outcome. ONE mechanism is tested, motivated by E16:
amplifying the gate for ALL nodes (kappa = 3) raised dev ZSL to the MLP level but cost ~8 points of seen
accuracy, because trained (seen) nodes were changed too. At deployment the newly added nodes are known,
so the amplification can be restricted to them.

Mechanism (inference only, same checkpoints)
  New nodes = nodes that lie on no training path (all nodes of the held-out dev/test paths that are absent
  from every non-held-out path). For new nodes only, the label contribution is multiplied by kappa_new:
    gated F+S : h0 = u + m * tanh(g) * e,              m = kappa_new on new nodes, 1 elsewhere
    MLP fusion: h0 = FusionMLP([u ; m * e])            (the analogous knob for MLP fusion)
  The semantic-logit weight stays at its trained value (lambda = 1). kappa_new = 1 reproduces E12.

Selection (DEV ONLY; one value per configuration shared by its five runs) - identical rule to E16:
  highest mean dev ZSL over the five runs among grid values whose mean seen-validation accuracy is at most
  SEEN_DROP below kappa_new = 1; ties (within TIE) -> smallest |kappa_new - 1|.

Test: as E16 (prereg_c4 E12/E13 procedures): tuned F+S vs tuned MLP, each tuned vs its default, ZSL, AUSUC,
calibrated H; seen-test accuracy reported. Nothing else is tried after this addendum.
"""
KAPPA_NEW = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
SEEN_DROP = 0.005
TIE = 1e-4
