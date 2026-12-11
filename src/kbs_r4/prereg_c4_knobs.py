"""Concern 4 addendum E16 (inference-time transfer knobs). Written 2026-12-04 ~22:00 local, AFTER the E12
results were known (MLP fusion ahead of gated F+S on ZSL / AUSUC / calibrated H) and BEFORE any knob
value was evaluated. It is therefore a post-hoc, exploratory analysis and is reported as such, in full.

Question
  Is the zero-shot gap of gated F+S to MLP fusion caused by how strongly the label semantics are used at
  inference? Two existing scalars are rescaled at inference only (no retraining, same checkpoints):
    kappa  - strength of the gated label injection:  h0 = u + kappa * tanh(g) * e      (gated F+S only;
             MLP fusion has no gate, so kappa = 1 for it)
    lambda - weight of the semantic path logit:      s = s_struct + lambda * softplus(a) * s_sem
             (both configurations)
  kappa = lambda = 1 reproduces the stored E12 predictions exactly (checked for every run).

Data and runs
  The five pre-registered controlled runs (prereg.ZS_RUNS) of gated F+S (phase A checkpoints,
  r4_Fgate_FS) and MLP fusion (E12 checkpoints, r4_mlp). Same protocols, seeds and documents.

Selection (DEV ONLY, one value per configuration shared by its five runs)
  Grid: kappa in KAPPA, lambda in LAMBDA. For each grid point and run: restricted accuracy over the
  documents of the held-out DEV paths (dev ZSL) and exact accuracy on seen-validation documents (argmax
  over all paths). Choose the grid point with the highest mean dev ZSL over the five runs among those
  whose mean seen-validation accuracy is at most SEEN_DROP below the value at kappa = lambda = 1.
  Ties (within TIE) -> smallest |kappa - 1| + |lambda - 1|.

Test (unchanged procedures of prereg_c4 E12/E13, applied to the tuned models)
  Tuned F+S vs tuned MLP, tuned F+S vs default F+S, tuned MLP vs default MLP, tuned F+S vs label-free:
  ZSL, AUSUC, E13 calibration (gamma on dev). The full grid (dev metrics of every point) is reported.
  Supervised side effect: kappa / lambda also change seen-path predictions; the seen-validation constraint
  bounds this and seen-test accuracy is reported for every tuned model.
"""
KAPPA = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
LAMBDA = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
SEEN_DROP = 0.005
TIE = 1e-4
