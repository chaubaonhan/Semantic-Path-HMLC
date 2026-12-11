"""Round-4 (Reviewer #4) experiments for KNOSYS-D-26-22287.

Builds on kbs_r2 (same models, training loop with resume, statistics) and adds:
* presets without semantic-logit fusion (S) and/or auxiliary loss (A);
* controlled class-holdout runs saved in the ORIGINAL file format (so that old and
  new runs are analysed by exactly the same code) plus raw float32 scores;
* export of local action logits (EDGE/STOP) for post-hoc STOP calibration (Concern 3);
* equivalence (TOST) and non-inferiority analyses with margins fixed in advance.
"""
