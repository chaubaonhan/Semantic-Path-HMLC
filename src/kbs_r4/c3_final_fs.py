"""Concern 3, rows for the final Concern-2 configuration (gated F+S, runs r4c2b_fs) - CPU only.

Same procedures as notebook cells D2 and D4 of the C3 package (stop_diag, stats_r4), on local files:
  * error profile of F+S (5 seeds) and of the C3 references that are available locally;
  * F+S vs Flat on internal-terminal labels (two-level bootstrap, seeds 13/21/42);
  * F+S vs HPT (paired TOST machinery, seeds 13/21/42);
  * post-hoc STOP bias chosen on validation (pre-registered grid and criterion) for the 5 F+S seeds.
Missing inputs are skipped and reported.

python -m kbs_r4.c3_final_fs --meta R4_results/meta/taxonomy_meta.pkl --out R4_results/stats \
       --pred results_from_vast/B/outputs/B/predictions --pred drive_predictions
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle

import pandas as pd

from kbs_r4 import stats_r4 as ST
from kbs_r4 import stop_diag as SD

FS = "r4c2b_fs"
SEEDS5 = (13, 21, 42, 7, 99)
SEEDS3 = (13, 21, 42)
REFS = {"HPT": "r4_hpt", "Flat": "flat", "Path-HMLC (5 seeds, R4)": "r4c2b_path",
        "Label-free (5 seeds, R4)": "r4c2b_free"}


def stage(dirs, stage_dir):
    """Hard-link every needed npz into one <stage>/predictions folder (no data copied or changed)."""
    dst = os.path.join(stage_dir, "predictions")
    os.makedirs(dst, exist_ok=True)
    want = [FS] + list(REFS.values())
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True):
            b = os.path.basename(p)
            if any(b.startswith(v + "__E12__") or b.startswith("val__" + v + "__E12__") for v in want):
                t = os.path.join(dst, b)
                if not os.path.exists(t):
                    try:
                        os.link(p, t)
                    except OSError:
                        import shutil
                        shutil.copy2(p, t)
    return stage_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="R4_results/c3_stage")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = pickle.load(open(a.meta, "rb"))
    rel = SD.PathRel(meta)
    root = stage(a.pred, a.stage)

    # 1. error profiles
    names = {"Final F+S (5 seeds)": FS, **REFS}
    M5 = SD.load_models(root, {"Final F+S (5 seeds)": FS, "Path-HMLC (5 seeds, R4)": "r4c2b_path",
                               "Label-free (5 seeds, R4)": "r4c2b_free"}, SEEDS5, min_seeds=5)
    M3 = SD.load_models(root, {"Final F+S": FS, "HPT": "r4_hpt", "Flat": "flat"}, SEEDS3, min_seeds=3)
    prof = SD.profile_table({**M5, **M3}, rel)
    prof.to_csv(os.path.join(a.out, "r4_c3_final_fs_profile.csv"), index=False)
    print(prof[["model", "n_seeds", "exact", "macro_f1", "acc_IT", "acc_leaf", "macro_f1_IT", "over_IT"]].round(4))

    # 2. F+S vs Flat and vs HPT on the internal-terminal profile (seeds 13/21/42, paired)
    rows = []
    for ref in ("Flat", "HPT"):
        if "Final F+S" in M3 and ref in M3:
            c = SD.bootstrap_contrast({"Final F+S": M3["Final F+S"], ref: M3[ref]}, {"Final F+S": 1, ref: -1},
                                      rel, n_boot=a.boot)
            rows.append(c.assign(name=f"F+S - {ref}"))
        else:
            print(f"  skip F+S - {ref}: predictions missing")
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(os.path.join(a.out, "r4_c3_final_fs_contrasts.csv"), index=False)

    # 3. paired supervised comparison with HPT (same machinery as r4_c3_hpt_pairs.csv)
    if "HPT" in M3:
        t = ST.supervised_tost(root, [(FS, "r4_hpt")], meta, seeds=SEEDS3, n_boot=2000)
        t.to_csv(os.path.join(a.out, "r4_c3_final_fs_vs_hpt.csv"), index=False)
        print(t[["A", "B", "metric", "delta", "ci95_low", "ci95_high"]].round(4))

    # 4. STOP bias chosen on validation, F+S five seeds
    sbt, curves = SD.stop_bias_table(root, [f"{FS}__E12__seed{s}" for s in SEEDS5], rel)
    sbt.to_csv(os.path.join(a.out, "r4_c3_final_fs_stop_bias.csv"), index=False)
    curves.to_csv(os.path.join(a.out, "r4_c3_final_fs_stop_bias_curves.csv"), index=False)
    if len(sbt):
        print(sbt[["run_id", "selected_bias", "path_macro_f1_supported_b0", "path_macro_f1_supported_cal",
                   "acc_IT_b0", "acc_IT_cal"]].round(4))


if __name__ == "__main__":
    main()
