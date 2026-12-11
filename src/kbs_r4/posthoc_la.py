"""Post-hoc logit adjustment (Menon et al., 2021) applied identically to any model (Reviewer #4, Concern 3).

Question answered: is the macro-F1 advantage of the balanced complete-path model only a matter of
long-tail correction that any strong baseline (HPT) could also receive?

Rule (fixed before running):
    log p'(path | x) = log p(path | x) - tau * log prior(path),
    prior = (train count + 1) / (N_train + P)          (add-one, so paths unseen in training stay finite)
    tau in {0, 0.25, ..., 2.0}, chosen per run on VALIDATION macro-F1 over the paths supported in validation,
    then applied unchanged to the test split. tau = 0 is the unadjusted model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd

from kbs_r2 import stats_r2 as SR

TAU_GRID = np.round(np.arange(0.0, 2.0001, 0.25), 2)


def log_prior(path_counts_train) -> np.ndarray:
    c = np.asarray(path_counts_train, dtype=np.float64)
    return np.log((c + 1.0) / (c.sum() + len(c)))


def _logp(scores: np.ndarray, T: float) -> np.ndarray:
    z = scores.astype(np.float64) / T
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def _scores(y, pred, labels, n, pnm):
    ih, ph, gh = SR.micro_hf1_parts(y, pred, pnm)
    return {"exact": float((pred == y).mean()),
            "macro_f1": float(SR.macro_f1_fixed(y, pred, labels, n)),
            "hier_f1": float(SR.micro_hf1_from_parts(ih, ph, gh))}


def adjust_run(val: dict, test: dict, lp: np.ndarray, meta: dict, grid=TAU_GRID):
    """Returns the selected tau, the test predictions at that tau and the full curve."""
    pnm = np.asarray(meta["path_node_matrix"], dtype=bool)
    n = meta["n_paths"]
    T = float(np.asarray(test.get("temperature", 1.0)))
    lv, lt = _logp(val["raw_path_scores"], T), _logp(test["raw_path_scores"], T)
    val_labels, test_labels = np.unique(val["y"]), np.asarray(meta["test_supported_labels"])
    curve, best, best_tau = [], -1.0, 0.0
    for tau in grid:
        pv = (lv - tau * lp).argmax(1)
        pt = (lt - tau * lp).argmax(1)
        sv = _scores(val["y"], pv, val_labels, n, pnm)
        st = _scores(test["y"], pt, test_labels, n, pnm)
        curve.append({"tau": float(tau), **{f"val_{k}": v for k, v in sv.items()},
                      **{f"test_{k}": v for k, v in st.items()}})
        if sv["macro_f1"] > best + 1e-12:
            best, best_tau = sv["macro_f1"], float(tau)
    pred = (lt - best_tau * lp).argmax(1)
    return best_tau, pred, pd.DataFrame(curve)


def adjust_variant(out_dir: str, variant: str, seeds: Sequence[int], meta: dict,
                   local: Callable[[str], str] = None, epochs: int = 12):
    """Adjusted test predictions for every seed with val + test scores. Returns {seed: {y, pred, row_ids}},
    a per-seed table and the curves."""
    local = local or (lambda f: f)
    lp = log_prior(meta["path_counts_train"])
    preds, rows, curves = {}, [], []
    for s in seeds:
        rid = f"{variant}__E{epochs}__seed{s}"
        fv, ft = Path(out_dir) / "predictions" / f"val__{rid}.npz", Path(out_dir) / "predictions" / f"{rid}.npz"
        if not (fv.exists() and ft.exists()):
            print("  missing val/test:", rid); continue
        val, test = SR.load_pred(local(str(fv))), SR.load_pred(local(str(ft)))
        tau, pred, curve = adjust_run(val, test, lp, meta)
        preds[s] = {"y": test["y"], "pred": pred, "row_ids": test["row_ids"]}
        b0, bt = curve.iloc[0], curve.loc[curve["tau"] == tau].iloc[0]
        rows.append({"variant": variant, "seed": s, "tau": tau,
                     **{f"{k}_raw": b0[f"test_{k}"] for k in ("exact", "macro_f1", "hier_f1")},
                     **{f"{k}_LA": bt[f"test_{k}"] for k in ("exact", "macro_f1", "hier_f1")}})
        curves.append(curve.assign(variant=variant, seed=s))
    return preds, pd.DataFrame(rows), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())


def paired(a: Dict[int, dict], b: Dict[int, dict], meta: dict, name_a: str, name_b: str, n_boot: int = 2000):
    """Two-level bootstrap CI of A - B on the seeds both have (same machinery as stats_r4.tost_two_level)."""
    from . import stats_r4 as ST
    common = sorted(set(a) & set(b))
    y = a[common[0]]["y"]
    for s in common:
        assert np.array_equal(a[s]["row_ids"], b[s]["row_ids"]) and np.array_equal(a[s]["y"], y)
    A = np.stack([a[s]["pred"] for s in common]); B = np.stack([b[s]["pred"] for s in common])
    r = ST.tost_two_level(y, A, B, np.asarray(meta["test_supported_labels"]), meta["n_paths"],
                          np.asarray(meta["path_node_matrix"]), n_boot=n_boot)
    return pd.DataFrame([{"A": name_a, "B": name_b, "metric": k, "seeds": common, "delta": v["delta"],
                          "ci95_low": v["ci95_low"], "ci95_high": v["ci95_high"]} for k, v in r.items()])
