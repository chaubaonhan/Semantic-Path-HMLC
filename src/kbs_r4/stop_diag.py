"""Internal-terminal labels and the STOP decision (Reviewer #4, Concern 3).

All functions work on stored predictions (CPU):

* ``error_profile``      exact accuracy on internal-terminal (IT) and leaf gold paths, and the split of every
                         error into over-specific (the prediction descends below the gold node: STOP missed),
                         under-specific (the prediction is an ancestor of the gold path: STOP too early) and
                         wrong-branch errors; STOP recall once the gold node has been reached; IT macro-F1.
* ``bootstrap_contrast`` two-level bootstrap (seeds x documents stratified by gold path) of any linear
                         contrast between models of these statistics (differences, 2x2 interactions).
* ``stop_bias``          post-hoc STOP bias: every distribution over complete paths of a tree factorises
                         exactly into local conditionals (P(stop at n) = p(n) / P(reach n)); adding b to the
                         STOP logit of every internal node and renormalising each local softmax gives a new,
                         normalised path distribution. Works for every model, including Flat.
* ``calibrate_stop_bias`` chooses b on the VALIDATION split (pre-registered grid and criterion) and applies it
                         to the test split.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from kbs_r2 import stats_r2 as SR

BIAS_GRID = np.round(np.arange(-2.0, 2.0001, 0.25), 2)      # pre-registered
BIAS_CRITERION = "path_macro_f1_supported"                    # pre-registered: primary metric of the paper


def load_light(npz_path: str) -> Dict[str, np.ndarray]:
    """y, pred and row_ids only (sorted by row id); never loads the (N x P) score matrices."""
    with np.load(npz_path) as z:
        y = z["y_true_path_id"].astype(np.int64)
        if "predicted_path_id" in z.files:
            pred = z["predicted_path_id"].astype(np.int64)
        else:
            pred = z["probs" if "probs" in z.files else "raw_path_scores"].astype(np.float32).argmax(1)
        rows = z["row_ids"] if "row_ids" in z.files else np.arange(len(y))
    o = np.argsort(rows, kind="stable")
    return {"y": y[o], "pred": pred[o], "row_ids": rows[o]}


def load_models(out_dir: str, names: Dict[str, str], seeds: Sequence[int], epochs: int = 12,
                local: Callable[[str], str] = None, min_seeds: int = 1) -> Dict[str, Dict[int, dict]]:
    """names: label -> variant. Loads <variant>__E<epochs>__seed<s>.npz for the seeds that exist."""
    local = local or (lambda f: f)
    out = {}
    for label, v in names.items():
        got = {}
        for s in seeds:
            f = Path(out_dir) / "predictions" / f"{v}__E{epochs}__seed{s}.npz"
            if f.exists():
                got[s] = load_light(local(str(f)))
        if len(got) >= min_seeds:
            out[label] = got
            print(f"  {label:28s} {v}: seeds {sorted(got)}")
        else:
            print(f"  {label:28s} {v}: MISSING (found seeds {sorted(got)})")
    return out


# ---------------------------------------------------------------------------
# taxonomy helpers
# ---------------------------------------------------------------------------
class PathRel:
    def __init__(self, meta: dict):
        self.paths = [tuple(p) for p in meta["paths"]]
        P = len(self.paths)
        self.P = P
        idx = {p: i for i, p in enumerate(self.paths)}
        self.anc = np.zeros((P, P), dtype=bool)                  # anc[q, p]: path q is a proper prefix of p
        for p, i in idx.items():
            for k in range(1, len(p)):
                j = idx.get(p[:k])
                if j is not None:
                    self.anc[j, i] = True
        self.it = np.asarray(meta["internal_terminal"], dtype=bool)
        self.pnm = np.asarray(meta["path_node_matrix"], dtype=bool)
        self.depth = np.asarray(meta["depth"])
        self.supported = np.asarray(meta["test_supported_labels"])
        if "nodes" in meta:                                                   # column j <-> node id j + 1
            self.node_depth = np.array([len(n) for n in meta["nodes"][1:]])
        else:                                                                 # ancestors = columns on every path through j
            self.node_depth = np.array([self.pnm[self.pnm[:, j]].all(0).sum() for j in range(self.pnm.shape[1])])


def _end_columns(rel: PathRel) -> np.ndarray:
    """Terminal node column of every path: the deepest node on the path."""
    out = np.empty(rel.P, dtype=np.int64)
    for i in range(rel.P):
        cols = np.flatnonzero(rel.pnm[i])
        out[i] = cols[np.argmax(rel.node_depth[cols])]
    return out


# ---------------------------------------------------------------------------
# error profile
# ---------------------------------------------------------------------------
def error_profile(y: np.ndarray, pred: np.ndarray, rel: PathRel) -> Dict[str, float]:
    it_gold = rel.it[y]
    ok = pred == y
    over = rel.anc[y, pred]                 # gold is a prefix of the prediction
    under = rel.anc[pred, y]                # prediction is a prefix of the gold path
    has_it_anc = rel.anc[:, y].any(0)       # gold path has an internal-terminal ancestor
    reached = ok | over
    n_it, n_leaf = it_gold.sum(), (~it_gold).sum()
    labels_it = np.intersect1d(rel.supported, np.flatnonzero(rel.it))
    labels_leaf = np.setdiff1d(rel.supported, labels_it)
    out = {
        "exact": ok.mean(),
        "acc_IT": ok[it_gold].mean(), "acc_leaf": ok[~it_gold].mean(),
        "over_IT": over[it_gold].mean(), "under_IT": under[it_gold].mean(),
        "other_IT": (~ok & ~over & ~under)[it_gold].mean(),
        "under_leaf": under[~it_gold].mean(), "other_leaf": (~ok & ~under)[~it_gold].mean(),
        "premature_stop_given_IT_ancestor": under[has_it_anc].mean() if has_it_anc.any() else np.nan,
        "stop_recall_given_reached_IT": ok[it_gold & reached].sum() / max((it_gold & reached).sum(), 1),
        "pred_IT_share": rel.it[pred].mean(), "gold_IT_share": it_gold.mean(),
        "macro_f1_IT": SR.macro_f1_fixed(y, pred, labels_it, rel.P),
        "macro_f1_leaf": SR.macro_f1_fixed(y, pred, labels_leaf, rel.P),
        "macro_f1": SR.macro_f1_fixed(y, pred, rel.supported, rel.P),
        "n_IT": int(n_it), "n_leaf": int(n_leaf),
    }
    return {k: float(v) for k, v in out.items()}


PROFILE_KEYS = ("exact", "macro_f1", "acc_IT", "acc_leaf", "macro_f1_IT", "macro_f1_leaf", "over_IT",
                "under_IT", "other_IT", "under_leaf", "stop_recall_given_reached_IT", "pred_IT_share")


def profile_table(models: Dict[str, Dict[int, dict]], rel: PathRel) -> pd.DataFrame:
    """models: label -> {seed: load_pred dict}. Mean and SD over seeds."""
    rows = []
    for name, by_seed in models.items():
        per = pd.DataFrame([error_profile(p["y"], p["pred"], rel) for p in by_seed.values()])
        row = {"model": name, "n_seeds": len(by_seed), "seeds": sorted(by_seed)}
        for k in PROFILE_KEYS + ("gold_IT_share",):
            row[k] = per[k].mean()
            row[k + "_sd"] = per[k].std(ddof=1) if len(per) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# two-level bootstrap of linear contrasts
# ---------------------------------------------------------------------------
def bootstrap_contrast(models: Dict[str, Dict[int, dict]], weights: Dict[str, float], rel: PathRel,
                       stats=("acc_IT", "acc_leaf", "macro_f1_IT", "over_IT", "under_IT", "exact", "macro_f1"),
                       n_boot: int = 1000, seed: int = 2026, paired: bool = True) -> pd.DataFrame:
    """Contrast = sum_m w_m * mean_over_seeds(stat_m). Documents are resampled within gold path (same
    indices for every model); seeds are resampled per model, with the same draw for models that share the
    same seed list when ``paired``."""
    rng = np.random.default_rng(seed)
    names = list(weights)
    y = next(iter(models[names[0]].values()))["y"]
    for n in names:
        for p in models[n].values():
            assert np.array_equal(p["y"], y), "test rows differ between models"
    by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    preds = {n: np.stack([models[n][s]["pred"] for s in sorted(models[n])]) for n in names}

    def contrast(idx, seed_draw):
        vals = {k: 0.0 for k in stats}
        yy = y[idx]
        for n in names:
            S = preds[n][seed_draw[n]][:, idx]
            per = [error_profile(yy, S[i], rel) for i in range(len(S))]
            for k in stats:
                vals[k] += weights[n] * float(np.mean([q[k] for q in per]))
        return vals

    ident = {n: np.arange(len(preds[n])) for n in names}
    obs = contrast(np.arange(len(y)), ident)
    draws = {k: [] for k in stats}
    groups = {}
    for n in names:
        groups.setdefault(tuple(sorted(models[n])) if paired else n, []).append(n)
    for _ in range(n_boot):
        idx = np.concatenate([c[rng.integers(0, len(c), len(c))] for c in by_class])
        sd = {}
        for key, members in groups.items():
            d = rng.integers(0, len(preds[members[0]]), len(preds[members[0]]))
            for n in members:
                sd[n] = d
        v = contrast(idx, sd)
        for k in stats:
            draws[k].append(v[k])
    rows = []
    for k in stats:
        q = np.quantile(draws[k], [0.025, 0.975])
        rows.append({"stat": k, "contrast": " ".join(f"{w:+g}*{n}" for n, w in weights.items()),
                     "estimate": obs[k], "ci95_low": q[0], "ci95_high": q[1],
                     "excludes_0": bool(q[0] > 0 or q[1] < 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# post-hoc STOP bias
# ---------------------------------------------------------------------------
class StopBias:
    def __init__(self, rel: PathRel):
        self.rel = rel
        end = _end_columns(rel)
        it_paths = np.flatnonzero(rel.it)
        self.it_paths = it_paths
        self.it_cols = end[it_paths]                                   # node column of each IT node
        self.reach = rel.pnm[:, self.it_cols].astype(np.float32)       # (P, K): path passes through IT node k
        self.is_it = rel.it.astype(np.float32)

    def apply(self, logp: np.ndarray, b: float) -> np.ndarray:
        if b == 0:
            return logp
        p = np.exp(logp.astype(np.float64))
        R = p @ self.reach                                             # P(reach n)
        S = p[:, self.it_paths]                                        # P(stop at n)
        s = np.divide(S, R, out=np.zeros_like(S), where=R > 0).clip(0, 1)
        adj = np.log1p(np.expm1(b) * s)                                # log(e^b s + 1 - s)
        out = logp - (adj @ self.reach.T.astype(np.float64)) + b * self.is_it
        return out.astype(np.float32)


def log_softmax(x: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = x.astype(np.float64) / T
    z = z - z.max(1, keepdims=True)
    return (z - np.log(np.exp(z).sum(1, keepdims=True))).astype(np.float32)


def _metrics(y, logp, rel, pnm_paths):
    pred = logp.argmax(1)
    prof = error_profile(y, pred, rel)
    ih, ph, gh = SR.micro_hf1_parts(y, pred, pnm_paths)
    prof["hier_f1"] = SR.micro_hf1_from_parts(ih, ph, gh)
    prof["path_macro_f1_supported"] = prof["macro_f1"]
    return prof


def calibrate_stop_bias(val: dict, test: dict, rel: PathRel, grid=BIAS_GRID,
                        criterion: str = BIAS_CRITERION) -> Dict[str, object]:
    """val/test: dicts with y, raw_path_scores, temperature (stats_r2.load_pred of val__ / test files).
    The validation labels used for the criterion are the paths supported in validation."""
    sb = StopBias(rel)
    T = float(np.asarray(test.get("temperature", 1.0)))
    lv = log_softmax(val["raw_path_scores"], T)
    lt = log_softmax(test["raw_path_scores"], T)
    val_rel = PathRel.__new__(PathRel)
    val_rel.__dict__.update(rel.__dict__)
    val_rel.supported = np.unique(val["y"])
    curve = []
    for b in grid:
        mv = _metrics(val["y"], sb.apply(lv, float(b)), val_rel, rel.pnm)
        mt = _metrics(test["y"], sb.apply(lt, float(b)), rel, rel.pnm)
        curve.append({"bias": float(b), **{f"val_{k}": v for k, v in mv.items()},
                      **{f"test_{k}": v for k, v in mt.items()}})
    curve = pd.DataFrame(curve)
    best = curve.loc[curve[f"val_{criterion}"].idxmax()]
    return {"bias": float(best["bias"]), "curve": curve, "selected": best,
            "baseline": curve.loc[curve["bias"] == 0.0].iloc[0]}


def stop_bias_table(out_dir: str, run_ids: Sequence[str], rel: PathRel, local: Callable[[str], str] = None):
    """For each run with a val__<run>.npz file: selected bias and test metrics before / after."""
    local = local or (lambda f: f)
    rows, curves = [], []
    for rid in run_ids:
        fv = Path(out_dir) / "predictions" / f"val__{rid}.npz"
        ft = Path(out_dir) / "predictions" / f"{rid}.npz"
        if not (fv.exists() and ft.exists()):
            print("  no val/test predictions:", rid); continue
        val, test = SR.load_pred(local(str(fv))), SR.load_pred(local(str(ft)))
        if "raw_path_scores" not in test:
            print("  no raw scores:", rid); continue
        res = calibrate_stop_bias(val, test, rel)
        c = res["curve"].assign(run_id=rid)
        curves.append(c)
        row = {"run_id": rid, "selected_bias": res["bias"]}
        for k in ("exact", "path_macro_f1_supported", "hier_f1", "acc_IT", "acc_leaf", "macro_f1_IT",
                  "over_IT", "under_IT"):
            row[f"{k}_b0"] = res["baseline"][f"test_{k}"]
            row[f"{k}_cal"] = res["selected"][f"test_{k}"]
        rows.append(row)
    return pd.DataFrame(rows), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())
