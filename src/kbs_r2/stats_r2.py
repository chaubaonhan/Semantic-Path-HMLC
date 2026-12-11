"""Statistics for the Round-2 analyses (CPU only, numpy/scipy/statsmodels).

Covers
* fixed-label macro-F1 (always averaged over the same evaluation label set)
* paired approximate-randomization test on documents, pooled over seeds
  (R1-C5, R2-C2, R2-C7) + Holm correction
* hierarchical bootstrap (seeds x documents), with the round-1 "present-label"
  treatment and the fixed-label treatment, to quantify the shrinkage (R1-C5)
* class-stratified bootstrap (R2-C7 supplementary) and per-path Wilcoxon test
* seed-level paired t / exact sign-flip tests and power analysis (R2-C7)
* GZSL seen/unseen curves, calibrated stacking and AUSUC (R2-C4, R2-C5)
* node-level decoding of BCE baselines (R2-C1)
"""
from __future__ import annotations

from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------
def per_class_f1(y: np.ndarray, pred: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """F1 per label in `labels` (zero_division=0), identical to sklearn's."""
    correct = pred == y
    tp = np.bincount(y[correct], minlength=n_classes).astype(np.float64)
    n_true = np.bincount(y, minlength=n_classes).astype(np.float64)
    n_pred = np.bincount(pred[pred >= 0], minlength=n_classes).astype(np.float64)[:n_classes]
    denom = n_true + n_pred
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1[labels]


def macro_f1_fixed(y, pred, labels, n_classes) -> float:
    return float(per_class_f1(y, pred, labels, n_classes).mean())


def macro_f1_present(y, pred, n_classes) -> float:
    """Round-1 behaviour: sklearn labels=unique(y) of the (resampled) set."""
    labels = np.unique(y)
    return float(per_class_f1(y, pred, labels, n_classes).mean())


def per_example_hf1(y, pred, path_node_matrix: np.ndarray) -> np.ndarray:
    g = path_node_matrix[y]
    p = path_node_matrix[pred]
    inter = np.logical_and(g, p).sum(1).astype(np.float64)
    prec = inter / np.maximum(p.sum(1), 1)
    rec = inter / np.maximum(g.sum(1), 1)
    return np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)


def micro_hf1_parts(y, pred, path_node_matrix):
    """Per-document (|∩|, |pred|, |gold|) so that micro hier-F1 can be resampled."""
    g = path_node_matrix[y]
    p = path_node_matrix[pred]
    return (np.logical_and(g, p).sum(1).astype(np.float64), p.sum(1).astype(np.float64),
            g.sum(1).astype(np.float64))


def micro_hf1_from_parts(inter, npred, ngold) -> float:
    hp = inter.sum() / max(npred.sum(), 1)
    hr = inter.sum() / max(ngold.sum(), 1)
    return float(2 * hp * hr / max(hp + hr, 1e-12))


# ---------------------------------------------------------------------------
# Loading aligned predictions
# ---------------------------------------------------------------------------
def load_pred(npz_path: str) -> Dict[str, np.ndarray]:
    with np.load(npz_path) as z:
        out = {k: z[k] for k in z.files}
    y = out["y_true_path_id"].astype(np.int64)
    if "predicted_path_id" in out:
        pred = out["predicted_path_id"].astype(np.int64)
    elif "probs" in out:
        pred = out["probs"].astype(np.float32).argmax(1)
    else:
        pred = out["raw_path_scores"].astype(np.float32).argmax(1)
    order = np.argsort(out["row_ids"]) if "row_ids" in out else np.arange(len(y))
    res = {"y": y[order], "pred": pred[order],
           "row_ids": out["row_ids"][order] if "row_ids" in out else order}
    for k in ("raw_path_scores", "probs", "temperature") + tuple(
            k for k in out if "node" in k):
        if k in out:
            v = out[k]
            res[k] = v[order] if (hasattr(v, "ndim") and v.ndim >= 1 and len(v) == len(y)) else v
    return res


def stack_model(preds_by_seed: Sequence[Dict[str, np.ndarray]]):
    ys = [p["y"] for p in preds_by_seed]
    rows = [p["row_ids"] for p in preds_by_seed]
    for y, r in zip(ys[1:], rows[1:]):
        assert np.array_equal(y, ys[0]) and np.array_equal(r, rows[0]), "test rows not aligned across seeds"
    return ys[0], np.stack([p["pred"] for p in preds_by_seed])   # (S, N)


# ---------------------------------------------------------------------------
# Paired approximate randomization test (documents, pooled over seeds)
# ---------------------------------------------------------------------------
def paired_randomization_test(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                              labels: np.ndarray, n_classes: int, path_node_matrix: np.ndarray,
                              n_perm: int = 10000, seed: int = 2026,
                              metrics=("exact", "macro_f1", "hier_f1")) -> Dict[str, Dict[str, float]]:
    """H0: models A and B are exchangeable on every test document.

    pred_a, pred_b: (S, N) predictions of the S training seeds on the same N documents.
    Statistic: Δ = mean over seeds of metric(B) − metric(A) (B − A, i.e. "first minus second"
    when called as (second, first)); permutation swaps A/B per DOCUMENT, jointly for all
    seeds. No document is ever removed, so macro-F1 is always averaged over `labels`.
    Two-sided p = (1 + #{|Δ*| ≥ |Δ|}) / (1 + n_perm).
    """
    rng = np.random.default_rng(seed)
    S, N = pred_a.shape
    out = {}
    pnm = path_node_matrix.astype(bool)

    if "exact" in metrics:
        d = ((pred_b == y).astype(np.float64) - (pred_a == y)).mean(0)          # per-doc, seed-avg
        out["exact"] = _signflip_mean(d, n_perm, rng)
    if "hier_f1" in metrics:
        # micro hier-F1 is a ratio → recompute per permutation from per-doc parts
        parts_a = [micro_hf1_parts(y, pred_a[s], pnm) for s in range(S)]
        parts_b = [micro_hf1_parts(y, pred_b[s], pnm) for s in range(S)]

        def stat(swap):
            vals = []
            for s in range(S):
                ia, pa, ga = parts_a[s]
                ib, pb, gb = parts_b[s]
                a = micro_hf1_from_parts(np.where(swap, ib, ia), np.where(swap, pb, pa), ga)
                b = micro_hf1_from_parts(np.where(swap, ia, ib), np.where(swap, pa, pb), gb)
                vals.append(b - a)
            return float(np.mean(vals))
        out["hier_f1"] = _perm_generic(stat, N, n_perm, rng)
    if "macro_f1" in metrics:
        n_true = np.bincount(y, minlength=n_classes).astype(np.float64)
        ca = [(pred_a[s] == y).astype(np.float64) for s in range(S)]
        cb = [(pred_b[s] == y).astype(np.float64) for s in range(S)]

        def f1_from(tp, npred):
            denom = n_true + npred
            f = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
            return f[labels].mean()

        def stat(swap):
            vals = []
            for s in range(S):
                pa = np.where(swap, pred_b[s], pred_a[s])
                pb = np.where(swap, pred_a[s], pred_b[s])
                tpa = np.bincount(y, weights=np.where(swap, cb[s], ca[s]), minlength=n_classes)
                tpb = np.bincount(y, weights=np.where(swap, ca[s], cb[s]), minlength=n_classes)
                npa = np.bincount(pa, minlength=n_classes)[:n_classes].astype(np.float64)
                npb = np.bincount(pb, minlength=n_classes)[:n_classes].astype(np.float64)
                vals.append(f1_from(tpb, npb) - f1_from(tpa, npa))
            return float(np.mean(vals))
        out["macro_f1"] = _perm_generic(stat, N, n_perm, rng)
    return out


def _signflip_mean(d: np.ndarray, n_perm: int, rng) -> Dict[str, float]:
    obs = float(d.mean())
    hits = 0
    chunk = 500
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.choice((-1.0, 1.0), size=(m, d.size))
        null = (signs * d).mean(1)
        hits += int((np.abs(null) >= abs(obs) - 1e-15).sum())
        done += m
    return {"delta": obs, "p": (1 + hits) / (1 + n_perm), "n_perm": n_perm}


def _perm_generic(stat_fn, N, n_perm, rng) -> Dict[str, float]:
    obs = stat_fn(np.zeros(N, dtype=bool))
    hits = 0
    for _ in range(n_perm):
        swap = rng.random(N) < 0.5
        if abs(stat_fn(swap)) >= abs(obs) - 1e-15:
            hits += 1
    return {"delta": obs, "p": (1 + hits) / (1 + n_perm), "n_perm": n_perm}


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
# Bootstraps
# ---------------------------------------------------------------------------
def hierarchical_bootstrap(y, pred_a, pred_b, n_classes, labels, path_node_matrix,
                           n_boot=2000, seed=2026, label_mode="present", stratified=False):
    """Δ = B − A. Resample seeds (with replacement) and documents jointly.

    label_mode="present": macro over labels present in the replicate (round-1 behaviour,
                          shrinks towards 0); "fixed": always over `labels` (absent → F1=0).
    stratified=True: resample documents within each gold class (class counts fixed).
    """
    rng = np.random.default_rng(seed)
    S, N = pred_a.shape
    pnm = path_node_matrix.astype(bool)
    parts_a = [micro_hf1_parts(y, pred_a[s], pnm) for s in range(S)]
    parts_b = [micro_hf1_parts(y, pred_b[s], pnm) for s in range(S)]
    if stratified:
        by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    res = {"exact": [], "macro_f1": [], "hier_f1": []}
    for _ in range(n_boot):
        seeds = rng.integers(0, S, S)
        if stratified:
            idx = np.concatenate([c[rng.integers(0, len(c), len(c))] for c in by_class])
        else:
            idx = rng.integers(0, N, N)
        yy = y[idx]
        ex, ma, hi = [], [], []
        for s in seeds:
            a, b = pred_a[s][idx], pred_b[s][idx]
            ex.append((b == yy).mean() - (a == yy).mean())
            if label_mode == "present":
                ma.append(macro_f1_present(yy, b, n_classes) - macro_f1_present(yy, a, n_classes))
            else:
                ma.append(macro_f1_fixed(yy, b, labels, n_classes) - macro_f1_fixed(yy, a, labels, n_classes))
            ia, pa, ga = (v[idx] for v in parts_a[s])
            ib, pb, gb = (v[idx] for v in parts_b[s])
            hi.append(micro_hf1_from_parts(ib, pb, gb) - micro_hf1_from_parts(ia, pa, ga))
        res["exact"].append(np.mean(ex))
        res["macro_f1"].append(np.mean(ma))
        res["hier_f1"].append(np.mean(hi))
    obs = point_deltas(y, pred_a, pred_b, n_classes, labels, pnm)
    out = {}
    for k, v in res.items():
        v = np.asarray(v)
        lo, hi_ = np.quantile(v, [0.025, 0.975])
        out[k] = {"delta": obs[k], "ci_low": float(lo), "ci_high": float(hi_),
                  "boot_mean": float(v.mean()), "midpoint_over_delta":
                  float(((lo + hi_) / 2) / obs[k]) if obs[k] != 0 else np.nan}
    return out


def point_deltas(y, pred_a, pred_b, n_classes, labels, path_node_matrix):
    S = pred_a.shape[0]
    pnm = path_node_matrix.astype(bool)
    ex = np.mean([(pred_b[s] == y).mean() - (pred_a[s] == y).mean() for s in range(S)])
    ma = np.mean([macro_f1_fixed(y, pred_b[s], labels, n_classes) - macro_f1_fixed(y, pred_a[s], labels, n_classes)
                  for s in range(S)])
    hi = np.mean([micro_hf1_from_parts(*micro_hf1_parts(y, pred_b[s], pnm))
                  - micro_hf1_from_parts(*micro_hf1_parts(y, pred_a[s], pnm)) for s in range(S)])
    return {"exact": float(ex), "macro_f1": float(ma), "hier_f1": float(hi)}


def per_path_wilcoxon(y, pred_a, pred_b, labels, n_classes):
    fa = np.mean([per_class_f1(y, pred_a[s], labels, n_classes) for s in range(pred_a.shape[0])], 0)
    fb = np.mean([per_class_f1(y, pred_b[s], labels, n_classes) for s in range(pred_b.shape[0])], 0)
    d = fb - fa
    nz = d[d != 0]
    if nz.size == 0:
        return {"median_delta": 0.0, "p": 1.0, "n_nonzero": 0, "n_paths": int(d.size)}
    r = stats.wilcoxon(fb, fa, zero_method="wilcox", alternative="two-sided")
    return {"mean_delta": float(d.mean()), "median_delta": float(np.median(d)), "p": float(r.pvalue),
            "n_nonzero": int(nz.size), "n_paths": int(d.size), "n_better": int((d > 0).sum()),
            "n_worse": int((d < 0).sum())}


# ---------------------------------------------------------------------------
# Seed-level tests and power
# ---------------------------------------------------------------------------
def seed_level_tests(delta_per_seed: Sequence[float]) -> Dict[str, float]:
    d = np.asarray(delta_per_seed, dtype=float)
    n = d.size
    t = stats.ttest_1samp(d, 0.0)
    flips = np.array(list(product((-1, 1), repeat=n)))
    null = (flips * d).mean(1)
    p_exact = float((np.abs(null) >= abs(d.mean()) - 1e-15).mean())
    sd = d.std(ddof=1) if n > 1 else np.nan
    tc = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    return {"n_seeds": n, "mean": float(d.mean()), "sd": float(sd),
            "t_ci_low": float(d.mean() - tc * sd / np.sqrt(n)),
            "t_ci_high": float(d.mean() + tc * sd / np.sqrt(n)),
            "t_p": float(t.pvalue), "signflip_exact_p": p_exact,
            "signflip_min_possible_p": 2.0 / 2 ** n}


def min_detectable_difference(sd_a, sd_b, n_seeds, rho=0.0, alpha=0.05, power=0.8):
    from statsmodels.stats.power import TTestPower
    sd = np.sqrt(sd_a ** 2 + sd_b ** 2 - 2 * rho * sd_a * sd_b)
    d = TTestPower().solve_power(effect_size=None, nobs=n_seeds, alpha=alpha, power=power)
    return float(d * sd)


def seeds_needed(delta, sd_a, sd_b, rho=0.0, alpha=0.05, power=0.8):
    from statsmodels.stats.power import TTestPower
    sd = np.sqrt(sd_a ** 2 + sd_b ** 2 - 2 * rho * sd_a * sd_b)
    return float(TTestPower().solve_power(effect_size=delta / sd, nobs=None, alpha=alpha, power=power))


def welch_from_summary(m1, s1, m2, s2, n=3):
    return float(stats.ttest_ind_from_stats(m1, s1, n, m2, s2, n, equal_var=False).pvalue)


# ---------------------------------------------------------------------------
# GZSL: calibrated stacking & AUSUC  (Chao et al., 2016)
# ---------------------------------------------------------------------------
def _best(scores, mask_cols):
    sub = np.where(mask_cols[None, :], scores, -np.inf)
    return sub.max(1), sub.argmax(1)


def gzsl_margins(scores: np.ndarray, y: np.ndarray, seen_paths: np.ndarray):
    """For each doc: m = best_seen − best_unseen, and whether the within-group argmax is y.
    With seen logits shifted by −γ, a SEEN doc is correct iff in-group-correct and γ ≤ m;
    an UNSEEN doc is correct iff in-group-correct and γ > m."""
    s_max, s_arg = _best(scores, seen_paths)
    u_max, u_arg = _best(scores, ~seen_paths)
    m = s_max - u_max
    in_seen = seen_paths[y]
    ok = np.where(in_seen, s_arg == y, u_arg == y)
    return m, ok, in_seen


def acc_curve(m_seen, ok_seen, m_unseen, ok_unseen, gammas):
    gammas = np.asarray(gammas)
    ms = np.sort(m_seen[ok_seen])
    mu = np.sort(m_unseen[ok_unseen])
    seen_acc = (len(ms) - np.searchsorted(ms, gammas, side="left")) / max(len(m_seen), 1)  # γ ≤ m
    unseen_acc = np.searchsorted(mu, gammas, side="left") / max(len(m_unseen), 1)          # m < γ
    return seen_acc, unseen_acc


def ausuc(seen_scores, seen_y, unseen_scores, unseen_y, seen_paths) -> Dict[str, float]:
    ms, oks, _ = gzsl_margins(seen_scores, seen_y, seen_paths)
    mu, oku, _ = gzsl_margins(unseen_scores, unseen_y, seen_paths)
    finite = np.concatenate([ms[np.isfinite(ms)], mu[np.isfinite(mu)]])
    grid = np.unique(np.concatenate([finite, finite + 1e-9]))
    lo = (grid.min() - 1.0) if grid.size else -1.0
    hi = (grid.max() + 1.0) if grid.size else 1.0
    gammas = np.concatenate([[-np.inf, lo], grid, [hi, np.inf]])
    sa, ua = acc_curve(ms, oks, mu, oku, gammas)
    order = np.argsort(ua, kind="stable")
    area = float(np.trapezoid(sa[order], ua[order]) if hasattr(np, "trapezoid") else np.trapz(sa[order], ua[order]))
    return {"ausuc": area, "seen_acc_gamma0": float(acc_curve(ms, oks, mu, oku, [0.0])[0][0]),
            "unseen_acc_gamma0": float(acc_curve(ms, oks, mu, oku, [0.0])[1][0]),
            "frac_nonfinite_margin_unseen": float((~np.isfinite(mu)).mean()),
            "frac_nonfinite_margin_seen": float((~np.isfinite(ms)).mean())}


def calibrated_stacking(val_seen, dev_unseen, test_seen, test_unseen, seen_paths) -> Dict[str, float]:
    """Each argument is (scores, y). γ maximises H(seen acc on seen-val, GZSL acc on unseen-dev)."""
    ms, oks, _ = gzsl_margins(*val_seen, seen_paths)
    mu, oku, _ = gzsl_margins(*dev_unseen, seen_paths)
    cand = np.unique(np.concatenate([ms[np.isfinite(ms)], mu[np.isfinite(mu)]]))
    gammas = np.concatenate([[0.0], cand, cand + 1e-6])
    sa, ua = acc_curve(ms, oks, mu, oku, gammas)
    h = np.where(sa + ua > 0, 2 * sa * ua / np.maximum(sa + ua, 1e-12), 0)
    g = float(gammas[int(np.argmax(h))])
    ts, tos, _ = gzsl_margins(*test_seen, seen_paths)
    tu, tou, _ = gzsl_margins(*test_unseen, seen_paths)
    tsa, tua = acc_curve(ts, tos, tu, tou, [g])
    H = 2 * tsa[0] * tua[0] / max(tsa[0] + tua[0], 1e-12)
    return {"gamma": g, "cal_seen_acc": float(tsa[0]), "cal_unseen_gzsl_acc": float(tua[0]), "cal_H": float(H)}


def true_minus_best_seen(scores: np.ndarray, y: np.ndarray, seen_paths: np.ndarray) -> np.ndarray:
    """Margin of the TRUE (held-out) path below the best seen path, per unseen document."""
    s_max, _ = _best(scores, seen_paths)
    return scores[np.arange(len(y)), y] - s_max


def scores_from_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Recover raw scores (up to a per-row constant) from temperature-scaled probabilities.
    float16 probabilities that underflowed to 0 become −inf."""
    with np.errstate(divide="ignore"):
        return float(temperature) * np.log(probs.astype(np.float64))


# ---------------------------------------------------------------------------
# Node-level decoding of BCE baselines (R2-C1)
# ---------------------------------------------------------------------------
def node_decodings(node_logits: np.ndarray, path_node_matrix: np.ndarray, taxonomy) -> Dict[str, np.ndarray]:
    """Returns predicted node-indicator matrices (N x n_nodes) and path ids (−1 = invalid set).

    threshold : nodes with sigmoid ≥ 0.5 (native multi-label decoding)
    top_down  : from the root, descend to the highest-scoring child while its sigmoid ≥ 0.5;
                stop otherwise. Invalid if the stopping node is not a valid terminal path.
    path_sum  : argmax over valid paths of the summed node logits (= most likely valid set
                under independent sigmoids).
    """
    pnm = path_node_matrix.astype(bool)
    N, n_nodes = node_logits.shape
    key = {tuple(np.flatnonzero(row)): pid for pid, row in enumerate(pnm)}

    thr = node_logits >= 0.0
    thr_ids = np.array([key.get(tuple(np.flatnonzero(r)), -1) for r in thr], dtype=np.int64)

    # top-down
    children = {}
    for node in taxonomy.nodes:
        kids = taxonomy.children.get(node, [])
        children[node] = [taxonomy.node_to_id[c] - 1 for c in kids]
    id_to_node = {taxonomy.node_to_id[n] - 1: n for n in taxonomy.nodes[1:]}
    td = np.zeros_like(thr)
    td_ids = np.full(N, -1, dtype=np.int64)
    for i in range(N):
        node = tuple()
        while True:
            kids = children.get(node, [])
            if not kids:
                break
            best = max(kids, key=lambda c: node_logits[i, c])
            if node_logits[i, best] < 0.0:
                break
            td[i, best] = True
            node = id_to_node[best]
        td_ids[i] = taxonomy.path_to_id.get(node, -1) if node else -1

    ps = node_logits.astype(np.float32) @ pnm.T.astype(np.float32)
    ps_ids = ps.argmax(1)
    return {"threshold": (thr, thr_ids), "top_down": (td, td_ids), "path_sum": (pnm[ps_ids], ps_ids)}


def node_level_metrics(y: np.ndarray, pred_nodes: np.ndarray, pred_ids: np.ndarray,
                       path_node_matrix: np.ndarray, labels: np.ndarray, n_paths: int) -> Dict[str, float]:
    from sklearn.metrics import f1_score
    pnm = path_node_matrix.astype(bool)
    gold = pnm[y]
    out = {
        "node_micro_f1": float(f1_score(gold, pred_nodes, average="micro", zero_division=0)),
        "node_macro_f1_all": float(f1_score(gold, pred_nodes, average="macro", zero_division=0)),
    }
    present = gold.any(0)
    out["node_macro_f1_test_nodes"] = float(
        f1_score(gold[:, present], pred_nodes[:, present], average="macro", zero_division=0))
    out["exact_accuracy"] = float((pred_ids == y).mean())
    out["path_macro_f1_sup"] = macro_f1_fixed(y, np.where(pred_ids >= 0, pred_ids, n_paths), labels, n_paths + 1)
    out["pct_invalid"] = float(100 * (pred_ids < 0).mean())
    return out


# ---------------------------------------------------------------------------
# Variance decomposition for the hold-out protocols (R2-C4)
# ---------------------------------------------------------------------------
def protocol_seed_decomposition(df: pd.DataFrame, value_col: str, protocol_col="protocol") -> Dict[str, float]:
    """Unbalanced one-way random-effects ANOVA (method of moments), protocols as groups,
    seeds as replicates. Negative variance estimates are truncated at 0."""
    g = df.groupby(protocol_col)[value_col]
    k = g.ngroups
    n_i = g.size().to_numpy().astype(float)
    N = n_i.sum()
    means = g.mean().to_numpy()
    grand = df[value_col].mean()
    ssb = float((n_i * (means - grand) ** 2).sum())
    ssw = float(((df[value_col] - g.transform("mean")) ** 2).sum())
    msb = ssb / max(k - 1, 1)
    msw = ssw / max(N - k, 1)
    n0 = (N - (n_i ** 2).sum() / N) / max(k - 1, 1)
    var_p = max((msb - msw) / n0, 0.0)
    return {"n_runs": int(N), "n_protocols": int(k), "sd_between_protocol": float(np.sqrt(var_p)),
            "sd_within_protocol_seed": float(np.sqrt(msw)), "grand_mean": float(grand)}
