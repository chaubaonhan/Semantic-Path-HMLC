"""Concern 4 analysis (CPU): E12 same-code comparison, E13 dev-only calibration, E14 strict
insertion, E15 temporal emergence. Rules: kbs_r4/prereg_c4.py (fixed before results).

python -m kbs_r4.c4_analysis --pred <dir> [--pred <dir> ...] --out <dir> [--boot 1000]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from kbs_r4 import prereg as P
from kbs_r4 import prereg_c4 as P4
from kbs_r4 import zs_tests as Z

MAIN = [tuple(x) for x in P.ZS_RUNS]
VARS = {  # key -> file variant
    "FS": "r4_Fgate_FS", "FSA": "r4_Fgate_FSA", "F": "r4_Fgate_F",
    "mlp": "r4_mlp", "free": "r4_free",
    "sFS_parent": "r4s_FS_parent", "sFS_zero": "r4s_FS_zero",
    "smlp_parent": "r4s_mlp_parent", "smlp_zero": "r4s_mlp_zero",
    "sfree_parent": "r4s_free_parent", "sfree_zero": "r4s_free_zero",
}
LABEL = {"FS": "Gated F+S (final)", "mlp": "MLP fusion", "free": "Label-free",
         "sFS": "Gated F+S, strict", "smlp": "MLP fusion, strict", "sfree": "Label-free, strict"}


def index_files(dirs):
    out = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True):
            out.setdefault(os.path.basename(p), p)
    return out


def zs_name(variant, split, seed):
    return f"controlled_zs__{variant}__k0__split{split}__seed{seed}.npz"


# ------------------------------------------------------------------ calibration (E13)
def _logp(scores, T):
    s = scores.astype(np.float64) / T
    return s - np.logaddexp.reduce(s, axis=1, keepdims=True)


def load_cal(path):
    with np.load(path) as z:
        need = ("seen_scores", "unseen_scores", "seen_val_scores", "unseen_dev_scores")
        if not all(k in z for k in need):
            return None
        T = float(z["temperature"])
        d = dict(T=T, test_ids=z["heldout_path_ids"].astype(np.int64), dev_ids=z["dev_path_ids"].astype(np.int64),
                 ys=z["seen_y_true_path_id"].astype(np.int64), yu=z["unseen_y_true_path_id"].astype(np.int64),
                 yv=z["seen_val_y"].astype(np.int64), yd=z["unseen_dev_y"].astype(np.int64),
                 ss=_logp(z["seen_scores"], T), su=_logp(z["unseen_scores"], T),
                 sv=_logp(z["seen_val_scores"], T), sd=_logp(z["unseen_dev_scores"], T))
    K = d["ss"].shape[1]
    U = np.zeros(K, bool)
    U[d["test_ids"]] = True
    U[d["dev_ids"]] = True
    d["U"] = U
    return d


def _acc(s, y, gamma, U, k=1):
    adj = s - gamma * (~U)[None, :]
    if k == 1:
        return adj.argmax(1) == y
    top = np.argpartition(-adj, k - 1, axis=1)[:, :k]
    return (top == y[:, None]).any(1)


def hmean(a, b):
    return 2 * a * b / max(a + b, 1e-12)


def _margin_ok(s, y, U):
    """best-seen minus best-unseen margin and whether the within-group argmax is the gold path.
    With seen scores shifted by -gamma: a document is correct iff ok and
    (gold seen and margin - gamma > 0) or (gold unseen and margin - gamma <= 0)  [argmax tie -> first]."""
    sS = np.where(U[None, :], -np.inf, s)
    sU = np.where(U[None, :], s, -np.inf)
    m = sS.max(1) - sU.max(1)
    gold_u = U[y]
    ok = np.where(gold_u, sU.argmax(1) == y, sS.argmax(1) == y)
    return m, ok, gold_u


def _acc_curve(m, ok, gold_u, grid):
    # correct(g) = ok & ((~gold_u & m > g) | (gold_u & m <= g)), vectorised over the grid
    ms, mu = np.sort(m[ok & ~gold_u]), np.sort(m[ok & gold_u])
    seen_c = len(ms) - np.searchsorted(ms, grid, side="right")
    un_c = np.searchsorted(mu, grid, side="right")
    return seen_c, un_c


def choose_gamma(d):
    grid = np.linspace(*P4.GAMMA_GRID)
    if len(d["yd"]) == 0:
        return 0.0
    mv, okv, gv = _margin_ok(d["sv"], d["yv"], d["U"])
    md, okd, gd = _margin_ok(d["sd"], d["yd"], d["U"])
    if gv.any() or (~gd).any():
        raise RuntimeError("seen-validation docs must have seen gold paths and dev docs unseen gold paths")
    sv, _ = _acc_curve(mv, okv, gv, grid)
    _, ud = _acc_curve(md, okd, gd, grid)
    a, b = sv / len(d["yv"]), ud / len(d["yd"])
    h = np.where(a + b > 0, 2 * a * b / np.maximum(a + b, 1e-12), 0.0)
    return float(grid[int(np.argmax(h))])


def calib_row(d):
    g = choose_gamma(d)
    r = {"gamma_dev": g}
    for tag, gg in (("raw", 0.0), ("cal", g)):
        s = _acc(d["ss"], d["ys"], gg, d["U"]).mean()
        u = _acc(d["su"], d["yu"], gg, d["U"]).mean()
        r.update({f"{tag}_seen": s, f"{tag}_unseen": u, f"{tag}_H": hmean(s, u),
                  f"{tag}_unseen_top3": _acc(d["su"], d["yu"], gg, d["U"], 3).mean(),
                  f"{tag}_unseen_top5": _acc(d["su"], d["yu"], gg, d["U"], 5).mean()})
    restricted = np.where(np.isin(np.arange(d["su"].shape[1]), d["test_ids"])[None, :], d["su"], -np.inf)
    r["zsl"] = float((restricted.argmax(1) == d["yu"]).mean())
    dev_res = np.where(np.isin(np.arange(d["sd"].shape[1]), d["dev_ids"])[None, :], d["sd"], -np.inf)
    r["dev_zsl"] = float((dev_res.argmax(1) == d["yd"]).mean()) if len(d["yd"]) else np.nan
    return r


def calib_docs(d):
    """Per-document correctness after dev-chosen calibration (for paired cluster bootstrap)."""
    g = choose_gamma(d)
    return dict(seen=_acc(d["ss"], d["ys"], g, d["U"]), unseen=_acc(d["su"], d["yu"], g, d["U"]),
                raw_unseen=_acc(d["su"], d["yu"], 0.0, d["U"]), yu=d["yu"], held=d["test_ids"])


def calib_boot(docsA, docsB, protos, n_boot, rng):
    """Cluster bootstrap over held-out paths (seen docs resampled iid) for calibrated
    unseen accuracy and H differences, averaged over matched runs."""
    first = {}
    for r, p in zip(docsA, protos):
        first.setdefault(p, r)
    res = {"cal_unseen": [], "cal_H": []}
    def stat(a, b, iu, isn):
        ua, ub = a["unseen"][iu].mean(), b["unseen"][iu].mean()
        sa, sb = a["seen"][isn].mean(), b["seen"][isn].mean()
        return ua - ub, hmean(sa, ua) - hmean(sb, ub)
    for _ in range(n_boot):
        plan = {}
        for p, r in first.items():
            pick = rng.choice(r["held"], size=len(r["held"]), replace=True)
            iu = np.concatenate([np.flatnonzero(r["yu"] == q) for q in pick])
            isn = rng.integers(0, len(r["seen"]), len(r["seen"]))
            plan[p] = (iu, isn)
        v = np.mean([stat(a, b, *plan[p]) for a, b, p in zip(docsA, docsB, protos)], axis=0)
        res["cal_unseen"].append(v[0]); res["cal_H"].append(v[1])
    out = {}
    for k, vals in res.items():
        out[k] = np.percentile(vals, [2.5, 5, 97.5])
    return out


# ------------------------------------------------------------------ driver
def controlled_block(files, keys, pairs, runs, out, tag, n_boot, margins=None):
    tmp = Z.CONFIGS.copy()
    try:
        Z.CONFIGS.clear(); Z.CONFIGS.update({k: VARS[k] for k in keys})
        Z.LABELS.update({k: k for k in keys})
        # zs_tests looks files up in one directory tree; stage symlink-free lookup via a dict
        orig_find = Z.find_file
        Z.find_file = lambda pred_dir, c, split, seed: files.get(zs_name(VARS[c], split, seed))
        summ, tests, used = Z.analyse(None, runs=runs, configs=tuple(keys), pairs=pairs, margins=margins,
                                      n_boot=n_boot, out_dir=out, tag=tag, verbose=False)
    finally:
        Z.find_file = orig_find
        Z.CONFIGS.clear(); Z.CONFIGS.update(tmp)
    # calibration (E13) on the same runs
    cal_rows, docs = [], {k: [] for k in keys}
    for split, seed in used:
        for k in keys:
            d = load_cal(files[zs_name(VARS[k], split, seed)])
            if d is None:
                continue
            cal_rows.append({"key": k, "split": split, "seed": seed, **calib_row(d)})
            docs[k].append(calib_docs(d))
            del d
    cal = pd.DataFrame(cal_rows)
    if len(cal):
        cal.to_csv(os.path.join(out, f"r4_c4_calibration_runs{tag}.csv"), index=False)
        agg = cal.drop(columns=["split", "seed"]).groupby("key").agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg.to_csv(os.path.join(out, f"r4_c4_calibration_summary{tag}.csv"))
    rng = np.random.default_rng(2026)
    protos = [u[0] for u in used]
    rows = []
    for A, B in pairs:
        if len(docs[A]) == len(used) and len(docs[B]) == len(used):
            ci = calib_boot(docs[A], docs[B], protos, n_boot, rng)
            for k, (lo, lo5, hi) in ci.items():
                delta = np.mean([(a["unseen"].mean() - b["unseen"].mean()) if k == "cal_unseen" else
                                 (hmean(a["seen"].mean(), a["unseen"].mean()) - hmean(b["seen"].mean(), b["unseen"].mean()))
                                 for a, b in zip(docs[A], docs[B])])
                rows.append(dict(A=A, B=B, metric=k, delta=delta, ci_lo=lo, lower5=lo5, ci_hi=hi))
    pd.DataFrame(rows).to_csv(os.path.join(out, f"r4_c4_calibration_tests{tag}.csv"), index=False)
    return summ, tests, cal, used


def choose_init(files, base, runs):
    vals = {}
    for init in ("parent", "zero"):
        v = []
        for split, seed in runs:
            p = files.get(zs_name(f"{base}_{init}", split, seed))
            if p is None:
                return None
            d = load_cal(p)
            v.append(calib_row(d)["dev_zsl"])
        vals[init] = float(np.mean(v))
    best = max(vals, key=lambda k: (vals[k], k == P4.INIT_TIE))
    return best, vals


def temporal_block(files, out, n_boot):
    rows, docs = [], {}
    chosen = {}
    for cfg in ("FS", "mlp", "free"):
        dev = {}
        for init in ("parent", "zero"):
            ds = [files.get(f"temporal__r4t_{cfg}_{init}__seed{s}.npz") for s in (13, 21, 42)]
            if any(x is None for x in ds):
                break
            dev[init] = np.mean([calib_row(load_cal(x))["dev_zsl"] for x in ds])
        if len(dev) < 2:
            continue
        init = max(dev, key=lambda k: (dev[k], k == P4.INIT_TIE))
        chosen[cfg] = dict(init=init, dev_zsl=dev)
        docs[cfg] = []
        for s in (13, 21, 42):
            d = load_cal(files[f"temporal__r4t_{cfg}_{init}__seed{s}.npz"])
            rows.append({"key": cfg, "init": init, "seed": s, **calib_row(d)})
            docs[cfg].append(calib_docs(d))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "r4_c4_E15_runs.csv"), index=False)
    rng = np.random.default_rng(2026)
    tests = []
    for A, B in (("FS", "mlp"), ("FS", "free"), ("mlp", "free")):
        if A in docs and B in docs:
            ci = calib_boot(docs[A], docs[B], ["t"] * 3, n_boot, rng)
            for k, (lo, lo5, hi) in ci.items():
                tests.append(dict(A=A, B=B, metric=k, ci_lo=lo, lower5=lo5, ci_hi=hi))
    pd.DataFrame(tests).to_csv(os.path.join(out, "r4_c4_E15_tests.csv"), index=False)
    json.dump(chosen, open(os.path.join(out, "r4_c4_E15_init.json"), "w"), indent=2)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--only", default="E12,E14,E15")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = index_files(a.pred)
    only = set(a.only.split(","))
    have = lambda k: all(zs_name(VARS[k], s, t) in files for s, t in MAIN)
    if "E12" in only and have("FS") and have("mlp") and have("free"):
        print("E12 + E13 (controlled, same code)")
        controlled_block(files, ["FS", "mlp", "free"], [("FS", "mlp"), ("FS", "free"), ("mlp", "free")],
                         MAIN, a.out, "_E12", a.boot, margins=P.ZS_NI_MARGIN)
    if "E14" in only:
        inits = {}
        for base in ("sFS", "smlp", "sfree"):
            r = choose_init(files, VARS[f"{base}_parent"].rsplit("_", 1)[0], MAIN)
            if r:
                inits[base] = r
        json.dump(inits, open(os.path.join(a.out, "r4_c4_E14_init.json"), "w"), indent=2)
        if len(inits) == 3:
            print("E14 strict insertion, inits chosen on dev:", inits)
            for base, (init, _) in inits.items():
                VARS[base] = VARS[f"{base}_{init}"]
            keys = ["sFS", "smlp", "sfree", "FS"]
            controlled_block(files, keys, [("sFS", "smlp"), ("sFS", "sfree"), ("smlp", "sfree"), ("sFS", "FS")],
                             MAIN, a.out, "_E14", a.boot, margins=P.ZS_NI_MARGIN)
    if "E15" in only:
        r = temporal_block(files, a.out, a.boot)
        print("E15", "done" if r is not None else "missing files")


if __name__ == "__main__":
    main()
