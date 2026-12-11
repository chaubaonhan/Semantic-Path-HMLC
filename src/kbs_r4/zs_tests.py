"""Paired tests for the unseen-path (class-holdout) runs (Round 3 code, extended for Round 4).

Configurations (file stem controlled_zs__<variant>__k0__split<P>__seed<S>.npz):
    full = gated F+S+A (rev_Fgate), F = gated F only (r4_Fgate_F), FS = gated F+S (r4_Fgate_FS),
    mlp = MLP fusion (semantic_path_hmlc), free = label-free (semantic_path_hmlc_wo_label_semantics)
Metrics: restricted (ZSL) accuracy and AUSUC (held-out group = the 30 test paths, scores from the
stored temperature-scaled probabilities, identical for old and new runs).
Per pair (A - B): mean difference over matched runs; paired document-level randomization test;
cluster bootstrap over held-out paths (2.5 / 5 / 97.5 percentiles); Holm over all tests;
optional non-inferiority decision: 5th percentile > -margin.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

CONFIGS = {
    "full": "rev_Fgate",                                  # gated F + S + A (reference of Round 3)
    "F": "r4_Fgate_F",                                    # gated F only
    "FS": "r4_Fgate_FS",                                  # gated F + S
    "mlp": "semantic_path_hmlc",
    "free": "semantic_path_hmlc_wo_label_semantics",
}
LABELS = {"full": "Gated F+S+A", "F": "Gated F only", "FS": "Gated F+S", "mlp": "MLP fusion",
          "free": "Label-free"}
PAIRS = [("F", "full"), ("FS", "full"), ("F", "free"), ("FS", "free"), ("full", "free")]
MAIN_RUNS = [(3107, 13), (3107, 21), (3107, 42), (4219, 13), (5323, 13)]
EXTRA_RUNS = [(4219, 21), (5323, 21)]


# --------------------------------------------------------------------------- io
def find_file(pred_dir, cfg, split, seed):
    name = f"controlled_zs__{CONFIGS[cfg]}__k0__split{split}__seed{seed}.npz"
    p = os.path.join(pred_dir, name)
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(pred_dir, "**", name), recursive=True)
    return hits[0] if hits else None


def stage(pred_dir, runs, cache_dir="/content/npz_cache", retries=6, configs=None):
    """Copy the needed .npz files from Drive to local disk first (Drive FUSE reads of
    40 MB files can abort mid-way: 'Software caused connection abort'). Verifies size and
    that each copy opens as a valid zip; retries on failure. Returns the local directory."""
    import shutil, time, zipfile
    os.makedirs(cache_dir, exist_ok=True)
    for split, s in runs:
        for c in (configs or CONFIGS):
            src = find_file(pred_dir, c, split, s)
            if src is None:
                print(f"  missing on Drive: {c} protocol {split} seed {s}")
                continue
            dst = os.path.join(cache_dir, os.path.basename(src))
            for attempt in range(1, retries + 1):
                try:
                    if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                        shutil.copyfile(src, dst + ".part")
                        os.replace(dst + ".part", dst)
                    with zipfile.ZipFile(dst) as zf:
                        bad = zf.testzip()
                    if bad is None and os.path.getsize(dst) == os.path.getsize(src):
                        break
                    raise OSError(f"corrupt copy ({bad})")
                except Exception as e:  # noqa: BLE001
                    print(f"  retry {attempt}/{retries} {os.path.basename(src)}: {e}")
                    for f in (dst, dst + ".part"):
                        if os.path.exists(f):
                            os.remove(f)
                    time.sleep(5 * attempt)
            else:
                raise RuntimeError(f"could not copy {src} after {retries} attempts")
        print(f"  staged protocol {split} seed {s}")
    return cache_dir


def load_run(path):
    """Per-document quantities needed for both metrics (float64, sorted by row id)."""
    with np.load(path) as z:
        T = float(z["temperature"])
        held = z["heldout_path_ids"].astype(np.int64)
        ys, ps, rs = z["seen_y_true_path_id"].astype(np.int64), z["seen_probs"], z["seen_row_ids"]
        yu, pu, ru = z["unseen_y_true_path_id"].astype(np.int64), z["unseen_probs"], z["unseen_row_ids"]
        pr = z["unseen_restricted_probs"]
    os_, ou = np.argsort(rs), np.argsort(ru)
    ys, ps, rs = ys[os_], ps[os_], rs[os_]
    yu, pu, ru, pr = yu[ou], pu[ou], ru[ou], pr[ou]
    K = ps.shape[1]
    heldmask = np.zeros(K, bool)
    heldmask[held] = True

    def margins(p, y):
        with np.errstate(divide="ignore"):
            s = T * np.log(p.astype(np.float64))          # scores up to a per-row constant
        s_seen = np.where(heldmask[None, :], -np.inf, s)
        s_un = np.where(heldmask[None, :], s, -np.inf)
        m = s_seen.max(1) - s_un.max(1)                   # best seen - best held-out
        in_seen = ~heldmask[y]
        ok = np.where(in_seen, s_seen.argmax(1) == y, s_un.argmax(1) == y)
        return m, ok

    ms, oks = margins(ps, ys)
    mu, oku = margins(pu, yu)
    # restricted (ZSL) prediction: argmax over the held-out paths only
    pr64 = pr.astype(np.float32)
    if pr64.shape[1] == K:
        zpred = np.where(heldmask[None, :], pr64, -1.0).argmax(1)
    else:                                                  # stored over held-out columns only
        zpred = held[pr64.argmax(1)]
    zok = zpred == yu
    return dict(ms=ms, oks=oks, mu=mu, oku=oku, zok=zok, yu=yu, ys=ys, rs=rs, ru=ru,
                held=held, raw_seen=float(np.mean(ps.astype(np.float32).argmax(1) == ys)))


# ----------------------------------------------------------------------- metric
def ausuc(ms, oks, mu, oku):
    """Area under (seen acc, unseen acc) as the calibration offset gamma varies.
    seen doc correct  iff ok and margin >  gamma
    unseen doc correct iff ok and margin <= gamma"""
    a = np.sort(ms[oks]); b = np.sort(mu[oku])
    g = np.unique(np.concatenate([a, b, [-np.inf, np.inf]]))
    acc_s = (len(a) - np.searchsorted(a, g, side="right")) / max(len(ms), 1)
    acc_u = np.searchsorted(b, g, side="right") / max(len(mu), 1)
    x = acc_s[::-1]; y = acc_u[::-1]                        # increasing seen accuracy
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def metric(run, name, idx_s=None, idx_u=None):
    if name == "zsl":
        z = run["zok"] if idx_u is None else run["zok"][idx_u]
        return float(z.mean())
    ms, oks, mu, oku = run["ms"], run["oks"], run["mu"], run["oku"]
    if idx_s is not None:
        ms, oks = ms[idx_s], oks[idx_s]
    if idx_u is not None:
        mu, oku = mu[idx_u], oku[idx_u]
    return ausuc(ms, oks, mu, oku)


# ------------------------------------------------------------------------ tests
def randomization(runsA, runsB, name, n_perm, rng):
    obs = np.mean([metric(a, name) - metric(b, name) for a, b in zip(runsA, runsB)])
    count = 0
    for _ in range(n_perm):
        d = []
        for a, b in zip(runsA, runsB):
            if name == "zsl":
                sw = rng.random(len(a["zok"])) < 0.5
                za = np.where(sw, b["zok"], a["zok"]); zb = np.where(sw, a["zok"], b["zok"])
                d.append(za.mean() - zb.mean())
            else:
                s1 = rng.random(len(a["ms"])) < 0.5
                s2 = rng.random(len(a["mu"])) < 0.5
                A = (np.where(s1, b["ms"], a["ms"]), np.where(s1, b["oks"], a["oks"]),
                     np.where(s2, b["mu"], a["mu"]), np.where(s2, b["oku"], a["oku"]))
                B = (np.where(s1, a["ms"], b["ms"]), np.where(s1, a["oks"], b["oks"]),
                     np.where(s2, a["mu"], b["mu"]), np.where(s2, a["oku"], b["oku"]))
                d.append(ausuc(*A) - ausuc(*B))
        if abs(np.mean(d)) >= abs(obs) - 1e-12:
            count += 1
    return float(obs), (count + 1) / (n_perm + 1)


def cluster_bootstrap(runsA, runsB, protos, name, n_boot, rng):
    # one resampling plan per protocol, shared by all runs of that protocol and both systems
    by_proto = {}
    for r, p in zip(runsA, protos):
        by_proto.setdefault(p, r)
    out = []
    for _ in range(n_boot):
        plan = {}
        for p, r in by_proto.items():
            paths = r["held"]
            pick = rng.choice(paths, size=len(paths), replace=True)
            idx_u = np.concatenate([np.flatnonzero(r["yu"] == q) for q in pick])
            idx_s = rng.integers(0, len(r["ms"]), len(r["ms"])) if name == "ausuc" else None
            plan[p] = (idx_s, idx_u)
        d = [metric(a, name, *plan[p]) - metric(b, name, *plan[p])
             for a, b, p in zip(runsA, runsB, protos)]
        out.append(np.mean(d))
    return np.percentile(out, [2.5, 5.0, 97.5])


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


# ------------------------------------------------------------------------- main
def analyse(pred_dir, runs=MAIN_RUNS, configs=("full", "F", "FS", "free"), pairs=None, margins=None,
            n_perm_zsl=10000, n_perm_ausuc=2000, n_boot=1000, seed=2026, out_dir=None, tag="", verbose=True):
    """margins: {"zsl": m, "ausuc": m} -> non-inferiority decision for pairs (A, B): lower 5% bound > -m."""
    rng = np.random.default_rng(seed)
    pairs = [p for p in (pairs or PAIRS) if p[0] in configs and p[1] in configs]
    data = {c: [] for c in configs}
    used = []
    for split, s in runs:
        files = {c: find_file(pred_dir, c, split, s) for c in configs}
        if any(v is None for v in files.values()):
            print(f"  skip protocol {split} seed {s}: missing", [c for c, v in files.items() if v is None])
            continue
        loaded = {c: load_run(f) for c, f in files.items()}
        r0 = loaded[configs[0]]
        for c, r in loaded.items():
            assert np.array_equal(r["ru"], r0["ru"]) and np.array_equal(r["rs"], r0["rs"]), \
                f"test rows differ between configurations (protocol {split}, seed {s})"
            assert np.array_equal(np.sort(r["held"]), np.sort(r0["held"])), "held-out paths differ"
        for c in configs:
            data[c].append(loaded[c])
        used.append((split, s))
        if verbose:
            print(f"  protocol {split} seed {s}: {len(r0['ms'])} seen / {len(r0['mu'])} unseen docs")
    protos = [u[0] for u in used]
    summ = []
    for c in configs:
        z = [metric(r, "zsl") for r in data[c]]; a = [metric(r, "ausuc") for r in data[c]]
        summ.append(dict(config=LABELS.get(c, c), key=c, n_runs=len(z), zsl_mean=np.mean(z), zsl_sd=np.std(z, ddof=1),
                         ausuc_mean=np.mean(a), ausuc_sd=np.std(a, ddof=1),
                         raw_seen_acc=np.mean([r["raw_seen"] for r in data[c]])))
    summ = pd.DataFrame(summ)
    rows = []
    for A, B in pairs:
        for name, nperm in (("zsl", n_perm_zsl), ("ausuc", n_perm_ausuc)):
            d, p = randomization(data[A], data[B], name, nperm, rng)
            lo, lo5, hi = cluster_bootstrap(data[A], data[B], protos, name, n_boot, rng)
            per_run = [metric(a, name) - metric(b, name) for a, b in zip(data[A], data[B])]
            row = dict(A=A, B=B, metric=name, delta=d, ci_lo=lo, lower5=lo5, ci_hi=hi, p_rand=p,
                       runs_A_better=int(np.sum(np.array(per_run) > 0)), n_runs=len(per_run))
            if margins:
                row["ni_margin"] = margins[name]
                row["non_inferior"] = bool(lo5 > -margins[name])
            rows.append(row)
            if verbose:
                print(f"  {A} - {B} [{name}]: delta={d:+.4f}  95%CI=[{lo:+.4f}, {hi:+.4f}]  lower5={lo5:+.4f}  p={p:.4f}")
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm"] = holm(res["p_rand"])
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        summ.to_csv(os.path.join(out_dir, f"r4_zs_summary{tag}.csv"), index=False)
        res.to_csv(os.path.join(out_dir, f"r4_zs_tests{tag}.csv"), index=False)
    return summ, res, used


def sentences(res):
    out = []
    for _, r in res.iterrows():
        sig = "significant" if r.p_holm < 0.05 else "not significant"
        out.append(f"{LABELS.get(r.A, r.A)} - {LABELS.get(r.B, r.B)}, {'restricted accuracy' if r.metric == 'zsl' else 'AUSUC'}: "
                   f"{r.delta:+.3f} (95% cluster-bootstrap interval [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}], "
                   f"p_Holm = {r.p_holm:.3g}; A better in {r.runs_A_better}/{r.n_runs} runs) -> {sig}")
    return "\n".join(out)
