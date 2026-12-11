"""Round-4 revision runner (KNOSYS-D-26-22287, Reviewer #4, Concerns 2 and 4).

Originally run as ``run_kbs.py`` on rented GPU machines; only the input/output paths
were made configurable for this repository. Model code, seeds, splits, epochs,
batch protocol and decision rules are unchanged (see src/kbs_r4/prereg*.py).

Paths (CLI flags of the other scripts are not used here; set environment variables):
    SPHMLC_DATA_PATH        parquet with the BN_VNNews1072 article texts (not distributed)
    SPHMLC_TOKEN_CACHE_DIR  directory with phobert-base-v2__L256.pt/.meta.json (scripts/01_tokenize_cache.py)
    SPHMLC_OUTPUT_DIR       output root (default ./outputs_r4)
    SPHMLC_SKIP_SIZE_CHECK  set to 1 to skip the byte-size check of the study's own input files

Commands:
    a-train / a-analyse     Concern 2, controlled unseen-path runs of F, F+S, F+S+A (5 + 2 runs)
    b-train / b-profile / b-analyse
                            Concern 2, six supervised configurations x 5 seeds, cost profile, TOST + S x A factorial
    c4-train --queue Q      Concern 4 GPU queue (E12 same-code reruns, E14 strict insertion, E15 temporal split)
CPU analyses: python -m kbs_r4.c4_analysis, python -m kbs_r4.c3_final_fs, kbs_r4.runs_c3 / stop_diag / posthoc_la.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SPHMLC_OUTPUT_DIR", REPO / "outputs_r4")).resolve()
SOURCE = REPO / "src"
DATA = Path(os.environ.get("SPHMLC_DATA_PATH", REPO / "data" / "dataset.parquet"))
CACHE = Path(os.environ.get("SPHMLC_TOKEN_CACHE_DIR", REPO / "token_cache"))
OUT = ROOT
STATS = OUT / "stats"
TMP = OUT / "scratch"
A_OUT, B_OUT = OUT / "A", OUT / "B"
SIZES = {"train": 347577, "val": 43453, "test": 43448}
PRESETS = {
    "F": "sph_gated_F", "FS": "sph_gated_FS", "FA": "sph_gated_FA",
    "FULL": "sph_gated", "FREE": "sph_none", "PATH": "path_hmlc",
}
B_NAMES = {k: f"r4c2b_{k.lower()}" for k in PRESETS}

def check_files():
    # Byte sizes of the study's own inputs; set SPHMLC_SKIP_SIZE_CHECK=1 for other copies.
    strict = os.environ.get("SPHMLC_SKIP_SIZE_CHECK") != "1"
    needed = {
        DATA: 804297396 if strict else None,
        CACHE / "phobert-base-v2__L256.pt": 556134357 if strict else None,
        CACHE / "phobert-base-v2__L256.meta.json": 510 if strict else None,
        SOURCE / "semantic_path_hmlc" / "pipeline.py": None,
    }
    bad = [str(p) for p, size in needed.items()
           if not p.is_file() or (size is not None and p.stat().st_size != size)]
    if bad:
        raise SystemExit("Missing input file(s) or unexpected size: " + ", ".join(bad) +
                         ". See 'Round-4 revision experiments' in README.md.")
    OUT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(OUT).free / 2**30
    print(f"Inputs OK | {free:.1f} GiB free", flush=True)

def setup(gpu_required=True, micro_batch=None):
    check_files()
    sys.path.insert(0, str(SOURCE))
    os.environ["KBS_DRIVE_ROOT"] = str(OUT)
    os.environ.setdefault("HF_HOME", str(OUT / "hf_cache"))
    for d in (A_OUT, B_OUT, STATS, TMP, OUT / "round2"):
        d.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    from kbs_r2 import settings as S
    from kbs_r2.colab import bn_state
    from kbs_r4 import prereg as P, runs_r4 as RR
    if gpu_required and not torch.cuda.is_available():
        raise RuntimeError("No GPU found; check nvidia-smi and the PyTorch installation.")
    S.DATA_PATH, S.TOKEN_CACHE_DIR = str(DATA), str(CACHE)
    S.LOCAL_DIR, S.R2_OUTPUT_DIR = str(TMP), str(OUT / "round2")
    S.EXISTING_OUTPUT_DIR = str(OUT)  # as in the original layout (<root>/outputs)
    RR.MR.SPH_PRESETS[PRESETS["FA"]] = dict(
        label_injection="gated", use_semantic_fusion=False, use_semantic_loss=True)
    state = bn_state(epochs=12, effective_batch=512)
    cfg, tax = state["cfg"], state["tax"]
    if micro_batch is not None:
        if micro_batch <= 0 or 512 % micro_batch:
            raise ValueError("--micro-batch must be a positive divisor of 512.")
        cfg.batch_size, cfg.grad_accum_steps = micro_batch, 512 // micro_batch
        cfg.eval_batch_size = min(512, micro_batch * 2)
    if state["df"][state["split_col"]].value_counts().to_dict() != SIZES or len(tax.paths) != 981:
        raise RuntimeError("Split/taxonomy do not match the paper (347,577/43,453/43,448 documents, 981 paths).")
    print(f"{torch.__version__=} {transformers.__version__=} | "
          f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | "
          f"981 paths | batch={cfg.batch_size} x {cfg.grad_accum_steps} "
          f"| dataset fingerprint={state['dataset_fingerprint']}", flush=True)
    return state, RR, P

@contextmanager
def variants(rr, overrides):
    old = rr.VARIANT.copy()
    try:
        rr.VARIANT.update(overrides)
        yield
    finally:
        rr.VARIANT.clear()
        rr.VARIANT.update(old)

def train_a(state, rr, p):
    from semantic_path_hmlc.zero_shot import build_controlled_protocol
    cfg = state["cfg"]
    specs = list(p.ZS_RUNS) + list(p.ZS_RUNS_EXTRA)
    with variants(rr, {"sph_gated": "r4_Fgate_FSA"}):
        for split in sorted({x for x, _ in specs}):
            cfg.controlled_split_seed = split
            protocol = build_controlled_protocol(
                state["df"], state["tax"], cfg, state["split_col"],
                str(A_OUT / f"r4_controlled_{split}"))
            for pr, seed in specs:
                if pr == split:
                    for key in ("F", "FS", "FULL"):
                        rr.controlled_run(PRESETS[key], protocol, state, seed=seed,
                                          out_dir=str(A_OUT), local_dir=str(TMP / "a"),
                                          epochs=5, patience=2)
    print("DONE: phase A training", flush=True)

def analyse_a(p):
    from kbs_r4 import zs_tests as z, stats_r4 as st
    d = STATS / "A"
    d.mkdir(parents=True, exist_ok=True)
    z.CONFIGS["full"] = "r4_Fgate_FSA"
    configs = ("full", "F", "FS")
    pairs = [("F", "full"), ("FS", "full"), ("F", "FS")]
    specs = list(p.ZS_RUNS) + list(p.ZS_RUNS_EXTRA)
    missing = [(k, s, t) for s, t in specs for k in configs
               if not z.find_file(str(A_OUT / "predictions"), k, s, t)]
    if missing:
        raise RuntimeError(f"Phase A predictions missing: {missing}")
    candidates = {}
    for name, runs in (("5runs", list(p.ZS_RUNS)), ("7runs", specs)):
        _, r, used = z.analyse(str(A_OUT / "predictions"), runs=runs, configs=configs,
                               pairs=pairs, margins=p.ZS_NI_MARGIN, out_dir=str(d), tag=f"_{name}")
        if list(used) != runs:
            raise RuntimeError("Paired phase-A runs do not match.")
        candidates[name] = st.decide_configuration(r)["final"]
    (d / "candidate_exploratory.json").write_text(json.dumps({
        "candidate": candidates, "independent_confirmation": False}, indent=2))
    print("DONE: phase A analysis", d, flush=True)

def train_b(state, rr, p, pilot=False):
    jobs = [("FA", 13)] if pilot else [(k, s) for s in p.SEEDS_SUPERVISED for k in PRESETS]
    with variants(rr, {preset: B_NAMES[k] for k, preset in PRESETS.items()}):
        for pos, (k, seed) in enumerate(jobs, 1):
            print(f"B {pos}/{len(jobs)} {k} seed={seed}", flush=True)
            rr.supervised_run(PRESETS[k], seed, state, str(B_OUT), str(TMP / "b"),
                              epochs=12, patience=3)
    print("DONE: phase B", "pilot" if pilot else "train", flush=True)

def profile_b(state, rr):
    import torch
    with variants(rr, {preset: B_NAMES[k] for k, preset in PRESETS.items()}):
        for k, preset in PRESETS.items():
            run_id = f"{B_NAMES[k]}__E12__seed13"
            ck = B_OUT / "checkpoints" / f"{run_id}.pt"
            if not ck.is_file() or "model" not in torch.load(ck, map_location="cpu", weights_only=False):
                raise RuntimeError(f"{run_id}: needs a trained checkpoint, not a stub.")
            m = rr.export_and_profile(preset, 13, state, str(B_OUT), save_actions=False)
            if not m or m.get("weights", "trained") != "trained" or not m.get("articles_per_second"):
                raise RuntimeError(f"{run_id}: no valid profile; check the cost JSON.")
    print("DONE: phase B profile", flush=True)

def analyse_b(state, p, n_boot):
    import numpy as np
    import pandas as pd
    from kbs_r2.colab import taxonomy_meta
    from kbs_r4 import stats_r4 as st
    from kbs_r2 import stats_r2 as sr
    out = STATS / "B"
    out.mkdir(parents=True, exist_ok=True)
    seeds = tuple(p.SEEDS_SUPERVISED)
    missing = [(k, s) for k, v in B_NAMES.items() for s in seeds
               if not st.pred_file(str(B_OUT), v, s)]
    if missing:
        raise RuntimeError(f"Phase B predictions missing: {missing}")
    cost = st.cost_table(str(B_OUT), [(k, f"{v}__E12__seed13") for k, v in B_NAMES.items()])
    if len(cost) != len(B_NAMES) or cost.articles_per_second.isna().any() or cost.gpu.nunique() != 1:
        raise RuntimeError("Profile all six configurations on the same GPU type.")
    # Compare true row identities across all models, not just their class sequences.
    reference_rows = reference_y = None
    for name in B_NAMES.values():
        for seed in seeds:
            with np.load(st.pred_file(str(B_OUT), name, seed), allow_pickle=False) as z:
                if "row_ids" not in z:
                    raise RuntimeError(f"{name} seed {seed}: row_ids missing, cannot pair.")
                rows = z["row_ids"]
                order = np.argsort(rows)
                rows, labels = rows[order], z["y_true_path_id"][order]
            if len(np.unique(rows)) != len(rows) or len(rows) != SIZES["test"]:
                raise RuntimeError(f"{name} seed {seed}: invalid test set.")
            if reference_rows is None:
                reference_rows, reference_y = rows, labels
            elif not (np.array_equal(rows, reference_rows) and np.array_equal(labels, reference_y)):
                raise RuntimeError(f"{name} seed {seed}: test set differs from the references.")
    meta = taxonomy_meta(state=state)
    f, fs, fa, full, free, path = (B_NAMES[k] for k in PRESETS)
    contrasts = [(fs,f),(full,fa),(fa,f),(full,fs),(f,full),(fa,full),(fs,full)]
    contrasts += [(v, ref) for v in (f,fs,fa,full) for ref in (free,path)]
    t = st.supervised_tost(str(B_OUT), contrasts, meta, seeds=seeds, n_boot=n_boot)
    if len(t) != 3 * len(contrasts) or not (t.n_seeds == len(seeds)).all():
        raise RuntimeError("TOST is missing a pair or a seed.")
    t.to_csv(out / "tost.csv", index=False)
    cost.to_csv(out / "cost.csv", index=False)
    y, preds = None, []
    for v in (f,fs,fa,full):
        files, used = st.load_variant(str(B_OUT), v, seeds)
        if tuple(used) != seeds:
            raise RuntimeError(f"Wrong seeds: {v}")
        yy, pred = sr.stack_model(files)
        if y is not None and not np.array_equal(yy, y):
            raise RuntimeError(f"Rows/labels do not match: {v}")
        y = yy
        preds.append(pred)
    labels, pnm, classes = meta["test_supported_labels"], meta["path_node_matrix"].astype(bool), meta["n_paths"]
    parts = [[sr.micro_hf1_parts(y, pred, pnm) for pred in model] for model in preds]
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    coef = np.array([[-.5,.5,-.5,.5], [-.5,-.5,.5,.5], [1,-1,-1,1]])
    def effects(idx, ss):
        yy = y[idx]
        values = []
        for model, model_parts in zip(preds, parts):
            ms = []
            for s in ss:
                pred = model[s][idx]
                a,b,c = (arr[idx] for arr in model_parts[s])
                ms.append((np.mean(pred == yy), sr.macro_f1_fixed(yy,pred,labels,classes),
                           sr.micro_hf1_from_parts(a,b,c)))
            values.append(np.mean(ms, axis=0))
        return coef @ np.asarray(values)
    rng = np.random.default_rng(2026)
    theta = effects(np.arange(len(y)), range(len(seeds)))
    samples = [effects(np.concatenate([g[rng.integers(len(g), size=len(g))] for g in groups]),
                       rng.integers(len(seeds), size=len(seeds))) for _ in range(n_boot)]
    low, high = np.quantile(samples, [.025,.975], axis=0)
    rows = [dict(effect=e, metric=m, delta=theta[i,j], ci95_low=low[i,j], ci95_high=high[i,j])
            for i,e in enumerate(("S_average","A_average","S_x_A"))
            for j,m in enumerate(("exact","macro_f1","hier_f1"))]
    pd.DataFrame(rows).to_csv(out / "factorial.csv", index=False)
    print("DONE: phase B analysis", out, flush=True)

def train_c4(state, rr, queue, smoke=False):
    """Concern 4 GPU queue (E12 reruns, E14 strict insertion, E15 temporal). Resumable: finished
    runs are skipped, an interrupted run resumes from its last epoch."""
    from semantic_path_hmlc.zero_shot import build_controlled_protocol
    from kbs_r4 import c4_runs as C
    cfg = state["cfg"]
    base = OUT / ("C4_smoke" if smoke else "C4")
    jobs = C.JOBS[queue]
    if smoke:
        jobs = [("E14", "sph_gated_FS", 3107, 13), ("E14", "sph_none", 3107, 13),
                ("E15", "sph_mlp", None, 13)]
    protocols, temporal = {}, None
    for pos, (exp, preset, split, seed) in enumerate(jobs, 1):
        print(f"C4 {queue} {pos}/{len(jobs)} {exp} {preset} split={split} seed={seed}", flush=True)
        local = TMP / f"c4_{queue}"
        epochs, patience = (1, 1) if smoke else (5, 2)
        if exp in ("E12", "E14"):
            cfg.controlled_split_seed = split
            if split not in protocols:
                protocols[split] = build_controlled_protocol(
                    state["df"], state["tax"], cfg, state["split_col"], str(base / f"protocol_{split}"))
            protocol = protocols[split]
            if exp == "E12":
                with variants(rr, C.E12_VARIANT):
                    rr.controlled_run(preset, protocol, state, seed=seed, out_dir=str(base / "E12"),
                                      local_dir=str(local), epochs=epochs, patience=patience)
                run_id = f"controlled_zs__{C.E12_VARIANT[preset]}__k0__split{split}__seed{seed}"
                (local / f"{run_id}.best.pt").unlink(missing_ok=True)
            else:
                C.strict_run(preset, protocol, state, seed=seed, out_dir=str(base / "E14"),
                             local_dir=str(local), epochs=epochs, patience=patience, smoke=smoke)
        else:
            temporal = temporal or C.temporal_protocol(state)
            C.temporal_run(preset, temporal, state, seed=seed, out_dir=str(base / "E15"),
                           local_dir=str(local), epochs=epochs, patience=patience, smoke=smoke)
    print(f"DONE: C4 {queue}{' smoke' if smoke else ''}", flush=True)

def run(command="preflight", *, micro_batch=None, n_boot=2000, queue=None, smoke=False):
    if command == "check-files":
        return check_files()
    if command == "a-analyse":
        sys.path.insert(0, str(SOURCE))
        from kbs_r4 import prereg as p
        return analyse_a(p)
    state, rr, p = setup(gpu_required=command != "b-analyse", micro_batch=micro_batch)
    if command == "a-train":
        return train_a(state, rr, p)
    if command in ("b-train", "b-pilot"):
        return train_b(state, rr, p, pilot=command == "b-pilot")
    if command == "b-profile":
        return profile_b(state, rr)
    if command == "b-analyse":
        return analyse_b(state, p, n_boot)
    if command == "c4-train":
        return train_c4(state, rr, queue, smoke=smoke)
    if command != "preflight":
        raise ValueError(command)
    print("PREFLIGHT OK", flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=[
        "check-files","preflight","a-train","a-analyse","b-pilot","b-train","b-profile","b-analyse",
        "c4-train"])
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--queue", choices=["A", "B0", "B1", "B0x", "B1x"])
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.bootstrap < 2:
        p.error("--bootstrap must be at least 2")
    if a.command == "c4-train" and not a.queue:
        p.error("c4-train needs --queue")
    run(a.command, micro_batch=a.micro_batch, n_boot=a.bootstrap, queue=a.queue, smoke=a.smoke)

if __name__ == "__main__":
    main()
