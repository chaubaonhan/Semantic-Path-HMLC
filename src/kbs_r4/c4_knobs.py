"""E16: inference-time transfer knobs (kappa, lambda) for gated F+S and MLP fusion. Rules: prereg_c4_knobs.

Phase 1 (grid, dev only): document embeddings are computed once per run (seen-validation and held-out DEV
documents), then every grid point re-runs only the head on the cached embeddings.
Phase 2 (test): the chosen (kappa, lambda) of each configuration is applied and the run is evaluated with the
same code as the E14 runs (c4_runs._evaluate_and_save), giving npz files the E12/E13 analysis reads unchanged.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kbs_r2 import models_r2 as MR
from kbs_r4 import c4_runs as C
from kbs_r4 import prereg as P
from kbs_r4 import prereg_c4_knobs as K
from kbs_r4 import prereg_c4_knobs2 as K2

CONF = {  # key -> preset, checkpoint, protocol dir, stored E12 predictions, output variant
    "FS": dict(preset="sph_gated_FS", machine="A",
               ckpt="outputs/A/checkpoints/controlled_zs__r4_Fgate_FS__k0__split{}__seed{}.pt",
               protocol="outputs/A/r4_controlled_{}",
               stored="outputs/A/predictions/controlled_zs__r4_Fgate_FS__k0__split{}__seed{}.npz", variant="r4k_FS"),
    "mlp": dict(preset="sph_mlp", machine="B",
                ckpt="outputs/C4/E12/checkpoints/controlled_zs__r4_mlp__k0__split{}__seed{}.pt",
                protocol="outputs/C4/protocol_{}",
                stored="outputs/C4/E12/predictions/controlled_zs__r4_mlp__k0__split{}__seed{}.npz", variant="r4k_mlp"),
}


def new_node_mask(tax, protocol):
    """True for nodes lying on no training path (only on held-out dev/test paths)."""
    held = set(int(i) for i in protocol["dev_path_ids"]) | set(int(i) for i in protocol["test_path_ids"])
    known = set()
    for i, path in enumerate(tax.paths):
        if i not in held:
            known.update(path[:k] for k in range(len(path) + 1))
    return torch.tensor([n not in known for n in tax.nodes], dtype=torch.bool)


def set_knobs(model, kappa: float, lam: float, base_scale: torch.Tensor, new_mask=None):
    """kappa scales the label contribution: of every node (E16) or of new nodes only (E16b, new_mask given)."""
    if new_mask is not None:
        mvec = 1.0 + (kappa - 1.0) * new_mask.float()
    if model.label_injection == "gated":
        def snf(m=model, k=kappa):
            u = m.tree_encoder.embedding.weight
            m.initialize_label_features()
            e = m.label_proj(m.raw_label_features.to(u.dtype))
            scale = k if new_mask is None else mvec.to(u.device, u.dtype)[:, None]
            return u + scale * torch.tanh(m.label_gate).to(u.dtype) * e
        model.semantic_node_features = snf
    elif new_mask is not None:
        def snf(m=model):
            u = m.tree_encoder.embedding.weight
            m.initialize_label_features()
            e = m.label_proj(m.raw_label_features.to(u.dtype))
            return m.label_fusion(torch.cat([u, mvec.to(u.device, u.dtype)[:, None] * e], dim=-1))
        model.semantic_node_features = snf
    else:
        assert kappa == 1.0
    target = lam * F.softplus(base_scale)
    with torch.no_grad():   # softplus^-1
        model.semantic_scale_raw.copy_(torch.where(target > 1e-12, target + torch.log(-torch.expm1(-target)),
                                                   torch.full_like(target, -40.0)))


@torch.no_grad()
def cached_docs(model, loader, device, amp):
    D, Y = [], []
    for b in loader:
        ids = b["input_ids"].to(device, dtype=torch.long)
        mask = b["attention_mask"].to(device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=device.type == "cuda"):
            D.append(model.encode(ids, mask))
        Y.append(b["path_ids"].numpy().astype(np.int64))
    return D, np.concatenate(Y)


@torch.no_grad()
def head_scores(model, docs, device, amp):
    enc = model.encode
    out = []
    try:
        for d in docs:
            model.encode = lambda *a, _d=d: _d
            with torch.autocast(device_type=device.type, dtype=amp, enabled=device.type == "cuda"):
                out.append(model(None, None)["path_logits"].float().cpu().numpy())
    finally:
        model.encode = enc
    return np.concatenate(out)


def run(state, rr, out_root: Path, which=("FS",), mode="all"):
    from semantic_path_hmlc.zero_shot import build_controlled_protocol, make_frame_loader
    cfg, tax, df = state["cfg"], state["tax"], state["df"]
    device, amp = state["device"], state["amp_dtype"]
    fp, n = state["dataset_fingerprint"], len(df)
    out_root.mkdir(parents=True, exist_ok=True)
    grid_rows = []
    runs = [tuple(x) for x in P.ZS_RUNS]
    models = {}
    for key in which:
        c = CONF[key]
        preset, ckpt_pat = c["preset"], c["ckpt"]
        kappas = (K.KAPPA if key == "FS" else (1.0,)) if mode == "all" else K2.KAPPA_NEW
        lams = K.LAMBDA if mode == "all" else (1.0,)
        for split, seed in runs:
            cfg.controlled_split_seed = split
            protocol = build_controlled_protocol(df, tax, cfg, state["split_col"], c["protocol"].format(split))
            ck = Path(ckpt_pat.format(split, seed))
            model = MR.build_model_r2(preset, seed, tax, cfg).to(device)
            if hasattr(model, "initialize_label_features"):
                model.initialize_label_features()
            model.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model"])
            model.eval()
            base = model.semantic_scale_raw.detach().clone()
            L = lambda frame: make_frame_loader(frame, tax, cfg, cfg.encoder_name, seed, False, fp, n, state["cache_ram"])
            dv, yv = cached_docs(model, L(protocol["seen_val"]), device, amp)
            dd, yd = cached_docs(model, L(protocol["unseen_dev"]), device, amp)
            dev_ids = np.asarray(protocol["dev_path_ids"], dtype=np.int64)
            nm = new_node_mask(tax, protocol) if mode == "new" else None
            if nm is not None:
                print("new nodes:", int(nm.sum()), "of", len(nm), flush=True)
            for kappa in kappas:
                for lam in lams:
                    set_knobs(model, kappa, lam, base, nm)
                    sv = head_scores(model, dv, device, amp)
                    sd = head_scores(model, dd, device, amp)
                    seen_acc = float((sv.argmax(1) == yv).mean())
                    dev_zsl = float((dev_ids[sd[:, dev_ids].argmax(1)] == yd).mean())
                    if kappa == 1.0 and lam == 1.0:   # must reproduce the stored E12 scores
                        with np.load(c["stored"].format(split, seed)) as z:
                            ref = z["unseen_dev_scores"]
                        diff = float(np.abs(ref - sd).max())
                        agree = float((ref.argmax(1) == sd.argmax(1)).mean())
                        z_ref = float((dev_ids[ref[:, dev_ids].argmax(1)] == yd).mean())
                        print("REPRO", split, seed, "max|diff| =", round(diff, 4), "argmax agreement =", round(agree, 5),
                              "dev ZSL stored/recomputed =", round(z_ref, 5), round(dev_zsl, 5), flush=True)
                        if agree < 0.995 or abs(z_ref - dev_zsl) > 0.005:
                            raise RuntimeError("kappa=lambda=1 does not reproduce the stored predictions")
                    grid_rows.append(dict(config=key, split=split, seed=seed, kappa=kappa, lam=lam,
                                          seen_val_acc=seen_acc, dev_zsl=dev_zsl))
                    print(key, split, seed, kappa, lam, round(seen_acc, 4), round(dev_zsl, 4), flush=True)
            del model, dv, dd
            torch.cuda.empty_cache()
    (out_root / f"grid_{mode}_{which[0]}.json").write_text(json.dumps(grid_rows, indent=1))
    return grid_rows


def choose(grid_rows, key):
    import pandas as pd
    g = pd.DataFrame([r for r in grid_rows if r["config"] == key])
    m = g.groupby(["kappa", "lam"])[["seen_val_acc", "dev_zsl"]].mean().reset_index()
    base = m[(m.kappa == 1.0) & (m.lam == 1.0)].iloc[0]
    ok = m[m.seen_val_acc >= base.seen_val_acc - K.SEEN_DROP].copy()
    best = ok.dev_zsl.max()
    ok = ok[ok.dev_zsl >= best - K.TIE]
    ok["dist"] = (ok.kappa - 1).abs() + (ok.lam - 1).abs()
    c = ok.sort_values("dist").iloc[0]
    return float(c.kappa), float(c.lam), m


def evaluate(state, key, kappa, lam, out_dir: Path, local_dir: Path, mode="all"):
    from semantic_path_hmlc.zero_shot import build_controlled_protocol
    cfg, tax, df = state["cfg"], state["tax"], state["df"]
    device = state["device"]
    c = CONF[key]
    preset, ckpt_pat, variant = c["preset"], c["ckpt"], c["variant"]
    if mode == "new":
        variant = variant.replace("r4k_", "r4n_")
    local_dir.mkdir(parents=True, exist_ok=True)
    for split, seed in [tuple(x) for x in P.ZS_RUNS]:
        cfg.controlled_split_seed = split
        protocol = build_controlled_protocol(df, tax, cfg, state["split_col"], c["protocol"].format(split))
        name = f"controlled_zs__{variant}__k0__split{split}__seed{seed}"
        npz = out_dir / "predictions" / f"{name}.npz"
        if npz.exists():
            continue
        model = MR.build_model_r2(preset, seed, tax, cfg).to(device)
        if hasattr(model, "initialize_label_features"):
            model.initialize_label_features()
        model.load_state_dict(torch.load(ckpt_pat.format(split, seed), map_location=device, weights_only=False)["model"])
        model.eval()
        set_knobs(model, kappa, lam, model.semantic_scale_raw.detach().clone(),
                  new_node_mask(tax, protocol) if mode == "new" else None)
        frames = {k: protocol[k] for k in ("seen_val", "unseen_dev", "seen_test", "unseen_test")}
        C._evaluate_and_save(model, tax, frames, protocol["dev_path_ids"], protocol["test_path_ids"], state, seed,
                             npz, local_dir, {"experiment": "E16_knobs" if mode == "all" else "E16b_new_node_kappa", "config": key, "kappa": kappa,
                                              "lambda": lam, "split_seed": split},
                             out_dir / "tables" / f"metrics__{name}.json")
        del model
        torch.cuda.empty_cache()
