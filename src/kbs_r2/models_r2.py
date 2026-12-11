"""Round-2 model extensions on top of the public `semantic_path_hmlc` package.

* ``SPHR2``   — Semantic Path-HMLC with the three independent switches of the
  revised manuscript (F: label features into node states, S: semantic-logit
  fusion, A: auxiliary loss), a choice of label injection
  (``"none" | "mlp" | "gated"``, Eq. 10 / Eq. 11), a choice of STOP form
  (``"mlp" | "bilinear" | "per_terminal"``) and a choice of long-tail loss
  (``LossSpec``).
* ``NodeBCEClassifier`` — BERT-BCE node-level baseline (one sigmoid per node,
  summed BCE, prior-initialised bias, path-sum decoding). Used for DBpedia.

The gated injection follows Eq. (11) exactly:
    h_n^(0) = u_n + tanh(g) ⊙ LabelProj(e_n),  g ∈ R^{d_h}, g = 0 at init.
The bilinear STOP follows Section 4.3:
    s_stop = (W_p h_n + h(x))^T W_c (h_n + s) / sqrt(d_h).

IMPORTANT: these re-implement the equations of the manuscript. If you still have
the exact revision notebook that produced the reference runs, prefer it — and in
any case run the equivalence check in notebook 10 (step 0), which loads an
existing reference checkpoint into ``SPHR2`` and re-scores the test set.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import semantic_path_hmlc.models as _base_models
from semantic_path_hmlc.config import Config
from semantic_path_hmlc.models import (
    FlatPathClassifier, LabelSemanticClassifier, PathHMLC, SemanticPathHMLC,
    load_pretrained_encoder,
)
from semantic_path_hmlc.taxonomy import Taxonomy


# ---------------------------------------------------------------------------
# Long-tail loss specification (R2-C8)
# ---------------------------------------------------------------------------
@dataclass
class LossSpec:
    """How the categorical path loss is weighted / adjusted.

    mode:
      "balanced"        capped inverse-sqrt weights (paper default; power/cap from cfg)
      "none"            unweighted NLL
      "logit_adjust"    Menon et al. 2021: CE(z + tau * log prior)
      "ldam_drw"        Cao et al. 2019: margin  m_max * n_p^{-1/4} / max(n^{-1/4})
                        on the gold logit; deferred re-weighting from epoch `drw_start`
      "class_balanced"  Cui et al. 2019: w ∝ (1-beta)/(1-beta^{n_p}), optional cap
    """
    mode: str = "balanced"
    tau: float = 1.0
    ldam_max_margin: float = 0.5
    drw_start: int = 9               # 1-based epoch from which DRW weights are used ("DRW after epoch 8" -> 9)
    drw_weights: str = "class_balanced"   # or "inv_sqrt"
    drw_beta: float = 0.9999
    cb_beta: float = 0.999
    cb_cap: Optional[float] = 10.0   # None = uncapped

    def tag(self) -> str:
        if self.mode == "balanced":
            return "bal"
        if self.mode == "none":
            return "unw"
        if self.mode == "logit_adjust":
            return f"la_tau{self.tau:g}"
        if self.mode == "ldam_drw":
            return f"ldam_m{self.ldam_max_margin:g}_drwafter{self.drw_start - 1}_{self.drw_weights}"
        if self.mode == "class_balanced":
            cap = "nocap" if self.cb_cap is None else f"cap{self.cb_cap:g}"
            return f"cb_b{self.cb_beta:g}_{cap}"
        raise ValueError(self.mode)


def _normalise_mean_one(w: torch.Tensor, supported: torch.Tensor, cap: Optional[float]) -> torch.Tensor:
    out = torch.zeros_like(w)
    if supported.any():
        v = w[supported] / w[supported].mean()
        if cap is not None:
            v = v.clamp(max=cap)
            v = v / v.mean()
        out[supported] = v
    return out


def class_balanced_weights(counts: torch.Tensor, beta: float, cap: Optional[float]) -> torch.Tensor:
    supported = counts > 0
    w = torch.zeros_like(counts, dtype=torch.float32)
    eff = 1.0 - torch.pow(torch.tensor(beta, dtype=torch.float64), counts[supported].double())
    w[supported] = ((1.0 - beta) / eff).float()
    return _normalise_mean_one(w, supported, cap)


def inv_sqrt_weights(counts: torch.Tensor, power: float = 0.5, cap: float = 10.0) -> torch.Tensor:
    supported = counts > 0
    w = torch.zeros_like(counts, dtype=torch.float32)
    if supported.any():
        mean_count = counts[supported].float().mean()
        w[supported] = (mean_count / counts[supported].float()).pow(power).clamp(max=cap)
        w[supported] /= w[supported].mean()
    return w


class _LossMixin:
    """Shared long-tail loss for every model that outputs normalised path log-probs."""

    def _setup_loss(self, loss_spec: LossSpec, path_counts: Optional[torch.Tensor], cfg: Config):
        self.loss_spec = loss_spec or LossSpec()
        self.current_epoch = 1
        n = len(self.tax.paths)
        counts = torch.zeros(n) if path_counts is None else path_counts.detach().float().clone()
        self.register_buffer("lt_counts", counts, persistent=False)
        supported = counts > 0
        prior = counts.clamp(min=1.0) / counts.clamp(min=1.0).sum()
        self.register_buffer("lt_log_prior", prior.log(), persistent=False)
        inv4 = torch.zeros(n)
        if supported.any():
            inv4[supported] = counts[supported].pow(-0.25)
            inv4 = inv4 / inv4[supported].max()
        self.register_buffer("lt_margin_unit", inv4, persistent=False)
        ls = self.loss_spec
        if ls.mode == "class_balanced":
            w = class_balanced_weights(counts, ls.cb_beta, ls.cb_cap)
        elif ls.mode == "ldam_drw":
            w = (class_balanced_weights(counts, ls.drw_beta, None) if ls.drw_weights == "class_balanced"
                 else inv_sqrt_weights(counts, cfg.class_balance_power, cfg.max_class_weight))
        else:
            w = torch.zeros(n)
        self.register_buffer("lt_weights", w, persistent=False)

    def _loss_weights(self):
        ls = self.loss_spec
        if ls.mode == "balanced":
            return self.path_class_weights if getattr(self, "use_balance", True) else None
        if ls.mode in ("none", "logit_adjust"):
            return None
        if ls.mode == "class_balanced":
            return self.lt_weights
        if ls.mode == "ldam_drw":
            return self.lt_weights if self.current_epoch >= ls.drw_start else None
        raise ValueError(ls.mode)

    def _adjust_train_logits(self, log_probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ls = self.loss_spec
        if ls.mode == "logit_adjust":
            return log_probs + ls.tau * self.lt_log_prior.to(log_probs.dtype)
        if ls.mode == "ldam_drw":
            margin = (ls.ldam_max_margin * self.lt_margin_unit.to(log_probs.dtype))[target]
            return log_probs.scatter_add(1, target[:, None], -margin[:, None])
        return log_probs


# ---------------------------------------------------------------------------
# Semantic Path-HMLC with independent F / S / A switches
# ---------------------------------------------------------------------------
class SPHR2(_LossMixin, SemanticPathHMLC):
    def __init__(self, encoder_name: str, taxonomy: Taxonomy, cfg: Config,
                 label_injection: str = "gated",       # "none" | "mlp" | "gated"
                 use_semantic_fusion: bool = True,     # S
                 use_semantic_loss: bool = True,       # A
                 stop_form: str = "mlp",               # "mlp" | "bilinear" | "per_terminal"
                 use_graph: bool = True, use_balance: bool = True,
                 loss_spec: Optional[LossSpec] = None,
                 path_counts: Optional[torch.Tensor] = None,
                 class_weights: Optional[torch.Tensor] = None,
                 default_path_class_weights: Optional[torch.Tensor] = None):
        assert label_injection in ("none", "mlp", "gated"), label_injection
        assert stop_form in ("mlp", "bilinear", "per_terminal"), stop_form
        super().__init__(
            encoder_name, taxonomy, cfg, use_graph=use_graph,
            use_label_semantics=label_injection != "none",
            use_shared_stop=stop_form != "per_terminal",
            use_balance=use_balance, use_semantic_loss=True,
            class_weights=class_weights, default_path_class_weights=default_path_class_weights,
        )
        self.label_injection = label_injection
        self.use_semantic_fusion = bool(use_semantic_fusion)
        self.use_semantic_loss = bool(use_semantic_loss)   # independent of F (revised switches)
        self.stop_form = stop_form
        d = cfg.hidden_dim
        self.label_gate = nn.Parameter(torch.zeros(d))       # g, zero-initialised (Eq. 11)
        self.stop_vector = nn.Parameter(torch.zeros(d))      # s for the bilinear STOP
        nn.init.normal_(self.stop_vector, std=0.02)
        self._setup_loss(loss_spec, path_counts, cfg)

    # F: initial node states ------------------------------------------------
    def semantic_node_features(self) -> torch.Tensor:
        u = self.tree_encoder.embedding.weight
        if self.label_injection == "none":
            return u
        self.initialize_label_features()
        e = self.label_proj(self.raw_label_features.to(u.dtype))
        if self.label_injection == "mlp":                       # Eq. (10)
            return self.label_fusion(torch.cat([u, e], dim=-1))
        return u + torch.tanh(self.label_gate).to(u.dtype) * e   # Eq. (11)

    # STOP form -------------------------------------------------------------
    def action_logits_with_nodes(self, doc: torch.Tensor, node_h: torch.Tensor) -> torch.Tensor:
        if self.stop_form != "bilinear":
            return super().action_logits_with_nodes(doc, node_h)
        parent_h = node_h[self.action_parent_ids]
        child_h = node_h[self.action_child_ids]
        scale = math.sqrt(doc.size(-1))
        logits = (
            (self.parent_proj(parent_h) + doc[:, None, :]) * self.child_proj(child_h)[None, :, :]
        ).sum(-1) / scale
        stop_idx = self.stop_action_indices
        ph = parent_h[stop_idx]                                   # (n_stop, d)
        query = self.parent_proj(ph)[None, :, :] + doc[:, None, :]  # (B, n_stop, d)
        key = self.child_proj(ph + self.stop_vector.to(ph.dtype))   # (n_stop, d)
        stop_values = (query * key[None, :, :]).sum(-1) / scale
        logits[:, stop_idx] = stop_values.to(dtype=logits.dtype)
        return logits

    # S: semantic-logit fusion ---------------------------------------------
    def forward(self, input_ids, attention_mask):
        doc = self.encode(input_ids, attention_mask)
        node_h = self.tree_encoder(self.use_graph, initial_features=self.semantic_node_features())
        action_logits = self.action_logits_with_nodes(doc, node_h)
        action_log_probs = self.conditional_log_softmax(action_logits)
        structural = action_log_probs @ self.path_action_matrix.t()
        structural = structural - torch.logsumexp(structural, dim=1, keepdim=True)
        semantic_logits = None
        combined = structural
        if self.use_semantic_fusion or self.use_semantic_loss:
            doc_sem = F.normalize(self.semantic_doc_proj(doc), dim=-1)
            path_sem = F.normalize(node_h[self.terminal_node_ids], dim=-1)
            semantic_logits = doc_sem @ path_sem.t()
            if self.use_semantic_fusion:
                combined = structural + F.softplus(self.semantic_scale_raw) * semantic_logits
        path_log_probs = combined - torch.logsumexp(combined, dim=1, keepdim=True)
        return {"action_logits": action_logits, "structural_path_scores": structural,
                "semantic_logits": semantic_logits,
                "path_log_probs": path_log_probs, "path_logits": path_log_probs}

    def compute_loss(self, outputs, gold_path_ids):
        target = gold_path_ids.to(device=outputs["path_log_probs"].device, dtype=torch.long)
        lp = outputs["path_log_probs"]
        if self.restrict_training_to_supported:
            lp = lp.masked_fill(~self.train_supported_path_mask.unsqueeze(0), -torch.inf)
            lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
        lp_adj = self._adjust_train_logits(lp, target)
        if lp_adj is not lp:
            lp_adj = lp_adj - torch.logsumexp(lp_adj, dim=1, keepdim=True)
        weights = self._loss_weights()
        weights = None if weights is None else weights.to(lp.dtype)
        path_nll = F.nll_loss(lp_adj, target, weight=weights)
        loss, pieces = path_nll, {"categorical_nll": path_nll.detach()}
        if self.use_semantic_loss and outputs["semantic_logits"] is not None:
            sem = outputs["semantic_logits"] / self.cfg.semantic_temperature
            if self.restrict_training_to_supported:
                sem = sem.masked_fill(~self.train_supported_path_mask.unsqueeze(0), -torch.inf)
            sem_ce = F.cross_entropy(sem, target, weight=weights)
            loss = loss + self.cfg.semantic_loss_weight * sem_ce
            pieces["semantic_ce"] = sem_ce.detach()
        return loss, pieces


# ---------------------------------------------------------------------------
# BERT-BCE node-level baseline (for DBpedia; BN baselines already exist)
# ---------------------------------------------------------------------------
class NodeBCEClassifier(nn.Module):
    """One sigmoid per non-root node, summed BCE over nodes (mean over batch),
    output bias initialised to the logit of the training node prior. Path
    scores = sum of node logits along each valid path (path-sum decoding)."""

    def __init__(self, encoder_name: str, taxonomy: Taxonomy, cfg: Config,
                 node_prior: Optional[torch.Tensor] = None):
        super().__init__()
        self.tax = taxonomy
        self.use_calibration = True
        self.encoder = load_pretrained_encoder(cfg, encoder_name)
        dim = self.encoder.config.hidden_size
        n_nodes = len(taxonomy.nodes) - 1
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(dim, n_nodes)
        if node_prior is not None:
            p = node_prior.float().clamp(1e-6, 1 - 1e-6)
            with torch.no_grad():
                self.head.bias.copy_(torch.log(p / (1 - p)))
        self.register_buffer("path_node_matrix", taxonomy.path_node_matrix.clone())

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
        node_logits = self.head(self.dropout(pooled))
        path_scores = node_logits.float() @ self.path_node_matrix.t()
        return {"node_logits": node_logits, "path_logits": path_scores}

    def compute_loss(self, outputs, gold_path_ids):
        target = self.path_node_matrix[gold_path_ids.to(self.path_node_matrix.device)]
        logits = outputs["node_logits"].float()
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="sum") / logits.size(0)
        return loss, {"node_bce": loss.detach()}


def node_prior_from_counts(taxonomy: Taxonomy, path_counts: torch.Tensor) -> torch.Tensor:
    n_docs = float(path_counts.sum().clamp(min=1))
    node_counts = path_counts.float() @ taxonomy.path_node_matrix
    return node_counts / n_docs


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
# Named configurations used by the notebooks.
SPH_PRESETS: Dict[str, dict] = {
    "sph_gated": dict(label_injection="gated", use_semantic_fusion=True, use_semantic_loss=True),
    "sph_mlp": dict(label_injection="mlp", use_semantic_fusion=True, use_semantic_loss=True),
    "sph_none": dict(label_injection="none", use_semantic_fusion=False, use_semantic_loss=False),
    "sph_gated_bilinear_stop": dict(label_injection="gated", use_semantic_fusion=True,
                                    use_semantic_loss=True, stop_form="bilinear"),
}


def build_model_r2(name: str, seed: int, tax: Taxonomy, cfg: Config, *,
                   path_counts: Optional[torch.Tensor] = None,
                   default_path_class_weights: Optional[torch.Tensor] = None,
                   class_weights: Optional[torch.Tensor] = None,
                   loss_spec: Optional[LossSpec] = None,
                   encoder_name: Optional[str] = None,
                   extra: Optional[dict] = None):
    """name ∈ {flat, label_semantic, hierarchical_softmax, path_hmlc, bert_bce} ∪ SPH_PRESETS."""
    from semantic_path_hmlc.common import seed_everything
    seed_everything(seed, cfg.strict_determinism)
    enc = encoder_name or cfg.encoder_name
    if name == "flat":
        return FlatPathClassifier(enc, len(tax.paths), cfg, class_weights=class_weights)
    if name == "label_semantic":
        return LabelSemanticClassifier(enc, tax, cfg, class_weights=class_weights,
                                       default_path_class_weights=default_path_class_weights)
    if name == "hierarchical_softmax":
        return PathHMLC(enc, tax, cfg, use_graph=False, use_balance=False,
                        class_weights=class_weights, default_path_class_weights=default_path_class_weights)
    if name == "path_hmlc":
        return PathHMLC(enc, tax, cfg, use_graph=True, use_balance=True,
                        class_weights=class_weights, default_path_class_weights=default_path_class_weights)
    if name == "bert_bce":
        prior = node_prior_from_counts(tax, path_counts) if path_counts is not None else None
        return NodeBCEClassifier(enc, tax, cfg, node_prior=prior)
    if name in SPH_PRESETS:
        kw = dict(SPH_PRESETS[name])
        kw.update(extra or {})
        use_balance = True
        if loss_spec is not None and loss_spec.mode == "none":
            use_balance = False
        return SPHR2(enc, tax, cfg, use_balance=use_balance, loss_spec=loss_spec,
                     path_counts=path_counts, class_weights=class_weights,
                     default_path_class_weights=default_path_class_weights, **kw)
    raise ValueError(f"Unknown model name {name!r}")


def load_state_dict_report(model: nn.Module, state_dict: dict, hidden_dim: int) -> dict:
    """Load a checkpoint produced by another implementation, reporting missing /
    unexpected keys. A single unexpected 1-D tensor of size hidden_dim is mapped
    to ``label_gate`` (the gate may have had another name in the original code)."""
    own = model.state_dict()
    sd = dict(state_dict)
    unexpected = [k for k in sd if k not in own]
    if "label_gate" in own and "label_gate" not in sd:
        cands = [k for k in unexpected if sd[k].ndim == 1 and sd[k].numel() == hidden_dim]
        if len(cands) == 1:
            sd["label_gate"] = sd.pop(cands[0])
            print(f"Mapped checkpoint key {cands[0]!r} -> 'label_gate'")
    result = model.load_state_dict(sd, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("encoder.")]
    report = {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys),
              "missing_non_encoder": missing}
    print("missing keys:", report["missing"][:20], "..." if len(report["missing"]) > 20 else "")
    print("unexpected keys:", report["unexpected"][:20])
    return report


def set_root_label_text(text: str) -> None:
    """Change the root label text (Vietnamese by default) — used for DBpedia."""
    from semantic_path_hmlc.common import needs_word_segmentation

    def _texts(taxonomy, encoder_name):
        texts = [text] + [" > ".join(node) for node in taxonomy.nodes[1:]]
        if needs_word_segmentation(encoder_name):
            from pyvi import ViTokenizer
            texts = [ViTokenizer.tokenize(t) for t in texts]
        return texts

    _base_models.taxonomy_node_texts = _texts
