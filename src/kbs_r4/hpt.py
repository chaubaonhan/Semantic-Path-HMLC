"""HPT (Wang et al., EMNLP 2022) re-implemented inside the shared BN pipeline (Reviewer #4, Concern 3).

Follows the official code (github.com/wzh9969/HPT, default arguments `--graph GAT --layer 1`) line by line,
with three changes that are needed to run it on another encoder and another label set, and nothing else:

* the masked-LM backbone is any HuggingFace ``*ForMaskedLM`` (PhoBERT-base-v2 on BN_VNNews1072,
  bert-base-uncased on WOS-46985) instead of the hard-coded ``BertForMaskedLM``;
* the virtual tokens are written into ``inputs_embeds`` instead of extending the vocabulary, which gives the
  same input vectors (prompt rows pass through the graph layer, the multi-label [MASK] row does not);
* the random-replacement range of the MLM corruption starts after the encoder's own special tokens
  (the official code uses id 104, the first non-special WordPiece of bert-base-uncased).

Mechanism kept from the official code
-------------------------------------
Input:  text tokens without the final separator, truncated to (max_len - 2D - 1), followed by
        [V_1][M][V_2][M] ... [V_D][M][SEP], one virtual depth token V_d and one learnable [M] per depth.
Label tokens: one embedding per non-root node, initialised as the mean input embedding of the label name
        (special tokens included, as ``tokenizer.encode`` does in the official code).
Graph:  one GAT layer (single head, self-loops, LeakyReLU 0.2) over labels + depth tokens with the edges of
        the official code, parent -> child and V_d -> every label at depth d (messages flow from the first to
        the second element, PyG ``source_to_target``), residual, dropout, LayerNorm. Only the depth-token rows
        are used as inputs, as in the official code.
Output: the MLM head transform at the d-th [M] scores the labels of depth d against the (raw, graph-free)
        label embeddings, plus a per-label bias.
Loss:   multi-label categorical cross-entropy (Su, 2020) over all labels, each label scored at the [M] of
        its own depth, plus the MLM loss on 15% of the text tokens (13.5% [MASK], 1.5% random).
Decoding: native = every label with logit > 0 (the official ``generate``);
        single path = the valid path with the largest sum of its node logits (exact MAP under the
        threshold-at-zero reading of the loss), which lets HPT go through the same metrics as every model.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from semantic_path_hmlc.config import Config
from semantic_path_hmlc.taxonomy import Taxonomy


def multilabel_categorical_crossentropy(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """Official HPT loss (models/loss.py), without the -100 masking (every label is scored once)."""
    y_pred = (1 - 2 * y_true) * y_pred
    y_pred_neg = y_pred - y_true * 1e12
    y_pred_pos = y_pred - (1 - y_true) * 1e12
    zeros = torch.zeros_like(y_pred[:, :1])
    neg_loss = torch.logsumexp(torch.cat([y_pred_neg, zeros], dim=-1), dim=-1)
    pos_loss = torch.logsumexp(torch.cat([y_pred_pos, zeros], dim=-1), dim=-1)
    return (neg_loss + pos_loss).mean()


class GATLayerHPT(nn.Module):
    """``GraphLayer`` of the official code with ``GATConv(hidden, hidden, heads=1)`` written without PyG."""

    def __init__(self, dim: int, n_nodes: int, src: torch.Tensor, dst: torch.Tensor, dropout: float):
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, dim))
        self.att_dst = nn.Parameter(torch.empty(1, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        for p in (self.lin.weight, self.att_src, self.att_dst):          # PyG glorot
            a = math.sqrt(6.0 / (p.size(-2) + p.size(-1)))
            nn.init.uniform_(p, -a, a)
        loops = torch.arange(n_nodes)
        self.register_buffer("src", torch.cat([src, loops]), persistent=False)
        self.register_buffer("dst", torch.cat([dst, loops]), persistent=False)
        self.n_nodes = n_nodes
        self.dropout = dropout
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lin(x)
        a_s = (h * self.att_src).sum(-1)
        a_d = (h * self.att_dst).sum(-1)
        e = F.leaky_relu(a_s[self.src] + a_d[self.dst], 0.2).float()
        e_max = torch.full((self.n_nodes,), -torch.inf, device=e.device).scatter_reduce(
            0, self.dst, e, reduce="amax", include_self=True)
        w = (e - e_max[self.dst]).exp()
        den = torch.zeros(self.n_nodes, device=e.device).index_add_(0, self.dst, w)
        alpha = (w / den[self.dst]).to(h.dtype)
        out = torch.zeros_like(h).index_add_(0, self.dst, alpha[:, None] * h[self.src]) + self.bias
        out = F.dropout(out, p=self.dropout, training=self.training)
        return self.layer_norm(x + out)


def _head_transform(mlm: nn.Module, h: torch.Tensor) -> torch.Tensor:
    if hasattr(mlm, "lm_head"):                                   # RoBERTa / PhoBERT / XLM-R
        head = mlm.lm_head
        return head.layer_norm(F.gelu(head.dense(h)))
    if hasattr(mlm, "cls"):                                       # BERT
        return mlm.cls.predictions.transform(h)
    raise ValueError("unsupported masked-LM head")


def _random_range(tokenizer, vocab_size: int):
    """Replacement ids for the 1.5% random-token corruption: after the special tokens at the start of the
    vocabulary (BERT: [104, V) as in the official code; PhoBERT: [4, <mask>))."""
    low_specials = [i for i in tokenizer.all_special_ids if i is not None and i < vocab_size // 2]
    lo = max(low_specials) + 1 if low_specials else 0
    m = tokenizer.mask_token_id
    hi = m if (m is not None and m >= vocab_size // 2 and m > lo) else vocab_size
    return lo, hi


class HPTStyle(nn.Module):
    def __init__(self, encoder_name: str, taxonomy: Taxonomy, cfg: Config, *, label_text: str = "prefix",
                 mlm: Optional[nn.Module] = None, tokenizer=None, max_length: Optional[int] = None,
                 mask_prob: float = 0.135, random_prob: float = 0.015, mlm_label_prob: float = 0.15):
        super().__init__()
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.cfg, self.tax = cfg, taxonomy
        self.use_calibration = True
        if tokenizer is None:
            try:
                tokenizer = AutoTokenizer.from_pretrained(encoder_name, use_fast=True)
            except (TypeError, ValueError):
                tokenizer = AutoTokenizer.from_pretrained(encoder_name, use_fast=False)
        if mlm is None:
            try:
                mlm = AutoModelForMaskedLM.from_pretrained(encoder_name, attn_implementation="sdpa")
            except (TypeError, ValueError, NotImplementedError):
                mlm = AutoModelForMaskedLM.from_pretrained(encoder_name)
        self.encoder = mlm                       # name 'encoder.' -> encoder learning rate (backbone + MLM head)
        H = mlm.config.hidden_size
        self.H = H
        nodes = taxonomy.nodes[1:]
        self.n_labels = N = len(nodes)
        depth = torch.tensor([len(n) - 1 for n in nodes])
        self.D = D = int(depth.max()) + 1
        self.register_buffer("label_depth", depth, persistent=False)
        self.register_buffer("path_node_matrix", taxonomy.path_node_matrix.clone().float(), persistent=False)
        maxpos = mlm.config.max_position_embeddings - (2 if hasattr(mlm, "lm_head") else 0)
        self.max_len = min(maxpos, max_length or cfg.encoder_max_length_overrides.get(encoder_name, cfg.max_length))
        self.sep_id = tokenizer.sep_token_id
        self.mask_id = tokenizer.mask_token_id
        self.pad_id = tokenizer.pad_token_id
        self.vocab_size = mlm.get_input_embeddings().num_embeddings
        self.rand_low, self.rand_high = _random_range(tokenizer, self.vocab_size)
        self.mask_prob, self.random_prob, self.mlm_label_prob = mask_prob, random_prob, mlm_label_prob

        # label token embeddings: mean input embedding of the label name (official init_embedding)
        if label_text == "prefix":
            from semantic_path_hmlc.models import taxonomy_node_texts
            texts = taxonomy_node_texts(taxonomy, encoder_name)[1:]
        else:
            texts = [str(n[-1]) for n in nodes]
            from semantic_path_hmlc.common import needs_word_segmentation
            if needs_word_segmentation(encoder_name):
                from pyvi import ViTokenizer
                texts = [ViTokenizer.tokenize(t) for t in texts]
        word = mlm.get_input_embeddings().weight
        with torch.no_grad():
            init = torch.stack([word[torch.tensor(tokenizer.encode(t, truncation=True,
                                                                   max_length=cfg.label_max_length))].mean(0)
                                for t in texts])
            mask_row = word[self.mask_id].clone()[None]
        self.label_emb = nn.Parameter(init.clone())
        std = getattr(mlm.config, "initializer_range", 0.02)
        self.prompt_emb = nn.Parameter(torch.randn(D, H) * std)           # V_1..V_D
        self.mlabel_emb = nn.Parameter(mask_row)                          # the multi-label [M] token
        bound = 1 / math.sqrt(H)
        self.multiclass_bias = nn.Parameter(torch.empty(N).uniform_(-bound, bound))
        # graph of the official code: parent -> child, V_d -> labels at depth d
        nid = {n: i for i, n in enumerate(nodes)}
        src, dst = [], []
        for n, i in nid.items():
            if len(n) > 1:
                src.append(nid[n[:-1]]); dst.append(i)
        for i, d in enumerate(depth.tolist()):
            src.append(N + d); dst.append(i)
        self.graph = GATLayerHPT(H, N + D, torch.tensor(src), torch.tensor(dst),
                                 getattr(mlm.config, "attention_probs_dropout_prob", 0.1))

    # ------------------------------------------------------------------
    def _prefix_vectors(self) -> torch.Tensor:
        g = self.graph(torch.cat([self.label_emb, self.prompt_emb], 0))[self.n_labels:]     # (D, H)
        sep = self.encoder.get_input_embeddings().weight[self.sep_id][None]
        rows = []
        for d in range(self.D):
            rows += [g[d:d + 1], self.mlabel_emb]
        return torch.cat(rows + [sep], 0)                                                  # (2D+1, H)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        B = input_ids.size(0)
        dev = input_ids.device
        P = 2 * self.D + 1
        length = attention_mask.long().sum(1)
        keep = torch.clamp(length - 1, max=self.max_len - P)                     # drop final separator
        W = int(keep.max()) + P
        T = input_ids.size(1)
        ids = torch.full((B, W), self.pad_id, dtype=torch.long, device=dev)
        pos = torch.arange(W, device=dev)[None]
        text = pos < keep[:, None]
        ids[:, :min(T, W)] = torch.where(text[:, :min(T, W)], input_ids[:, :min(T, W)].long(),
                                         torch.full_like(ids[:, :min(T, W)], self.pad_id))
        new_mask = (pos < (keep + P)[:, None]).long()
        mlm_labels = None
        if self.training:
            r = torch.rand(B, W, device=dev) * text
            mlm_labels = torch.where(r >= 1 - self.mlm_label_prob, ids, torch.full_like(ids, -100))
            rand_ids = torch.randint(self.rand_low, self.rand_high, (B, W), device=dev)
            ids = torch.where(r > 1 - self.mask_prob, torch.full_like(ids, self.mask_id), ids)
            ids = torch.where(r > 1 - self.random_prob, rand_ids, ids)
        emb = self.encoder.get_input_embeddings()(ids)
        prefix = self._prefix_vectors().to(emb.dtype)                            # (P, H)
        ppos = keep[:, None] + torch.arange(P, device=dev)[None]                 # (B, P)
        emb = emb.scatter(1, ppos[..., None].expand(-1, -1, emb.size(-1)), prefix[None].expand(B, -1, -1))
        hidden = self.encoder.base_model(inputs_embeds=emb, attention_mask=new_mask).last_hidden_state
        mpos = keep[:, None] + 1 + 2 * torch.arange(self.D, device=dev)[None]   # [M] after each V_d
        hm = hidden.gather(1, mpos[..., None].expand(-1, -1, hidden.size(-1)))  # (B, D, H)
        t = _head_transform(self.encoder, hm)
        scores = t @ self.label_emb.to(t.dtype).t()                              # (B, D, N)
        node_logits = scores.gather(1, self.label_depth[None, None, :].expand(B, 1, -1)).squeeze(1).float() \
            + self.multiclass_bias.float()
        out = {"node_logits": node_logits, "path_logits": node_logits @ self.path_node_matrix.t()}
        if mlm_labels is not None:
            sel = mlm_labels >= 0
            if sel.any():
                ts = _head_transform(self.encoder, hidden[sel])
                out_emb = self.encoder.get_output_embeddings()
                w = torch.cat([out_emb.weight, self.label_emb, self.prompt_emb, self.mlabel_emb], 0)
                b = F.pad(out_emb.bias, (0, w.size(0) - out_emb.bias.numel()))
                out["mlm_logits"] = F.linear(ts, w.to(ts.dtype), b.to(ts.dtype))
                out["mlm_labels"] = mlm_labels[sel]
        return out

    def compute_loss(self, outputs, gold_path_ids):
        target = self.path_node_matrix[gold_path_ids.to(self.path_node_matrix.device)]
        mcce = multilabel_categorical_crossentropy(target, outputs["node_logits"].float())
        loss, pieces = mcce, {"multilabel_cce": mcce.detach()}
        if "mlm_logits" in outputs:
            mlm = F.cross_entropy(outputs["mlm_logits"].float(), outputs["mlm_labels"])
            loss = loss + mlm
            pieces["mlm"] = mlm.detach()
        return loss, pieces


def native_node_f1(node_logits, y_path, path_node_matrix):
    """HiAGM/HPT evaluation of the native decoding (labels with logit > 0): micro- and macro-F1 over all
    non-root labels (labels never gold nor predicted count as F1 = 0, as in the official ``evaluate``)."""
    import numpy as np
    pred = np.asarray(node_logits, dtype=np.float32) > 0
    gold = np.asarray(path_node_matrix, dtype=bool)[np.asarray(y_path)]
    tp = (pred & gold).sum(0).astype(float)
    npred, ngold = pred.sum(0).astype(float), gold.sum(0).astype(float)
    p = np.divide(tp, npred, out=np.zeros_like(tp), where=npred > 0)
    r = np.divide(tp, ngold, out=np.zeros_like(tp), where=ngold > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    P, R = tp.sum() / max(npred.sum(), 1), tp.sum() / max(ngold.sum(), 1)
    valid = np.zeros(len(pred), bool)
    pnm = np.asarray(path_node_matrix, dtype=bool)
    keys = {r.tobytes(): i for i, r in enumerate(pnm)}
    valid = np.array([row.tobytes() in keys for row in pred])
    return {"node_micro_f1": 2 * P * R / max(P + R, 1e-12), "node_macro_f1": float(f.mean()),
            "native_valid_path_rate": float(valid.mean()),
            "native_exact_path_accuracy": float((pred == gold).all(1).mean())}
