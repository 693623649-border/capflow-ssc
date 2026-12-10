"""Compact <15M-parameter matched encoders & asymmetric Malicious-Anchor SupCon for Paper 5R (`CapFlow-SSC v1.3`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from capflow_ssc.tac_graph import EDGE_TYPES, FEATURE_NAMES, NODE_TYPES


def _compute_bag39_torch(
    node_types: torch.Tensor,
    node_features: torch.Tensor,
    edge_dst: torch.Tensor,
    edge_types: torch.Tensor,
    node_group_idx: torch.Tensor,
    n_groups: int,
    n_node_types: int,
    n_edge_types: int,
) -> torch.Tensor:
    """Compute `[n_groups, 39]` log1p-count & feature-moment TAC-Graph bag summary (zero size shortcuts)."""
    device = node_features.device
    dtype = node_features.dtype
    feat_dim = int(node_features.shape[1]) if node_features.ndim == 2 else len(FEATURE_NAMES)
    out_dim = n_node_types + n_edge_types + 2 * feat_dim
    if n_groups == 0:
        return torch.empty((0, out_dim), device=device, dtype=dtype)

    valid_nodes = node_group_idx >= 0
    if not torch.any(valid_nodes):
        return torch.zeros((n_groups, out_dim), device=device, dtype=dtype)

    v_idx = node_group_idx[valid_nodes]
    v_nt = node_types[valid_nodes]
    v_nf = node_features[valid_nodes]

    nt_one = F.one_hot(v_nt.clamp(min=0, max=n_node_types - 1), num_classes=n_node_types).to(dtype)
    nt_counts = torch.zeros((n_groups, n_node_types), device=device, dtype=dtype)
    nt_counts.index_add_(0, v_idx, nt_one)

    et_counts = torch.zeros((n_groups, n_edge_types), device=device, dtype=dtype)
    if edge_dst.numel() > 0:
        edge_grp = node_group_idx[edge_dst]
        valid_edges = edge_grp >= 0
        if torch.any(valid_edges):
            et_one = F.one_hot(
                edge_types[valid_edges].clamp(min=0, max=n_edge_types - 1),
                num_classes=n_edge_types,
            ).to(dtype)
            et_counts.index_add_(0, edge_grp[valid_edges], et_one)

    counts = torch.zeros((n_groups, 1), device=device, dtype=dtype)
    counts.index_add_(0, v_idx, torch.ones((v_idx.shape[0], 1), device=device, dtype=dtype))

    feat_sum = torch.zeros((n_groups, feat_dim), device=device, dtype=dtype)
    feat_sum.index_add_(0, v_idx, v_nf)
    feat_mean = feat_sum / counts.clamp(min=1.0)

    feat_max = torch.zeros((n_groups, feat_dim), device=device, dtype=dtype)
    feat_max.scatter_reduce_(
        0,
        v_idx.unsqueeze(-1).expand(-1, feat_dim),
        v_nf,
        reduce="amax",
        include_self=False,
    )
    feat_max = torch.where(counts > 0, feat_max, torch.zeros_like(feat_max))

    return torch.cat([torch.log1p(nt_counts), torch.log1p(et_counts), feat_mean, feat_max], dim=-1)


class TACGraphEncoder(nn.Module):
    """Edge-typed MPNN with injective multi-scale readout, proj_head & in-context file MIL (<15M params)."""

    def __init__(
        self,
        n_node_types: int = len(NODE_TYPES),
        feat_dim: int = len(FEATURE_NAMES),
        n_edge_types: int = len(EDGE_TYPES),
        d_model: int = 136,
        n_layers: int = 3,
        proj_dim: int = 64,
    ) -> None:
        super().__init__()
        self.n_node_types = n_node_types
        self.feat_dim = feat_dim
        self.n_edge_types = n_edge_types
        self.d_model = d_model
        self.proj_dim = proj_dim
        self.bag_dim = max(32, d_model // 2)
        self.bag_in_dim = n_node_types + n_edge_types + 2 * feat_dim
        self.trigger_export_id = NODE_TYPES.index("TRIGGER_EXPORT")

        self.node_emb = nn.Embedding(n_node_types, d_model)
        self.feat_proj = nn.Linear(feat_dim, d_model)
        self.edge_emb = nn.Embedding(n_edge_types, d_model)
        self.msg_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.attn_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.bag_mlp = nn.Sequential(
            nn.Linear(self.bag_in_dim, self.bag_dim),
            nn.LayerNorm(self.bag_dim),
            nn.GELU(),
            nn.Linear(self.bag_dim, self.bag_dim),
            nn.GELU(),
        )
        self.pkg_fusion = nn.Sequential(
            nn.Linear(3 * d_model + self.bag_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.clf_head = nn.Linear(d_model, 1)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )
        self.file_head = nn.Sequential(
            nn.Linear(2 * d_model + self.bag_dim, self.bag_dim),
            nn.LayerNorm(self.bag_dim),
            nn.GELU(),
            nn.Linear(self.bag_dim, 1),
        )

    def _empty_file_logit(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Exact logit for an isolated empty file (`TRIGGER_EXPORT`, zero edges/features)."""
        nt = torch.tensor([self.trigger_export_id], device=device, dtype=torch.long)
        nf0 = torch.zeros((1, self.feat_dim), device=device, dtype=dtype)
        h = F.gelu(self.node_emb(nt) + self.feat_proj(nf0))
        for norm in self.norms:
            h = norm(h)
        h_vec = h.squeeze(0)
        bag_empty = torch.zeros((1, self.bag_in_dim), device=device, dtype=dtype)
        bag_empty[0, self.trigger_export_id] = float(torch.log1p(torch.tensor(1.0)).item())
        bag_vec = self.bag_mlp(bag_empty).squeeze(0)
        return self.file_head(torch.cat([h_vec, h_vec, bag_vec], dim=-1)).squeeze(-1)

    def encode_single(
        self,
        node_types: torch.Tensor,
        node_features: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_types: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logit_scalar, l2_normalized_proj_vector)` for one TAC-Graph."""
        h = F.gelu(self.node_emb(node_types) + self.feat_proj(node_features))
        n_nodes = h.shape[0]
        for msg_mlp, norm in zip(self.msg_mlps, self.norms, strict=True):
            agg = torch.zeros_like(h)
            if edge_src.numel() > 0:
                m_in = torch.cat([h[edge_src], self.edge_emb(edge_types)], dim=-1)
                msgs = msg_mlp(m_in)
                agg.index_add_(0, edge_dst, msgs)
                deg = torch.zeros(n_nodes, 1, device=h.device, dtype=h.dtype)
                deg.index_add_(0, edge_dst, torch.ones((edge_dst.shape[0], 1), device=h.device, dtype=h.dtype))
                agg = agg / deg.clamp(min=1.0)
            h = norm(h + agg)

        weights = torch.softmax(self.attn_gate(h), dim=0)
        attn_pool = torch.sum(weights * h, dim=0)
        max_pool = torch.max(h, dim=0).values
        sum_log_pool = torch.log1p(torch.sum(F.relu(h), dim=0))
        node_grp = torch.zeros((n_nodes,), device=h.device, dtype=torch.long)
        bag39 = _compute_bag39_torch(
            node_types,
            node_features,
            edge_dst,
            edge_types,
            node_grp,
            1,
            self.n_node_types,
            self.n_edge_types,
        )
        bag_emb = self.bag_mlp(bag39).squeeze(0)
        pkg_repr = self.pkg_fusion(torch.cat([attn_pool, max_pool, sum_log_pool, bag_emb], dim=-1))
        logit = self.clf_head(pkg_repr).squeeze(-1)
        emb = F.normalize(self.proj_head(pkg_repr), p=2, dim=-1)
        return logit, emb

    def _encode_batch_nodes(
        self,
        graphs: list[dict[str, torch.Tensor]],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        int,
    ]:
        batch_size = len(graphs)
        sizes = [int(g["node_types"].shape[0]) for g in graphs]
        nt_all = torch.cat([g["node_types"] for g in graphs], dim=0)
        nf_all = torch.cat([g["node_features"] for g in graphs], dim=0)
        device = nf_all.device
        dtype = nf_all.dtype

        nfi_parts: list[torch.Tensor] = []
        for g, sz in zip(graphs, sizes, strict=True):
            nfi = g.get("node_file_idx")
            if nfi is None:
                nfi_parts.append(torch.zeros((sz,), device=device, dtype=torch.long))
            else:
                nfi_parts.append(nfi.to(device=device, dtype=torch.long))
        nfi_all = torch.cat(nfi_parts, dim=0)

        offsets: list[int] = []
        running = 0
        for sz in sizes:
            offsets.append(running)
            running += sz
        graph_idx = torch.cat(
            [torch.full((sz,), gi, device=device, dtype=torch.long) for gi, sz in enumerate(sizes)],
            dim=0,
        )

        edge_srcs = [g["edge_src"] + off for g, off in zip(graphs, offsets, strict=True) if g["edge_src"].numel() > 0]
        if edge_srcs:
            esrc_all = torch.cat(edge_srcs, dim=0)
            edst_all = torch.cat(
                [g["edge_dst"] + off for g, off in zip(graphs, offsets, strict=True) if g["edge_dst"].numel() > 0],
                dim=0,
            )
            et_all = torch.cat([g["edge_types"] for g in graphs if g["edge_types"].numel() > 0], dim=0)
            deg = torch.zeros((running, 1), device=device, dtype=dtype)
            deg.index_add_(0, edst_all, torch.ones((edst_all.shape[0], 1), device=device, dtype=dtype))
            deg_clamped = deg.clamp(min=1.0)
            has_edges = True
        else:
            esrc_all = torch.empty((0,), device=device, dtype=torch.long)
            edst_all = esrc_all
            et_all = esrc_all
            has_edges = False
            deg_clamped = torch.empty((0, 1), device=device, dtype=dtype)

        h = F.gelu(self.node_emb(nt_all) + self.feat_proj(nf_all))
        for msg_mlp, norm in zip(self.msg_mlps, self.norms, strict=True):
            agg = torch.zeros_like(h)
            if has_edges:
                m_in = torch.cat([h[esrc_all], self.edge_emb(et_all)], dim=-1)
                msgs = msg_mlp(m_in)
                agg.index_add_(0, edst_all, msgs)
                agg = agg / deg_clamped
            h = norm(h + agg)

        return h, graph_idx, nt_all, nf_all, esrc_all, edst_all, et_all, nfi_all, has_edges, batch_size

    def _pkg_readout(
        self,
        h: torch.Tensor,
        graph_idx: torch.Tensor,
        nt_all: torch.Tensor,
        nf_all: torch.Tensor,
        edst_all: torch.Tensor,
        et_all: torch.Tensor,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = h.device
        dtype = h.dtype
        raw_scores = self.attn_gate(h).squeeze(-1)
        max_per_g = torch.zeros((batch_size,), device=device, dtype=dtype)
        max_per_g.scatter_reduce_(0, graph_idx, raw_scores, reduce="amax", include_self=False)
        exp_scores = torch.exp(raw_scores - max_per_g[graph_idx])
        sum_exp = torch.zeros((batch_size,), device=device, dtype=dtype)
        sum_exp.index_add_(0, graph_idx, exp_scores)
        weights = (exp_scores / sum_exp[graph_idx].clamp(min=1e-12)).unsqueeze(-1)

        attn_pool = torch.zeros((batch_size, self.d_model), device=device, dtype=dtype)
        attn_pool.index_add_(0, graph_idx, weights * h)

        max_pool = torch.zeros((batch_size, self.d_model), device=device, dtype=dtype)
        max_pool.scatter_reduce_(
            0,
            graph_idx.unsqueeze(-1).expand(-1, self.d_model),
            h,
            reduce="amax",
            include_self=False,
        )

        relu_sum = torch.zeros((batch_size, self.d_model), device=device, dtype=dtype)
        relu_sum.index_add_(0, graph_idx, F.relu(h))
        sum_log_pool = torch.log1p(relu_sum)

        bag39 = _compute_bag39_torch(
            nt_all,
            nf_all,
            edst_all,
            et_all,
            graph_idx,
            batch_size,
            self.n_node_types,
            self.n_edge_types,
        )
        bag_emb = self.bag_mlp(bag39)
        pkg_repr = self.pkg_fusion(torch.cat([attn_pool, max_pool, sum_log_pool, bag_emb], dim=-1))
        logits = self.clf_head(pkg_repr).squeeze(-1)
        projs = F.normalize(self.proj_head(pkg_repr), p=2, dim=-1)
        return logits, projs

    def _score_active_files(
        self,
        h: torch.Tensor,
        graph_idx: torch.Tensor,
        nt_all: torch.Tensor,
        nf_all: torch.Tensor,
        edst_all: torch.Tensor,
        et_all: torch.Tensor,
        nfi_all: torch.Tensor,
        stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every active code-file subgraph `(g_i, file_idx >= 0)` inside batch graphs."""
        device = h.device
        dtype = h.dtype
        active_mask = nfi_all >= 0
        if not torch.any(active_mask):
            return (
                torch.empty((0,), device=device, dtype=torch.long),
                torch.empty((0,), device=device, dtype=dtype),
            )

        keys_active = graph_idx[active_mask] * stride + nfi_all[active_mask]
        uniq_keys, inv = torch.unique(keys_active, sorted=True, return_inverse=True)
        n_files = int(uniq_keys.shape[0])

        node_grp = torch.full((h.shape[0],), -1, device=device, dtype=torch.long)
        node_grp[active_mask] = inv

        h_act = h[active_mask]
        raw_scores = self.attn_gate(h_act).squeeze(-1)
        max_sc = torch.zeros((n_files,), device=device, dtype=dtype)
        max_sc.scatter_reduce_(0, inv, raw_scores, reduce="amax", include_self=False)
        exp_sc = torch.exp(raw_scores - max_sc[inv])
        sum_exp = torch.zeros((n_files,), device=device, dtype=dtype)
        sum_exp.index_add_(0, inv, exp_sc)
        w = (exp_sc / sum_exp[inv].clamp(min=1e-12)).unsqueeze(-1)

        attn_f = torch.zeros((n_files, self.d_model), device=device, dtype=dtype)
        attn_f.index_add_(0, inv, w * h_act)

        max_f = torch.zeros((n_files, self.d_model), device=device, dtype=dtype)
        max_f.scatter_reduce_(
            0,
            inv.unsqueeze(-1).expand(-1, self.d_model),
            h_act,
            reduce="amax",
            include_self=False,
        )

        bag39_f = _compute_bag39_torch(
            nt_all,
            nf_all,
            edst_all,
            et_all,
            node_grp,
            n_files,
            self.n_node_types,
            self.n_edge_types,
        )
        bag_f = self.bag_mlp(bag39_f)
        file_logits = self.file_head(torch.cat([attn_f, max_f, bag_f], dim=-1)).squeeze(-1)
        return uniq_keys, file_logits

    def forward_batch(self, graphs: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        if not graphs:
            device = self.clf_head.weight.device
            dtype = self.clf_head.weight.dtype
            return (
                torch.empty((0,), device=device, dtype=dtype),
                torch.empty((0, self.proj_dim), device=device, dtype=dtype),
            )
        sizes = [int(g["node_types"].shape[0]) for g in graphs]
        if any(n == 0 for n in sizes):
            logits_fb: list[torch.Tensor] = []
            projs_fb: list[torch.Tensor] = []
            for g in graphs:
                lg, pr = self.encode_single(
                    g["node_types"],
                    g["node_features"],
                    g["edge_src"],
                    g["edge_dst"],
                    g["edge_types"],
                )
                logits_fb.append(lg)
                projs_fb.append(pr)
            return torch.stack(logits_fb, dim=0), torch.stack(projs_fb, dim=0)

        h, graph_idx, nt_all, nf_all, _esrc, edst_all, et_all, _nfi, _he, batch_size = self._encode_batch_nodes(graphs)
        return self._pkg_readout(h, graph_idx, nt_all, nf_all, edst_all, et_all, batch_size)

    def forward_batch_mil(
        self,
        graphs: list[dict[str, torch.Tensor]],
        n_code_files: list[int],
        is_code_mal: torch.Tensor,
        is_benign: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(pkg_logits, proj_embs, file_mil_loss)` jointly supervising package + per-file MIL heads."""
        if not graphs:
            device = self.clf_head.weight.device
            dtype = self.clf_head.weight.dtype
            return (
                torch.empty((0,), device=device, dtype=dtype),
                torch.empty((0, self.proj_dim), device=device, dtype=dtype),
                torch.zeros((), device=device, dtype=dtype),
            )

        h, graph_idx, nt_all, nf_all, _esrc, edst_all, et_all, nfi_all, _he, batch_size = self._encode_batch_nodes(graphs)
        logits, projs = self._pkg_readout(h, graph_idx, nt_all, nf_all, edst_all, et_all, batch_size)
        device = h.device
        dtype = h.dtype

        max_nfi = int(nfi_all.max().item()) if nfi_all.numel() > 0 else 0
        stride = max(1, max_nfi + 2)
        uniq_keys, active_file_logits = self._score_active_files(
            h, graph_idx, nt_all, nf_all, edst_all, et_all, nfi_all, stride
        )
        empty_logit = self._empty_file_logit(device, dtype)

        if uniq_keys.numel() > 0:
            active_g_idx = torch.div(uniq_keys, stride, rounding_mode="floor")
            max_active = torch.zeros((batch_size,), device=device, dtype=dtype)
            max_active.scatter_reduce_(0, active_g_idx, active_file_logits, reduce="amax", include_self=False)
            n_active = torch.zeros((batch_size,), device=device, dtype=torch.long)
            n_active.index_add_(0, active_g_idx, torch.ones_like(active_g_idx))
        else:
            active_g_idx = torch.empty((0,), device=device, dtype=torch.long)
            max_active = torch.zeros((batch_size,), device=device, dtype=dtype)
            n_active = torch.zeros((batch_size,), device=device, dtype=torch.long)

        ncf_t = torch.tensor(n_code_files, device=device, dtype=torch.long)
        has_code = ncf_t > 0
        mil_loss = torch.zeros((), device=device, dtype=dtype)
        if torch.any(has_code):
            has_any_active = n_active > 0
            has_pruned_empty = n_active < ncf_t
            both = has_any_active & has_pruned_empty
            max_f = torch.where(has_any_active, max_active, empty_logit.expand(batch_size))
            if torch.any(both):
                max_f = torch.where(both, torch.maximum(max_active, empty_logit), max_f)
            mil_max_bce = F.binary_cross_entropy_with_logits(max_f[has_code], is_code_mal[has_code].to(dtype))
            mil_loss = mil_loss + mil_max_bce

        ben_terms: list[torch.Tensor] = []
        if active_g_idx.numel() > 0:
            ben_active = is_benign[active_g_idx]
            if torch.any(ben_active):
                ben_terms.append(active_file_logits[ben_active])
        ben_has_empty = is_benign & has_code & (n_active < ncf_t)
        n_ben_empty = int(ben_has_empty.sum().item())
        if n_ben_empty > 0:
            ben_terms.append(empty_logit.repeat(n_ben_empty))
        if ben_terms:
            ben_cat = torch.cat(ben_terms, dim=0)
            mil_loss = mil_loss + 0.5 * F.binary_cross_entropy_with_logits(ben_cat, torch.zeros_like(ben_cat))

        return logits, projs, mil_loss

    def forward_pkg_files_batch(
        self,
        graphs: list[dict[str, torch.Tensor]],
        target_file_idxs: list[list[int]],
    ) -> list[torch.Tensor]:
        """Score requested `target_file_idxs` per package inside full cross-file package-graph context."""
        if not graphs:
            return []
        h, graph_idx, nt_all, nf_all, _esrc, edst_all, et_all, nfi_all, _he, _bs = self._encode_batch_nodes(graphs)
        device = h.device
        dtype = h.dtype
        max_req = max((max(idxs, default=0) for idxs in target_file_idxs), default=0)
        max_nfi = int(nfi_all.max().item()) if nfi_all.numel() > 0 else 0
        stride = max(1, max(max_req, max_nfi) + 2)
        uniq_keys, active_file_logits = self._score_active_files(
            h, graph_idx, nt_all, nf_all, edst_all, et_all, nfi_all, stride
        )
        empty_logit = self._empty_file_logit(device, dtype)

        out: list[torch.Tensor] = []
        n_uniq = int(uniq_keys.numel())
        for g_i, req_idxs in enumerate(target_file_idxs):
            if not req_idxs:
                out.append(torch.empty((0,), device=device, dtype=dtype))
                continue
            f_t = torch.tensor(req_idxs, device=device, dtype=torch.long)
            if n_uniq == 0:
                out.append(empty_logit.repeat(len(req_idxs)))
                continue
            q_keys = g_i * stride + f_t.clamp(min=0)
            pos = torch.searchsorted(uniq_keys, q_keys)
            pos_safe = pos.clamp(max=n_uniq - 1)
            hit = (f_t >= 0) & (pos < n_uniq) & (uniq_keys[pos_safe] == q_keys)
            vals = torch.where(hit, active_file_logits[pos_safe], empty_logit.expand(len(req_idxs)))
            out.append(vals)
        return out


class MOLOTM3FlatSequenceEncoder(nn.Module):
    """Matched-capacity (<15M) single-file flat activity sequence encoder (`Arm-4 MOLOT-M3` baseline)."""

    def __init__(self, vocab_size: int = 32, d_model: int = 128, n_layers: int = 3) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                )
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.attn = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.clf_head = nn.Linear(d_model, 1)

    def forward_single(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode `[L]` flat token ids of a single file or package into a logit scalar."""
        h = self.tok_emb(token_ids).unsqueeze(0).transpose(1, 2)  # [1, D, L]
        for blk, norm in zip(self.blocks, self.norms, strict=True):
            h_res = h + blk(h)
            h = norm(h_res.transpose(1, 2)).transpose(1, 2)
        h_seq = h.squeeze(0).transpose(0, 1)  # [L, D]
        w = torch.softmax(self.attn(h_seq), dim=0)
        pooled = torch.sum(w * h_seq, dim=0)
        return self.clf_head(pooled).squeeze(-1)

    def forward_batch(self, token_id_seqs: list[torch.Tensor]) -> torch.Tensor:
        """Encode a batch of variable-length `[L_i]` token id sequences with masked convolutions & pooling."""
        if not token_id_seqs:
            return torch.empty((0,), device=self.clf_head.weight.device, dtype=self.clf_head.weight.dtype)
        batch_size = len(token_id_seqs)
        lengths = [max(1, int(s.numel())) for s in token_id_seqs]
        max_len = max(lengths)
        device = self.tok_emb.weight.device
        padded = torch.zeros((batch_size, max_len), device=device, dtype=torch.long)
        valid_mask = torch.zeros((batch_size, max_len), device=device, dtype=torch.bool)
        for idx, seq in enumerate(token_id_seqs):
            if seq.numel() == 0:
                padded[idx, 0] = 1
                valid_mask[idx, 0] = True
            else:
                ln = int(seq.numel())
                padded[idx, :ln] = seq.to(device=device, dtype=torch.long)
                valid_mask[idx, :ln] = True

        conv_mask = valid_mask.unsqueeze(1).to(dtype=self.tok_emb.weight.dtype)  # [B, 1, L]
        h = self.tok_emb(padded).transpose(1, 2) * conv_mask
        for blk, norm in zip(self.blocks, self.norms, strict=True):
            h_blk = h
            for mod in blk:
                h_blk = mod(h_blk)
                if isinstance(mod, nn.Conv1d):
                    h_blk = h_blk * conv_mask
            h_res = h + h_blk
            h = norm(h_res.transpose(1, 2)).transpose(1, 2) * conv_mask

        h_seq = h.transpose(1, 2)  # [B, L, D]
        scores = self.attn(h_seq).squeeze(-1).masked_fill(~valid_mask, float("-inf"))
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = torch.sum(w * h_seq, dim=1)
        return self.clf_head(pooled).squeeze(-1)

    def forward_pkg_batch(self, pkg_file_seqs: list[list[torch.Tensor]]) -> torch.Tensor:
        """Evaluate per-file MIL `max_f logit_f` package logits preserving file-level calibration."""
        if not pkg_file_seqs:
            return torch.empty((0,), device=self.clf_head.weight.device, dtype=self.clf_head.weight.dtype)
        flat_seqs: list[torch.Tensor] = []
        pkg_indices: list[int] = []
        device = self.tok_emb.weight.device
        for pkg_i, files in enumerate(pkg_file_seqs):
            if not files:
                flat_seqs.append(torch.tensor([1], device=device, dtype=torch.long))
                pkg_indices.append(pkg_i)
            else:
                for seq in files:
                    flat_seqs.append(seq)
                    pkg_indices.append(pkg_i)
        file_logits = self.forward_batch(flat_seqs)
        pkg_idx_t = torch.tensor(pkg_indices, device=file_logits.device, dtype=torch.long)
        pkg_logits = torch.full(
            (len(pkg_file_seqs),),
            float("-inf"),
            device=file_logits.device,
            dtype=file_logits.dtype,
        )
        pkg_logits.scatter_reduce_(0, pkg_idx_t, file_logits, reduce="amax", include_self=True)
        return pkg_logits


class CerebroScrubbedEncoder(MOLOTM3FlatSequenceEncoder):
    """Matched-capacity (`Arm-3`) sequence encoder over scrubbed Cerebro execution call sequences."""


class CapabilityMatchedContrastiveLoss(nn.Module):
    """Asymmetric Malicious-Anchor cluster-disjoint SupCon with hard-benign denominator upweighting."""

    def __init__(self, tau: float = 0.15, hard_neg_weight: float = 2.0, margin: float | None = None) -> None:
        super().__init__()
        _ = margin  # Deprecated legacy argument kept only for optional compatibility.
        self.tau = tau
        self.hard_neg_weight = hard_neg_weight

    def forward(
        self,
        emb: torch.Tensor,
        labels: torch.Tensor,
        cluster_ids: list[str],
        hard_benign_mask: torch.Tensor,
        has_sink_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pull cross-cluster sink-bearing positives together against all benigns without collapsing benign clusters."""
        n = emb.shape[0]
        if n < 2:
            return emb.sum() * 0.0
        z = F.normalize(emb, p=2, dim=-1)
        sim_scaled = (z @ z.T) / max(self.tau, 1e-3)

        cid_map: dict[str, int] = {}
        cids_t = torch.tensor(
            [cid_map.setdefault(c, len(cid_map)) for c in cluster_ids],
            device=z.device,
            dtype=torch.long,
        )
        diff_cluster = cids_t[:, None] != cids_t[None, :]
        not_self = ~torch.eye(n, device=z.device, dtype=torch.bool)
        is_pos = labels > 0.5
        is_neg = ~is_pos
        valid_pos = is_pos if has_sink_mask is None else (is_pos & has_sink_mask.to(device=z.device, dtype=torch.bool))

        pos_pair_mask = (valid_pos[:, None] & valid_pos[None, :]) & diff_cluster & not_self
        denom_mask = not_self & (diff_cluster | (is_pos[:, None] != is_pos[None, :]))

        weight = torch.ones((n, n), device=z.device, dtype=z.dtype)
        hb = hard_benign_mask.to(device=z.device, dtype=torch.bool)
        hard_opp = is_pos[:, None] & is_neg[None, :] & hb[None, :]
        if self.hard_neg_weight != 1.0:
            weight = torch.where(hard_opp, torch.full_like(weight, float(self.hard_neg_weight)), weight)

        denom_logits = (sim_scaled + torch.log(weight.clamp(min=1e-6))).masked_fill(~denom_mask, float("-inf"))
        valid_anchors = pos_pair_mask.any(dim=1) & denom_mask.any(dim=1)
        if not torch.any(valid_anchors):
            return emb.sum() * 0.0

        log_denom_va = torch.logsumexp(denom_logits[valid_anchors], dim=-1, keepdim=True)
        log_probs_va = sim_scaled[valid_anchors] - log_denom_va
        pm_va = pos_pair_mask[valid_anchors]
        anchor_losses = -(log_probs_va.masked_fill(~pm_va, 0.0).sum(dim=-1) / pm_va.sum(dim=-1).to(z.dtype))
        return anchor_losses.mean()
