#!/usr/bin/env python3
"""Audited 6-arm Stage 3 training & evaluation runner for Paper 5R (`CapFlow-SSC v1.3`).

Implements matched `<15M` training/evaluation under strict 5-fold cluster-disjoint CV with
val-locked `FPR <= 1.0%` thresholds (and natural-distribution benign validation file-level threshold
locking), zero OMCBench leakage, paired cluster-bootstrap CIs, micro-package & size-matched strata,
6 evasion subtypes, multi-scale bag-skip readout, asymmetric Malicious-Anchor SupCon (`proj_head`),
joint in-context per-file MIL supervision, and `--cpu-smoke` verification across all 6 arms:
  1. `arm1_shortcut_only_tabular`
  2. `arm2_malguard_tac_bag_gbdt`
  3. `arm3_cerebro_scrubbed`
  4. `arm4_molot_m3_matched`
  5. `arm5_tac_graph_no_con`
  6. `arm6_capflow_ssc_full`
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capflow_ssc.models import (
    CapabilityMatchedContrastiveLoss,
    CerebroScrubbedEncoder,
    MOLOTM3FlatSequenceEncoder,
    TACGraphEncoder,
)
from capflow_ssc.tac_graph import MAX_MOLOT_FILES, extract_malguard_tac_bag_features

MOLOT_VOCAB: dict[str, int] = {
    "<PAD>": 0,
    "FILE_START": 1,
    "UNMAPPED_PAD": 2,
    "CALL_DECODE_STAGE": 3,
    "CALL_NET_EGRESS": 4,
    "CALL_PROC_EXEC": 5,
    "CALL_DYN_EVAL": 6,
    "CALL_FS_WRITE": 7,
    "ARG_URL_LITERAL": 8,
    "ARG_IP_LITERAL": 9,
    "ARG_ENV_REF": 10,
    "ARG_OTHER": 11,
    "CALL_CRED_READ": 12,
    "CALL_ENV_READ": 13,
}

TAC_D_MODEL = 136
SEQ_D_MODEL = 128
N_LAYERS = 3
FILE_MIL_WEIGHT = 0.35

EVASION_SUBTYPE_KEYS: tuple[str, ...] = (
    "ev_pkg_json_bash_hook",
    "ev_pypi_setup_hook",
    "ev_cross_file_split",
    "ev_decode_dyn_eval",
    "ev_obf_high_entropy_hex",
    "ev_env_cred_exfil",
)

ARM_NAMES: tuple[str, ...] = (
    "arm1_shortcut_only_tabular",
    "arm2_malguard_tac_bag_gbdt",
    "arm3_cerebro_scrubbed",
    "arm4_molot_m3_matched",
    "arm5_tac_graph_no_con",
    "arm6_capflow_ssc_full",
)


def load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for ln in gz:
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def encode_molot_pkg_files(
    seq_list: list[list[str]],
    *,
    max_files: int = MAX_MOLOT_FILES,
    max_len: int = 256,
) -> list[torch.Tensor]:
    """Encode per-file MOLOT-M3 token sequences cleanly without package-concat truncation."""
    file_tensors: list[torch.Tensor] = []
    for file_toks in seq_list[:max_files]:
        ids = [MOLOT_VOCAB.get(tok, 2) for tok in file_toks[:max_len]]
        if not ids:
            ids = [1]
        file_tensors.append(torch.tensor(ids, dtype=torch.long))
    if not file_tensors:
        file_tensors.append(torch.tensor([1], dtype=torch.long))
    return file_tensors


def encode_cerebro_seq(toks: list[str], max_len: int = 256) -> torch.Tensor:
    ids = [MOLOT_VOCAB.get(tok, 2) for tok in toks[:max_len]]
    if not ids:
        ids = [1]
    return torch.tensor(ids, dtype=torch.long)


def _graph_to_tensors(tac_dict: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    nt = tac_dict["node_types"]
    if not nt:
        return {
            "node_types": torch.tensor([1], dtype=torch.long, device=device),
            "node_features": torch.zeros((1, 12), dtype=torch.float32, device=device),
            "edge_src": torch.empty((0,), dtype=torch.long, device=device),
            "edge_dst": torch.empty((0,), dtype=torch.long, device=device),
            "edge_types": torch.empty((0,), dtype=torch.long, device=device),
            "node_file_idx": torch.tensor([-1], dtype=torch.long, device=device),
        }
    nfi = tac_dict.get("node_file_idx")
    if not isinstance(nfi, list) or len(nfi) != len(nt):
        nfi = [0] * len(nt)
    return {
        "node_types": torch.tensor(nt, dtype=torch.long, device=device),
        "node_features": torch.tensor(tac_dict["node_features"], dtype=torch.float32, device=device),
        "edge_src": torch.tensor(tac_dict["edge_src"], dtype=torch.long, device=device),
        "edge_dst": torch.tensor(tac_dict["edge_dst"], dtype=torch.long, device=device),
        "edge_types": torch.tensor(tac_dict["edge_types"], dtype=torch.long, device=device),
        "node_file_idx": torch.tensor(nfi, dtype=torch.long, device=device),
    }


def _val_locked_threshold(y_val: np.ndarray, scores_val: np.ndarray, target_fpr: float = 0.01) -> float:
    neg = np.sort(scores_val[y_val == 0])
    if neg.size == 0:
        return 0.5
    max_fp = int(np.floor(target_fpr * neg.size))
    if max_fp <= 0:
        return float(neg[-1]) + 1e-7
    idx = max(0, neg.size - max_fp - 1)
    return float(neg[idx]) + 1e-7


def _safe_auc(y: np.ndarray, s: np.ndarray, sample_weight: np.ndarray | None = None) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return round(float(roc_auc_score(y, s, sample_weight=sample_weight)), 6)


def _safe_ap(y: np.ndarray, s: np.ndarray, sample_weight: np.ndarray | None = None) -> float | None:
    if int(np.sum(y == 1)) == 0:
        return None
    return round(float(average_precision_score(y, s, sample_weight=sample_weight)), 6)


def _evaluate_binary_slice(
    y: np.ndarray,
    scores: np.ndarray,
    preds: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    n = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if sample_weight is None:
        tpr = round(float(np.mean(preds[y == 1] == 1)), 6) if n_pos > 0 else None
        fpr = round(float(np.mean(preds[y == 0] == 1)), 6) if n_neg > 0 else None
    else:
        w_pos = sample_weight[y == 1]
        w_neg = sample_weight[y == 0]
        tpr = round(float(np.average((preds[y == 1] == 1).astype(np.float64), weights=w_pos)), 6) if n_pos > 0 else None
        fpr = round(float(np.average((preds[y == 0] == 1).astype(np.float64), weights=w_neg)), 6) if n_neg > 0 else None
    macro_f1 = (
        round(float(f1_score(y, preds, average="macro", sample_weight=sample_weight, zero_division=0)), 6)
        if n > 0 and n_pos > 0 and n_neg > 0
        else None
    )
    pos_f1 = (
        round(float(f1_score(y, preds, pos_label=1, sample_weight=sample_weight, zero_division=0)), 6)
        if n > 0 and n_pos > 0 and n_neg > 0
        else None
    )
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": _safe_auc(y, scores, sample_weight=sample_weight),
        "pr_auc": _safe_ap(y, scores, sample_weight=sample_weight),
        "tpr_at_val_1pct_fpr": tpr,
        "actual_fpr": fpr,
        "macro_f1": macro_f1,
        "pos_f1": pos_f1,
    }


def check_param_parity() -> dict[str, Any]:
    """Verify exact `<5%` parameter parity across neural encoder arms."""
    m3 = CerebroScrubbedEncoder(vocab_size=32, d_model=SEQ_D_MODEL, n_layers=N_LAYERS)
    m4 = MOLOTM3FlatSequenceEncoder(vocab_size=32, d_model=SEQ_D_MODEL, n_layers=N_LAYERS)
    m5 = TACGraphEncoder(d_model=TAC_D_MODEL, n_layers=N_LAYERS, proj_dim=64)
    counts = {
        "arm3_cerebro_scrubbed": sum(p.numel() for p in m3.parameters()),
        "arm4_molot_m3_matched": sum(p.numel() for p in m4.parameters()),
        "arm5_tac_graph_no_con": sum(p.numel() for p in m5.parameters()),
        "arm6_capflow_ssc_full": sum(p.numel() for p in m5.parameters()),
    }
    base = counts["arm4_molot_m3_matched"]
    max_delta_pct = round(max(abs(v - base) / base for v in counts.values()), 6)
    assert max_delta_pct < 0.05, f"Neural arm param parity violated: {counts} ({max_delta_pct:.4%})"
    assert max(counts.values()) < 15_000_000
    return {"param_counts": counts, "max_param_delta_pct": max_delta_pct}


def verify_zero_leak_contracts(records: list[dict[str, Any]]) -> None:
    fold_clusters: dict[int, set[str]] = defaultdict(set)
    for r in records:
        assert "raw_code" not in r and "package_name" not in r, "Identifier leak detected in frozen records!"
        fold_clusters[int(r["fold"])].add(str(r["cluster_id"]))
    folds = sorted(fold_clusters)
    for i, f1 in enumerate(folds):
        for f2 in folds[i + 1 :]:
            assert not (fold_clusters[f1] & fold_clusters[f2]), f"Cluster overlap between folds {f1} and {f2}"


def _build_neural_model(arm: str, device: torch.device) -> torch.nn.Module:
    if arm == "arm3_cerebro_scrubbed":
        return CerebroScrubbedEncoder(vocab_size=32, d_model=SEQ_D_MODEL, n_layers=N_LAYERS).to(device)
    if arm == "arm4_molot_m3_matched":
        return MOLOTM3FlatSequenceEncoder(vocab_size=32, d_model=SEQ_D_MODEL, n_layers=N_LAYERS).to(device)
    if arm in ("arm5_tac_graph_no_con", "arm6_capflow_ssc_full"):
        return TACGraphEncoder(d_model=TAC_D_MODEL, n_layers=N_LAYERS, proj_dim=64).to(device)
    raise ValueError(f"Not a neural arm: {arm}")


@torch.no_grad()
def _predict_neural_arm(
    model: torch.nn.Module,
    arm: str,
    records: list[dict[str, Any]],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    *,
    single_file_mode: bool = False,
) -> np.ndarray:
    model.eval()
    probs = np.zeros(len(indices), dtype=np.float64)
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        if arm == "arm3_cerebro_scrubbed":
            seqs = [encode_cerebro_seq(records[int(i)]["cerebro_tokens"]) for i in chunk]
            logits = model.forward_batch(seqs)  # type: ignore[attr-defined]
        elif arm == "arm4_molot_m3_matched":
            if single_file_mode:
                seqs = [encode_molot_pkg_files(records[int(i)]["molot_m3_tokens"], max_files=1)[0] for i in chunk]
                logits = model.forward_batch(seqs)  # type: ignore[attr-defined]
            else:
                pkg_files = [encode_molot_pkg_files(records[int(i)]["molot_m3_tokens"]) for i in chunk]
                logits = model.forward_pkg_batch(pkg_files)  # type: ignore[attr-defined]
        else:
            graphs = [_graph_to_tensors(records[int(i)]["tac_graph"], device) for i in chunk]
            logits, _ = model.forward_batch(graphs)  # type: ignore[attr-defined]
        probs[start : start + len(chunk)] = torch.sigmoid(logits).detach().cpu().numpy()
    return probs


@torch.no_grad()
def _predict_tac_in_context_files(
    model: TACGraphEncoder,
    pkg_records: list[dict[str, Any]],
    queries: list[tuple[int, int]],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Score `(pkg_idx, tac_file_idx)` in full package TAC-Graph context without stripping hook reachability."""
    model.eval()
    if not queries:
        return np.empty(0, dtype=np.float64)
    probs = np.zeros(len(queries), dtype=np.float64)
    by_pkg: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for q_pos, (p_idx, f_idx) in enumerate(queries):
        by_pkg[p_idx].append((q_pos, f_idx))
    pkg_keys = sorted(by_pkg)
    for start in range(0, len(pkg_keys), batch_size):
        p_chunk = pkg_keys[start : start + batch_size]
        graphs = [_graph_to_tensors(pkg_records[p_i]["tac_graph"], device) for p_i in p_chunk]
        target_f_lists = [[f_i for _, f_i in by_pkg[p_i]] for p_i in p_chunk]
        logits_list = model.forward_pkg_files_batch(graphs, target_f_lists)
        for p_i, lg_t in zip(p_chunk, logits_list, strict=True):
            p_vals = torch.sigmoid(lg_t).detach().cpu().numpy()
            for (q_pos, _), val in zip(by_pkg[p_i], p_vals, strict=True):
                probs[q_pos] = float(val)
    return probs


def _train_eval_neural_fold(
    arm: str,
    records: list[dict[str, Any]],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    omc_records: list[dict[str, Any]],
    omc_file_recs: list[dict[str, Any]],
    va_file_recs: list[dict[str, Any]],
    pkg_id_to_idx: dict[str, int],
    *,
    seed: int,
    fold_id: int,
    epochs: int,
    batch_size: int,
    lambda_con: float,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed + fold_id * 37)
    np_rng = np.random.default_rng(seed + fold_id * 37)
    model = _build_neural_model(arm, device)
    con_fn = CapabilityMatchedContrastiveLoss(tau=0.15, hard_neg_weight=2.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    init_snap = [p.detach().clone() for p in model.parameters()]
    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    y_val = np.asarray([int(records[int(i)]["label"]) for i in va_idx], dtype=np.int64)
    last_loss = 0.0
    half_epochs = max(1, epochs // 2)

    for _epoch in range(epochs):
        model.train()
        if _epoch < half_epochs:
            eff_lambda_con = lambda_con
        else:
            progress = (_epoch - half_epochs) / max(1, epochs - half_epochs)
            eff_lambda_con = lambda_con * 0.5 * (1.0 + math.cos(math.pi * progress))

        perm = tr_idx.copy()
        np_rng.shuffle(perm)
        for start in range(0, len(perm), batch_size):
            chunk = perm[start : start + batch_size]
            y_t = torch.tensor([float(records[int(i)]["label"]) for i in chunk], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            if arm == "arm3_cerebro_scrubbed":
                seqs = [encode_cerebro_seq(records[int(i)]["cerebro_tokens"]) for i in chunk]
                logits = model.forward_batch(seqs)  # type: ignore[attr-defined]
                loss = F.binary_cross_entropy_with_logits(logits, y_t)
            elif arm == "arm4_molot_m3_matched":
                pkg_files = [encode_molot_pkg_files(records[int(i)]["molot_m3_tokens"]) for i in chunk]
                logits = model.forward_pkg_batch(pkg_files)  # type: ignore[attr-defined]
                loss = F.binary_cross_entropy_with_logits(logits, y_t)
            else:
                assert isinstance(model, TACGraphEncoder)
                graphs = [_graph_to_tensors(records[int(i)]["tac_graph"], device) for i in chunk]
                n_code_files_b = [
                    int(
                        records[int(i)]["tac_graph"]
                        .get("raw_stats", {})
                        .get("n_code_files", records[int(i)].get("code_file_count", 0))
                    )
                    for i in chunk
                ]
                is_code_mal_b = torch.tensor(
                    [
                        bool(
                            int(records[int(i)]["label"]) == 1
                            and not records[int(i)]["strata"].get("is_pkg_json_only_bash_hook", False)
                        )
                        for i in chunk
                    ],
                    dtype=torch.bool,
                    device=device,
                )
                is_benign_b = y_t < 0.5
                logits, embs, file_mil = model.forward_batch_mil(
                    graphs,
                    n_code_files_b,
                    is_code_mal_b,
                    is_benign_b,
                )
                bce = F.binary_cross_entropy_with_logits(logits, y_t)
                if arm == "arm5_tac_graph_no_con":
                    loss = bce + FILE_MIL_WEIGHT * file_mil
                else:
                    cids = [str(records[int(i)]["cluster_id"]) for i in chunk]
                    hard_m = torch.tensor(
                        [bool(records[int(i)]["strata"]["is_hard_benign"]) for i in chunk],
                        dtype=torch.bool,
                        device=device,
                    )
                    has_sink_m = torch.tensor(
                        [bool(records[int(i)]["static_rule_flags"]["has_sensitive_cap"]) for i in chunk],
                        dtype=torch.bool,
                        device=device,
                    )
                    con = con_fn(embs, y_t, cids, hard_m, has_sink_mask=has_sink_m)
                    loss = bce + FILE_MIL_WEIGHT * file_mil + eff_lambda_con * con
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            last_loss = float(loss.item())

        scheduler.step()
        va_p = _predict_neural_arm(model, arm, records, va_idx, device, batch_size)
        eps = 1e-6
        va_clip = np.clip(va_p, eps, 1.0 - eps)
        val_bce = float(-np.mean(y_val * np.log(va_clip) + (1.0 - y_val) * np.log(1.0 - va_clip)))
        if val_bce < best_val_loss:
            best_val_loss = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    delta_sum = sum(
        float((p.detach().cpu() - b.cpu()).abs().sum().item())
        for p, b in zip(model.parameters(), init_snap, strict=True)
    )
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    s_va = _predict_neural_arm(model, arm, records, va_idx, device, batch_size)
    s_te = _predict_neural_arm(model, arm, records, te_idx, device, batch_size)
    omc_idx = np.arange(len(omc_records), dtype=np.int64)
    s_omc = _predict_neural_arm(model, arm, omc_records, omc_idx, device, batch_size) if len(omc_records) else np.empty(0)
    if isinstance(model, TACGraphEncoder):
        if omc_file_recs and omc_records:
            omc_queries = [(int(r["pkg_idx"]), int(r.get("tac_file_idx", -1))) for r in omc_file_recs]
            s_omc_file = _predict_tac_in_context_files(model, omc_records, omc_queries, device, batch_size)
        else:
            s_omc_file = np.empty(0)
        if va_file_recs:
            s_va_files = np.zeros(len(va_file_recs), dtype=np.float64)
            in_ctx_positions: list[int] = []
            in_ctx_queries: list[tuple[int, int]] = []
            fb_positions: list[int] = []
            for pos, bf in enumerate(va_file_recs):
                pid = str(bf.get("pkg_id") or "")
                tf_idx = int(bf.get("tac_file_idx", -1))
                if pid in pkg_id_to_idx and tf_idx >= 0:
                    in_ctx_positions.append(pos)
                    in_ctx_queries.append((pkg_id_to_idx[pid], tf_idx))
                else:
                    fb_positions.append(pos)
            if in_ctx_queries:
                ctx_probs = _predict_tac_in_context_files(model, records, in_ctx_queries, device, batch_size)
                for pos, pr in zip(in_ctx_positions, ctx_probs, strict=True):
                    s_va_files[pos] = pr
            if fb_positions:
                fb_idx = np.asarray(fb_positions, dtype=np.int64)
                fb_probs = _predict_neural_arm(model, arm, va_file_recs, fb_idx, device, batch_size, single_file_mode=True)
                for pos, pr in zip(fb_positions, fb_probs, strict=True):
                    s_va_files[pos] = pr
        else:
            s_va_files = np.empty(0)
    else:
        omc_f_idx = np.arange(len(omc_file_recs), dtype=np.int64)
        s_omc_file = (
            _predict_neural_arm(model, arm, omc_file_recs, omc_f_idx, device, batch_size, single_file_mode=True)
            if len(omc_file_recs)
            else np.empty(0)
        )
        va_f_idx = np.arange(len(va_file_recs), dtype=np.int64)
        s_va_files = (
            _predict_neural_arm(model, arm, va_file_recs, va_f_idx, device, batch_size, single_file_mode=True)
            if len(va_file_recs)
            else np.empty(0)
        )
    return {
        "s_va": s_va,
        "s_te": s_te,
        "s_omc": s_omc,
        "s_omc_file": s_omc_file,
        "s_va_files": s_va_files,
        "last_loss": last_loss,
        "best_val_bce": best_val_loss,
        "param_delta_sum": delta_sum,
    }


def _cluster_bootstrap_delta_ci(
    y: np.ndarray,
    cluster_ids: np.ndarray,
    scores_a: np.ndarray,
    preds_a: np.ndarray,
    scores_b: np.ndarray,
    preds_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute paired cluster-bootstrap 95% CIs for `arm_a - arm_b` (`arm6 - baseline`)."""
    rng = np.random.default_rng(seed)
    clu_to_idx: dict[str, np.ndarray] = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        groups[str(cid)].append(idx)
    keys = sorted(groups)
    for k in keys:
        clu_to_idx[k] = np.asarray(groups[k], dtype=np.int64)
    n_clusters = len(keys)

    def _stats(idx_arr: np.ndarray) -> tuple[float, float, float]:
        yy = y[idx_arr]
        pos = yy == 1
        neg = yy == 0
        tpr_diff = float(np.mean(preds_a[idx_arr][pos] == 1) - np.mean(preds_b[idx_arr][pos] == 1)) if np.any(pos) else 0.0
        fpr_diff = float(np.mean(preds_a[idx_arr][neg] == 1) - np.mean(preds_b[idx_arr][neg] == 1)) if np.any(neg) else 0.0
        auc_diff = (
            float(roc_auc_score(yy, scores_a[idx_arr]) - roc_auc_score(yy, scores_b[idx_arr]))
            if len(np.unique(yy)) >= 2
            else 0.0
        )
        return tpr_diff, fpr_diff, auc_diff

    point_tpr, point_fpr, point_auc = _stats(np.arange(len(y), dtype=np.int64))
    boot_tpr = np.zeros(n_boot, dtype=np.float64)
    boot_fpr = np.zeros(n_boot, dtype=np.float64)
    boot_auc = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_keys = rng.integers(0, n_clusters, size=n_clusters)
        boot_idx = np.concatenate([clu_to_idx[keys[k]] for k in sampled_keys])
        boot_tpr[b], boot_fpr[b], boot_auc[b] = _stats(boot_idx)

    return {
        "n_clusters": n_clusters,
        "n_boot": n_boot,
        "delta_tpr_at_1pct_fpr": round(point_tpr, 6),
        "delta_tpr_ci95": [round(float(np.quantile(boot_tpr, 0.025)), 6), round(float(np.quantile(boot_tpr, 0.975)), 6)],
        "delta_fpr_at_1pct": round(point_fpr, 6),
        "delta_fpr_ci95": [round(float(np.quantile(boot_fpr, 0.025)), 6), round(float(np.quantile(boot_fpr, 0.975)), 6)],
        "delta_auroc": round(point_auc, 6),
        "delta_auroc_ci95": [round(float(np.quantile(boot_auc, 0.025)), 6), round(float(np.quantile(boot_auc, 0.975)), 6)],
    }


def _select_cpu_smoke_subset(
    records: list[dict[str, Any]],
    omc_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select balanced deterministic fold-0/1/2+ subset preserving all strata for fast 0-GPU verification."""
    folds = sorted({int(r["fold"]) for r in records})
    val_f = 1 if 1 in folds else folds[-1]
    test_f = 0 if 0 in folds else folds[0]

    def _take_balanced(pool: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        pos = [r for r in pool if int(r["label"]) == 1][: limit // 2]
        neg_hard = [r for r in pool if int(r["label"]) == 0 and r["strata"]["is_hard_benign"]][: limit // 4]
        neg_other = [r for r in pool if int(r["label"]) == 0 and not r["strata"]["is_hard_benign"]][: limit // 4]
        used_ids = {r["pkg_id"] for r in (pos + neg_hard + neg_other)}
        rem_neg = [r for r in pool if int(r["label"]) == 0 and r["pkg_id"] not in used_ids]
        chosen = pos + neg_hard + neg_other
        for r in rem_neg:
            if len([x for x in chosen if int(x["label"]) == 0]) >= limit // 2:
                break
            chosen.append(r)
        for r in [x for x in pool if int(x["label"]) == 1 and x["pkg_id"] not in {c["pkg_id"] for c in chosen}]:
            if len(chosen) >= limit:
                break
            chosen.append(r)
        return chosen[:limit]

    tr_pool = [r for r in records if int(r["fold"]) not in (test_f, val_f)]
    if not tr_pool:
        tr_pool = [r for r in records if int(r["fold"]) != test_f]
    va_pool = [r for r in records if int(r["fold"]) == val_f]
    te_pool = [r for r in records if int(r["fold"]) == test_f]

    sub_records = _take_balanced(tr_pool, 64) + _take_balanced(va_pool, 32) + _take_balanced(te_pool, 32)
    omc_pos = [r for r in omc_records if int(r["label"]) == 1][:16]
    omc_neg = [r for r in omc_records if int(r["label"]) == 0][:16]
    return sub_records, omc_pos + omc_neg


def _collect_omc_file_eval_rows(omc_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray]:
    file_rows: list[dict[str, Any]] = []
    file_labels: list[int] = []
    for pkg_i, pkg in enumerate(omc_records):
        folder = str(pkg.get("folder_name") or "")
        for fr in pkg.get("file_records", []):
            fl = int(fr["file_label"])
            if fl in (0, 1):
                file_rows.append(
                    {
                        "pkg_idx": pkg_i,
                        "pkg_folder": folder,
                        "tac_file_idx": int(fr.get("tac_file_idx", -1)),
                        "label": fl,
                        "shortcut_features": fr["shortcut_features"],
                        "static_rule_flags": fr["static_rule_flags"],
                        "cerebro_tokens": fr.get("cerebro_tokens", ["FILE_START"]),
                        "molot_m3_tokens": fr["molot_m3_tokens"],
                        "tac_graph": fr["tac_graph"],
                    }
                )
                file_labels.append(fl)
    return file_rows, np.asarray(file_labels, dtype=np.int64)


def _compute_top1_mal_file_loc_acc(
    omc_file_recs: list[dict[str, Any]],
    omc_file_y: np.ndarray,
    omc_fs: np.ndarray,
) -> dict[str, Any]:
    """Compute tie-aware Top-1 malicious-file localization accuracy over multi-file malicious OMCBench packages."""
    by_pkg: dict[str, list[int]] = defaultdict(list)
    for idx, fr in enumerate(omc_file_recs):
        by_pkg[str(fr.get("pkg_folder") or "")].append(idx)
    accs: list[float] = []
    for folder in sorted(by_pkg):
        idxs = by_pkg[folder]
        if len(idxs) < 2:
            continue
        yy = omc_file_y[idxs]
        if not (np.any(yy == 1) and np.any(yy == 0)):
            continue
        ss = omc_fs[idxs]
        max_s = float(np.max(ss))
        top_mask = np.isclose(ss, max_s, rtol=0.0, atol=1e-12)
        accs.append(float(np.mean(yy[top_mask] == 1)))
    return {
        "top1_mal_file_loc_acc": round(float(np.mean(accs)), 6) if accs else None,
        "top1_mal_file_loc_pkgs_n": len(accs),
    }


def _stratified_cluster_split(
    indices: np.ndarray,
    y_all: np.ndarray,
    cids_all: np.ndarray,
    *,
    val_frac: float = 0.20,
    seed: int = 143,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically assign `val_frac` of positive & negative clusters to `src_va` (`NB-P5R-G2-2`)."""
    pos_clusters = sorted({str(cids_all[i]) for i in indices if int(y_all[i]) == 1})
    neg_clusters = sorted({str(cids_all[i]) for i in indices if int(y_all[i]) == 0})
    rng = np.random.default_rng(seed)
    va_clusters: set[str] = set()
    for cl_list in (pos_clusters, neg_clusters):
        if len(cl_list) >= 2:
            arr = list(cl_list)
            rng.shuffle(arr)
            k_val = max(1, min(len(arr) - 1, round(val_frac * len(arr))))
            va_clusters.update(arr[:k_val])
    if not va_clusters:
        return indices, indices
    va_mask = np.asarray([str(cids_all[i]) in va_clusters for i in indices], dtype=bool)
    tr_out = indices[~va_mask]
    va_out = indices[va_mask]
    if len(tr_out) == 0 or len(va_out) == 0:
        return indices, indices
    return tr_out, va_out


def _build_size_file_matched_mask(
    ev_mask: np.ndarray,
    eco_all: np.ndarray,
    y_all: np.ndarray,
    bytes_all: np.ndarray,
    files_all: np.ndarray,
    *,
    caliper: float = 0.75,
) -> np.ndarray:
    """Pair each malicious pkg with nearest unused same-ecosystem benign pkg on `(log1p(bytes), code_files)`."""
    matched = np.zeros(len(y_all), dtype=bool)
    for eco in sorted(set(eco_all.tolist())):
        mal_idxs = [int(i) for i in np.where(ev_mask & (eco_all == eco) & (y_all == 1))[0]]
        ben_idxs = [int(i) for i in np.where(ev_mask & (eco_all == eco) & (y_all == 0))[0]]
        if not mal_idxs or not ben_idxs:
            continue
        mal_idxs.sort(key=lambda i: (float(math.log1p(bytes_all[i])), float(files_all[i]), i))
        avail_ben = set(ben_idxs)
        for mi in mal_idxs:
            mb = float(math.log1p(bytes_all[mi]))
            mf = float(files_all[mi])
            best_bi: int | None = None
            best_d = caliper + 1.0
            for bi in sorted(avail_ben):
                d = abs(mb - float(math.log1p(bytes_all[bi]))) + 0.25 * abs(mf - float(files_all[bi]))
                if d <= caliper and d < best_d:
                    best_d = d
                    best_bi = bi
            if best_bi is not None:
                matched[mi] = True
                matched[best_bi] = True
                avail_ben.remove(best_bi)
    return matched


def _slice_size_medians(
    mask: np.ndarray,
    y_all: np.ndarray,
    bytes_all: np.ndarray,
    files_all: np.ndarray,
) -> dict[str, float | None]:
    m_pos = mask & (y_all == 1)
    m_neg = mask & (y_all == 0)
    return {
        "mal_median_bytes": round(float(np.median(bytes_all[m_pos])), 2) if np.any(m_pos) else None,
        "ben_median_bytes": round(float(np.median(bytes_all[m_neg])), 2) if np.any(m_neg) else None,
        "mal_median_files": round(float(np.median(files_all[m_pos])), 2) if np.any(m_pos) else None,
        "ben_median_files": round(float(np.median(files_all[m_neg])), 2) if np.any(m_neg) else None,
    }


def _fallback_benign_val_files(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct fallback single-file benign validation pool preferring natural benign sources."""
    natural_sources = {"benign_npm_general", "benign_pypi"}
    has_natural = any(int(r["label"]) == 0 and str(r.get("source", "")) in natural_sources for r in records)
    rows: list[dict[str, Any]] = []
    for r in records:
        if int(r["label"]) != 0 or int(r.get("code_file_count", len(r.get("molot_m3_tokens", [])))) > 1:
            continue
        if has_natural and str(r.get("source", "")) not in natural_sources:
            continue
        rows.append(
            {
                "pkg_id": r["pkg_id"],
                "file_idx": 0,
                "tac_file_idx": 0,
                "source": str(r.get("source", "")),
                "cluster_id": r["cluster_id"],
                "fold": int(r["fold"]),
                "ecosystem": r["ecosystem"],
                "shortcut_features": r["shortcut_features"],
                "static_rule_flags": r["static_rule_flags"],
                "cerebro_tokens": r["cerebro_tokens"],
                "molot_m3_tokens": r["molot_m3_tokens"][:1],
                "tac_graph": r["tac_graph"],
            }
        )
    return rows


def run_pilot(
    records: list[dict[str, Any]],
    omc_records: list[dict[str, Any]],
    *,
    benign_val_files: list[dict[str, Any]] | None = None,
    seed: int = 42,
    device_str: str = "cpu",
    epochs: int = 20,
    batch_size: int = 64,
    lambda_con: float = 0.08,
    cpu_smoke: bool = False,
    save_preds_gz: Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    verify_zero_leak_contracts(records)
    parity = check_param_parity()
    device = torch.device(device_str)

    if cpu_smoke:
        records, omc_records = _select_cpu_smoke_subset(records, omc_records)
        verify_zero_leak_contracts(records)
        if benign_val_files is not None:
            keep_ids = {str(r["pkg_id"]) for r in records if int(r["label"]) == 0}
            benign_val_files = [bf for bf in benign_val_files if str(bf["pkg_id"]) in keep_ids]
        epochs = 1
        batch_size = min(16, max(4, batch_size))

    cal_files = benign_val_files if benign_val_files else _fallback_benign_val_files(records)
    omc_file_recs, omc_file_y = _collect_omc_file_eval_rows(omc_records)
    pkg_id_to_idx: dict[str, int] = {str(r["pkg_id"]): i for i, r in enumerate(records)}

    folds = np.asarray([int(r["fold"]) for r in records], dtype=np.int64)
    y_all = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
    eco_all = np.asarray([str(r["ecosystem"]) for r in records])
    cids_all = np.asarray([str(r["cluster_id"]) for r in records])
    bytes_all = np.asarray([float(r.get("archive_bytes", 0.0)) for r in records], dtype=np.float64)
    files_all = np.asarray([float(r.get("code_file_count", len(r.get("molot_m3_tokens", [])))) for r in records], dtype=np.float64)
    clu_counts = Counter(cids_all.tolist())
    sample_weights = np.asarray([1.0 / clu_counts[c] for c in cids_all], dtype=np.float64)

    x_short = np.asarray([r["shortcut_features"] for r in records], dtype=np.float64)
    x_malguard = np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in records], dtype=np.float64)
    omc_x_short = np.asarray([r["shortcut_features"] for r in omc_records], dtype=np.float64) if omc_records else np.empty((0, 6))
    omc_x_malguard = (
        np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in omc_records], dtype=np.float64)
        if omc_records
        else np.empty((0, 39))
    )
    omc_file_x_short = np.asarray([r["shortcut_features"] for r in omc_file_recs], dtype=np.float64) if omc_file_recs else np.empty((0, 6))
    omc_file_x_malguard = (
        np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in omc_file_recs], dtype=np.float64)
        if omc_file_recs
        else np.empty((0, 39))
    )
    cal_folds = np.asarray([int(r["fold"]) for r in cal_files], dtype=np.int64) if cal_files else np.empty((0,), dtype=np.int64)
    cal_x_short = np.asarray([r["shortcut_features"] for r in cal_files], dtype=np.float64) if cal_files else np.empty((0, 6))
    cal_x_malguard = (
        np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in cal_files], dtype=np.float64)
        if cal_files
        else np.empty((0, 39))
    )

    eval_folds = [0] if cpu_smoke else list(range(5))
    arm_results: dict[str, Any] = {}
    oof_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    oof_scores_full: dict[str, np.ndarray] = {}
    val_thresholds_by_arm: dict[str, dict[str, float]] = {}
    file_val_thresholds_by_arm: dict[str, dict[str, float]] = {}
    omc_pkg_scores_by_arm: dict[str, np.ndarray] = {}
    omc_file_scores_by_arm: dict[str, np.ndarray] = {}
    eval_mask_ref: np.ndarray | None = None
    smoke_checks: dict[str, Any] = {}

    m_hard_ben = np.asarray([bool(r["strata"]["is_hard_benign"]) for r in records])
    m_sub10kb = np.asarray([bool(r["strata"]["is_sub10kb"]) for r in records])
    m_micro = np.asarray(
        [
            bool(r["strata"].get("is_micro_sub3kb_le2files", float(r.get("archive_bytes", 0.0)) < 3072 and len(r.get("molot_m3_tokens", [])) <= 2))
            for r in records
        ]
    )
    m_bash = np.asarray([bool(r["strata"]["is_pkg_json_only_bash_hook"]) for r in records])
    m_obf = np.asarray([bool(r["strata"]["is_obfuscated_or_eval_staged"]) for r in records])
    m_src_vis = (y_all == 1) & (~m_obf)
    evasion_masks = {
        ek: np.asarray([bool(r.get("evasion_subtypes", {}).get(ek, False)) for r in records])
        for ek in EVASION_SUBTYPE_KEYS
    }

    for arm in ARM_NAMES:
        oof_scores = np.zeros(len(records), dtype=np.float64)
        oof_preds = np.zeros(len(records), dtype=np.int64)
        evaluated_mask = np.zeros(len(records), dtype=bool)
        val_thresholds: dict[str, float] = {}
        file_val_thresholds: dict[str, float] = {}
        omc_fold_scores: list[np.ndarray] = []
        omc_fold_preds: list[np.ndarray] = []
        omc_file_fold_scores: list[np.ndarray] = []
        omc_file_fold_preds: list[np.ndarray] = []
        fold_param_deltas: list[float] = []
        fold_last_losses: list[float] = []

        for test_f in eval_folds:
            val_f = (test_f + 1) % 5
            tr_idx = np.where((folds != test_f) & (folds != val_f))[0]
            va_idx = np.where(folds == val_f)[0]
            te_idx = np.where(folds == test_f)[0]
            if len(tr_idx) == 0 or len(te_idx) == 0 or len(np.unique(y_all[tr_idx])) < 2:
                continue

            va_file_idx = np.where(cal_folds == val_f)[0] if len(cal_files) else np.empty((0,), dtype=np.int64)
            if len(va_file_idx) == 0 and len(cal_files):
                va_file_idx = np.arange(len(cal_files), dtype=np.int64)
            va_file_recs = [cal_files[int(k)] for k in va_file_idx]

            if arm == "arm1_shortcut_only_tabular":
                clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=seed + test_f)
                clf.fit(x_short[tr_idx], y_all[tr_idx])
                s_va = clf.predict_proba(x_short[va_idx])[:, 1] if len(va_idx) else np.array([0.5])
                s_te = clf.predict_proba(x_short[te_idx])[:, 1]
                s_omc = clf.predict_proba(omc_x_short)[:, 1] if len(omc_records) else np.empty(0)
                s_omc_file = clf.predict_proba(omc_file_x_short)[:, 1] if len(omc_file_recs) else np.empty(0)
                s_va_files = clf.predict_proba(cal_x_short[va_file_idx])[:, 1] if len(va_file_idx) else np.empty(0)
            elif arm == "arm2_malguard_tac_bag_gbdt":
                clf = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=seed + test_f)
                clf.fit(x_malguard[tr_idx], y_all[tr_idx])
                s_va = clf.predict_proba(x_malguard[va_idx])[:, 1] if len(va_idx) else np.array([0.5])
                s_te = clf.predict_proba(x_malguard[te_idx])[:, 1]
                s_omc = clf.predict_proba(omc_x_malguard)[:, 1] if len(omc_records) else np.empty(0)
                s_omc_file = clf.predict_proba(omc_file_x_malguard)[:, 1] if len(omc_file_recs) else np.empty(0)
                s_va_files = clf.predict_proba(cal_x_malguard[va_file_idx])[:, 1] if len(va_file_idx) else np.empty(0)
            else:
                res = _train_eval_neural_fold(
                    arm,
                    records,
                    tr_idx,
                    va_idx,
                    te_idx,
                    omc_records,
                    omc_file_recs,
                    va_file_recs,
                    pkg_id_to_idx,
                    seed=seed,
                    fold_id=test_f,
                    epochs=epochs,
                    batch_size=batch_size,
                    lambda_con=lambda_con,
                    device=device,
                )
                s_va = res["s_va"]
                s_te = res["s_te"]
                s_omc = res["s_omc"]
                s_omc_file = res["s_omc_file"]
                s_va_files = res["s_va_files"]
                fold_param_deltas.append(float(res["param_delta_sum"]))
                fold_last_losses.append(float(res["last_loss"]))
                assert np.isfinite(res["last_loss"]) and res["param_delta_sum"] > 0.0

            thresh = _val_locked_threshold(y_all[va_idx], s_va, target_fpr=0.01) if len(va_idx) else 0.5
            val_thresholds[str(test_f)] = round(float(thresh), 8)
            oof_scores[te_idx] = s_te
            oof_preds[te_idx] = (s_te >= thresh).astype(np.int64)
            evaluated_mask[te_idx] = True

            if len(omc_records):
                omc_fold_scores.append(s_omc)
                omc_fold_preds.append((s_omc >= thresh).astype(np.int64))
            if len(omc_file_recs):
                if len(s_va_files):
                    file_thresh = _val_locked_threshold(np.zeros(len(s_va_files), dtype=np.int64), s_va_files, target_fpr=0.01)
                else:
                    file_thresh = thresh
                file_val_thresholds[str(test_f)] = round(float(file_thresh), 8)
                omc_file_fold_scores.append(s_omc_file)
                omc_file_fold_preds.append((s_omc_file >= file_thresh).astype(np.int64))

        ev = evaluated_mask
        if eval_mask_ref is None:
            eval_mask_ref = ev.copy()
        else:
            assert np.array_equal(eval_mask_ref, ev), f"Evaluated fold mismatch on arm {arm}"
        oof_scores_full[arm] = oof_scores
        val_thresholds_by_arm[arm] = val_thresholds
        oof_store[arm] = (oof_scores[ev], oof_preds[ev])

        m_matched_ev = _build_size_file_matched_mask(ev, eco_all, y_all, bytes_all, files_all)
        sub10kb_eval = _evaluate_binary_slice(y_all[ev & m_sub10kb], oof_scores[ev & m_sub10kb], oof_preds[ev & m_sub10kb])
        sub10kb_eval.update(_slice_size_medians(ev & m_sub10kb, y_all, bytes_all, files_all))
        micro_eval = _evaluate_binary_slice(y_all[ev & m_micro], oof_scores[ev & m_micro], oof_preds[ev & m_micro])
        micro_eval.update(_slice_size_medians(ev & m_micro, y_all, bytes_all, files_all))
        matched_eval = _evaluate_binary_slice(y_all[m_matched_ev], oof_scores[m_matched_ev], oof_preds[m_matched_ev])
        matched_eval.update(_slice_size_medians(m_matched_ev, y_all, bytes_all, files_all))

        arm_out: dict[str, Any] = {
            "overall_oof": _evaluate_binary_slice(y_all[ev], oof_scores[ev], oof_preds[ev]),
            "cluster_macro_oof": _evaluate_binary_slice(
                y_all[ev],
                oof_scores[ev],
                oof_preds[ev],
                sample_weight=sample_weights[ev],
            ),
            "hard_benign_fpr": (
                round(float(np.mean(oof_preds[ev & m_hard_ben] == 1)), 6) if np.any(ev & m_hard_ben) else None
            ),
            "hard_benign_n": int(np.sum(ev & m_hard_ben)),
            "sub10kb_stratum": sub10kb_eval,
            "micro_sub3kb_le2files_stratum": micro_eval,
            "size_file_matched_stratum": matched_eval,
            "pkg_json_only_bash_hook_recall": (
                round(float(np.mean(oof_preds[ev & m_bash & (y_all == 1)] == 1)), 6)
                if np.any(ev & m_bash & (y_all == 1))
                else None
            ),
            "pkg_json_only_bash_hook_mal_n": int(np.sum(ev & m_bash & (y_all == 1))),
            "obfuscated_mal_recall": (
                round(float(np.mean(oof_preds[ev & m_obf & (y_all == 1)] == 1)), 6)
                if np.any(ev & m_obf & (y_all == 1))
                else None
            ),
            "obfuscated_mal_n": int(np.sum(ev & m_obf & (y_all == 1))),
            "source_visible_mal_recall": (
                round(float(np.mean(oof_preds[ev & m_src_vis] == 1)), 6) if np.any(ev & m_src_vis) else None
            ),
            "source_visible_mal_n": int(np.sum(ev & m_src_vis)),
            "evasion_subtypes": {
                ek: {
                    "mal_n": int(np.sum(ev & evasion_masks[ek] & (y_all == 1))),
                    "recall_at_1pct_fpr": (
                        round(float(np.mean(oof_preds[ev & evasion_masks[ek] & (y_all == 1)] == 1)), 6)
                        if np.any(ev & evasion_masks[ek] & (y_all == 1))
                        else None
                    ),
                }
                for ek in EVASION_SUBTYPE_KEYS
            },
        }

        if fold_param_deltas:
            smoke_checks[arm] = {
                "loss_finite": all(np.isfinite(x) for x in fold_last_losses),
                "mean_last_loss": round(float(np.mean(fold_last_losses)), 6),
                "mean_param_delta_sum": round(float(np.mean(fold_param_deltas)), 6),
                "param_count": parity["param_counts"][arm],
            }

        # Stratified cluster-disjoint cross-ecosystem zero-shot transfer check (`NB-P5R-G2-2`)
        if not cpu_smoke:
            npm_m = eco_all == "npm"
            py_m = eco_all == "pypi"
            if np.any(npm_m) and np.any(py_m) and len(np.unique(y_all[npm_m])) > 1 and len(np.unique(y_all[py_m])) > 1:
                for src_name, src_m, tgt_name, tgt_m in (
                    ("npm", npm_m, "pypi", py_m),
                    ("pypi", py_m, "npm", npm_m),
                ):
                    src_idx_all = np.where(src_m)[0]
                    tgt_idx_all = np.where(tgt_m)[0]
                    src_tr, src_va = _stratified_cluster_split(
                        src_idx_all,
                        y_all,
                        cids_all,
                        val_frac=0.20,
                        seed=seed + (101 if src_name == "npm" else 202),
                    )
                    if arm == "arm1_shortcut_only_tabular":
                        cx = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=seed)
                        cx.fit(x_short[src_tr], y_all[src_tr])
                        s_va_x = cx.predict_proba(x_short[src_va])[:, 1]
                        s_tg_x = cx.predict_proba(x_short[tgt_idx_all])[:, 1]
                    elif arm == "arm2_malguard_tac_bag_gbdt":
                        cx = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=seed)
                        cx.fit(x_malguard[src_tr], y_all[src_tr])
                        s_va_x = cx.predict_proba(x_malguard[src_va])[:, 1]
                        s_tg_x = cx.predict_proba(x_malguard[tgt_idx_all])[:, 1]
                    else:
                        xres = _train_eval_neural_fold(
                            arm,
                            records,
                            src_tr,
                            src_va,
                            tgt_idx_all,
                            [],
                            [],
                            [],
                            pkg_id_to_idx,
                            seed=seed,
                            fold_id=90 if src_name == "npm" else 91,
                            epochs=epochs,
                            batch_size=batch_size,
                            lambda_con=lambda_con,
                            device=device,
                        )
                        s_va_x = xres["s_va"]
                        s_tg_x = xres["s_te"]
                    xt = _val_locked_threshold(y_all[src_va], s_va_x, target_fpr=0.01)
                    tgt_preds = (s_tg_x >= xt).astype(np.int64)
                    cross_dict = _evaluate_binary_slice(y_all[tgt_idx_all], s_tg_x, tgt_preds)
                    tgt_hb = m_hard_ben[tgt_idx_all]
                    cross_dict["hard_benign_fpr"] = (
                        round(float(np.mean(tgt_preds[tgt_hb] == 1)), 6) if np.any(tgt_hb) else None
                    )
                    cross_dict["hard_benign_n"] = int(np.sum(tgt_hb))
                    arm_out[f"cross_eco_{src_name}_to_{tgt_name}"] = cross_dict

        if omc_records and omc_fold_scores:
            omc_y = np.asarray([int(r["label"]) for r in omc_records], dtype=np.int64)
            omc_s = np.mean(np.stack(omc_fold_scores, axis=0), axis=0)
            omc_pkg_scores_by_arm[arm] = omc_s
            omc_preds_mat = np.stack(omc_fold_preds, axis=0)
            omc_preds = (np.mean(omc_preds_mat, axis=0) >= 0.5).astype(np.int64)
            pkg_dict = _evaluate_binary_slice(omc_y, omc_s, omc_preds)
            pkg_dict["per_fold_mean_tpr"] = (
                round(float(np.mean(omc_preds_mat[:, omc_y == 1] == 1)), 6) if np.any(omc_y == 1) else None
            )
            pkg_dict["per_fold_mean_fpr"] = (
                round(float(np.mean(omc_preds_mat[:, omc_y == 0] == 1)), 6) if np.any(omc_y == 0) else None
            )
            pkg_dict["val_locked_threshold_leak_free"] = True
            arm_out["omcbench_pkg"] = pkg_dict
        if omc_file_recs and omc_file_fold_scores:
            omc_fs = np.mean(np.stack(omc_file_fold_scores, axis=0), axis=0)
            omc_file_scores_by_arm[arm] = omc_fs
            file_val_thresholds_by_arm[arm] = file_val_thresholds
            omc_f_preds_mat = np.stack(omc_file_fold_preds, axis=0)
            omc_f_preds = (np.mean(omc_f_preds_mat, axis=0) >= 0.5).astype(np.int64)
            file_loc_dict = _evaluate_binary_slice(omc_file_y, omc_fs, omc_f_preds)
            file_loc_dict.update(_compute_top1_mal_file_loc_acc(omc_file_recs, omc_file_y, omc_fs))
            file_loc_dict["file_val_thresholds"] = file_val_thresholds
            file_loc_dict["benign_val_files_n"] = len(cal_files)
            preds_05 = (omc_fs >= 0.5).astype(np.int64)
            n_f_pos = int(np.sum(omc_file_y == 1))
            n_f_neg = int(np.sum(omc_file_y == 0))
            if len(omc_file_y) > 0 and n_f_pos > 0 and n_f_neg > 0:
                file_loc_dict["pos_f1_at_0_5"] = round(
                    float(f1_score(omc_file_y, preds_05, pos_label=1, zero_division=0)), 6
                )
                file_loc_dict["macro_f1_at_0_5"] = round(
                    float(f1_score(omc_file_y, preds_05, average="macro", zero_division=0)), 6
                )
            else:
                file_loc_dict["pos_f1_at_0_5"] = None
                file_loc_dict["macro_f1_at_0_5"] = None
            arm_out["omcbench_file_loc"] = file_loc_dict

        arm_results[arm] = arm_out

    ev_mask = eval_mask_ref if eval_mask_ref is not None else np.zeros(len(records), dtype=bool)
    if save_preds_gz is not None:
        save_preds_gz.parent.mkdir(parents=True, exist_ok=True)
        preds_payload = {
            "contract_version": "v1.3",
            "seed": seed,
            "cpu_smoke": cpu_smoke,
            "val_thresholds_by_arm": val_thresholds_by_arm,
            "file_val_thresholds_by_arm": file_val_thresholds_by_arm,
            "predictions": [
                {
                    "pkg_id": str(records[i]["pkg_id"]),
                    "cluster_id": str(records[i]["cluster_id"]),
                    "fold": int(records[i]["fold"]),
                    "ecosystem": str(records[i]["ecosystem"]),
                    "label": int(records[i]["label"]),
                    "strata": records[i]["strata"],
                    "evasion_subtypes": records[i].get("evasion_subtypes", {}),
                    "scores_by_arm": {arm: round(float(oof_scores_full[arm][i]), 8) for arm in ARM_NAMES},
                }
                for i in np.where(ev_mask)[0]
            ],
            "omc_pkg_predictions": [
                {
                    "folder_name": str(omc_records[i]["folder_name"]),
                    "ecosystem": str(omc_records[i]["ecosystem"]),
                    "label": int(omc_records[i]["label"]),
                    "scores_by_arm": {
                        arm: round(float(omc_pkg_scores_by_arm[arm][i]), 8)
                        for arm in ARM_NAMES
                        if arm in omc_pkg_scores_by_arm
                    },
                }
                for i in range(len(omc_records))
            ],
            "omc_file_predictions": [
                {
                    "pkg_idx": int(omc_file_recs[i]["pkg_idx"]),
                    "pkg_folder": str(omc_file_recs[i]["pkg_folder"]),
                    "tac_file_idx": int(omc_file_recs[i]["tac_file_idx"]),
                    "label": int(omc_file_y[i]),
                    "scores_by_arm": {
                        arm: round(float(omc_file_scores_by_arm[arm][i]), 8)
                        for arm in ARM_NAMES
                        if arm in omc_file_scores_by_arm
                    },
                }
                for i in range(len(omc_file_recs))
            ],
        }
        with gzip.open(save_preds_gz, "wt", encoding="utf-8") as gz:
            gz.write(json.dumps(preds_payload, separators=(",", ":")))

    # Paired cluster-bootstrap CIs comparing Arm-6 (`CapFlow-SSC`) against key baselines
    y_ev = y_all[ev_mask]
    cids_ev = cids_all[ev_mask]
    n_boot = 100 if cpu_smoke else 1000
    contrasts: dict[str, Any] = {}
    if "arm6_capflow_ssc_full" in oof_store and len(np.unique(cids_ev)) >= 2:
        s6, p6 = oof_store["arm6_capflow_ssc_full"]
        for base_arm in (
            "arm4_molot_m3_matched",
            "arm3_cerebro_scrubbed",
            "arm5_tac_graph_no_con",
            "arm2_malguard_tac_bag_gbdt",
            "arm1_shortcut_only_tabular",
        ):
            if base_arm in oof_store:
                sb, pb = oof_store[base_arm]
                contrasts[f"arm6_vs_{base_arm}"] = _cluster_bootstrap_delta_ci(
                    y_ev, cids_ev, s6, p6, sb, pb, n_boot=n_boot, seed=seed + 777
                )

    return {
        "contract_version": "v1.3",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed,
        "device": device_str,
        "cpu_smoke": cpu_smoke,
        "epochs": epochs,
        "batch_size": batch_size,
        "lambda_con": lambda_con,
        "file_mil_weight": FILE_MIL_WEIGHT,
        "zero_gpu": device_str == "cpu",
        "independent_fold_disjoint_verified": True,
        "param_parity": parity,
        "records_evaluated": int(np.sum(ev_mask)),
        "benign_val_files_loaded": len(cal_files),
        "omcbench_pkgs_evaluated": len(omc_records),
        "omcbench_files_evaluated": len(omc_file_recs),
        "cross_eco_skipped_in_cpu_smoke": cpu_smoke,
        "smoke_checks": smoke_checks,
        "arms": arm_results,
        "paired_cluster_bootstrap_contrasts": contrasts,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate all 6 Paper 5R arms under cluster-disjoint CV.")
    parser.add_argument("--frozen-jsonl", type=Path, required=True)
    parser.add_argument("--omcbench-jsonl", type=Path, required=True)
    parser.add_argument("--benign-val-files-jsonl", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lambda-con", type=float, default=0.08)
    parser.add_argument("--wandb-mode", type=str, default="disabled", choices=["disabled", "online"])
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--save-preds-gz", type=Path, default=None)
    args = parser.parse_args()

    records = load_jsonl_gz(args.frozen_jsonl)
    omc_records = load_jsonl_gz(args.omcbench_jsonl)
    benign_val_path = args.benign_val_files_jsonl
    if benign_val_path is None:
        sibling = args.frozen_jsonl.parent / "benign_val_files_v13.jsonl.gz"
        if sibling.exists():
            benign_val_path = sibling
    benign_val_files = load_jsonl_gz(benign_val_path) if benign_val_path and benign_val_path.exists() else None

    wb_run = None
    if args.wandb_mode == "online":
        import wandb  # type: ignore[import-not-found]

        wb_run = wandb.init(
            project="paper5r-capflow-ssc",
            entity="693623649-",
            name=f"capflow_v13_seed{args.seed}{'_smoke' if args.cpu_smoke else ''}",
            config={
                "contract_version": "v1.3",
                "seed": args.seed,
                "device": args.device,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lambda_con": args.lambda_con,
                "file_mil_weight": FILE_MIL_WEIGHT,
                "cpu_smoke": args.cpu_smoke,
            },
        )

    out = run_pilot(
        records,
        omc_records,
        benign_val_files=benign_val_files,
        seed=args.seed,
        device_str=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lambda_con=args.lambda_con,
        cpu_smoke=args.cpu_smoke,
        save_preds_gz=args.save_preds_gz,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out_json} ({args.out_json.stat().st_size} bytes)")

    if wb_run is not None:
        wb_run.log({"elapsed_sec": out["elapsed_sec"], "records_evaluated": out["records_evaluated"]})
        wb_run.finish()


if __name__ == "__main__":
    main()
