#!/usr/bin/env python3
"""Stage 2 CPU Pre-Pilot diagnostic on REAL frozen `CapFlow-SSC v1.3` & `OMCBench` corpora (`0` GPU).

Runs:
1. Independent contract verification (0 cluster fold leak, 0 raw code/name leak, strata counts).
2. Real-package metadata/version shortcut invariance check (if `--raw-dir` provided) + multi-file TAC-Graph check.
3. 5-fold val-locked baseline audit for `Arm-1 Shortcut-Only`, `Arm-2 MalGuard-Style 39-dim TAC-Graph GBDT`,
   and auxiliary heuristic `aux_static_cap_heuristic_non_guarddog`, disaggregated across Overall, Hard-Benign,
   `<10 KB`, `<3 KB & <=2 files` micro stratum, size/file matched stratum, `package.json`-Bash, Obfuscated vs
   Source-Visible, Stratified Cross-Ecosystem (`npm <-> PyPI`), and leak-free `OMCBench` (package + file loc).
4. Real-batch CPU forward/backward smoke test for `Arm-4 MOLOT-M3` (per-file MIL) and `Arm-5/6 TACGraphEncoder`
   (`file_mil` + asymmetric `SupCon`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freeze_capflow_corpus import load_snapshot_from_bytes
from train_capflow_pilot import (
    _build_size_file_matched_mask,
    _collect_omc_file_eval_rows,
    _compute_top1_mal_file_loc_acc,
    _fallback_benign_val_files,
    _slice_size_medians,
    _stratified_cluster_split,
    encode_molot_pkg_files,
)

from capflow_ssc.models import (
    CapabilityMatchedContrastiveLoss,
    MOLOTM3FlatSequenceEncoder,
    TACGraphEncoder,
)
from capflow_ssc.tac_graph import (
    PackageSnapshot,
    build_tac_graph,
    extract_malguard_tac_bag_features,
)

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


def load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for ln in gz:
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _val_locked_threshold(y_val: np.ndarray, scores_val: np.ndarray, target_fpr: float = 0.01) -> float:
    neg = np.sort(scores_val[y_val == 0])
    if neg.size == 0:
        return 0.5
    # Highest score threshold keeping validation FPR <= target_fpr
    max_fp = int(np.floor(target_fpr * neg.size))
    if max_fp <= 0:
        return float(neg[-1]) + 1e-7
    idx = max(0, neg.size - max_fp - 1)
    return float(neg[idx]) + 1e-7


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return round(float(roc_auc_score(y, s)), 6)


def _safe_ap(y: np.ndarray, s: np.ndarray) -> float | None:
    if int(np.sum(y == 1)) == 0:
        return None
    return round(float(average_precision_score(y, s)), 6)


def _evaluate_binary_slice(y: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
    n = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    tpr = round(float(np.mean(preds[y == 1] == 1)), 6) if n_pos > 0 else None
    fpr = round(float(np.mean(preds[y == 0] == 1)), 6) if n_neg > 0 else None
    macro_f1 = (
        round(float(f1_score(y, preds, average="macro", zero_division=0)), 6)
        if n > 0 and n_pos > 0 and n_neg > 0
        else None
    )
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": _safe_auc(y, scores),
        "pr_auc": _safe_ap(y, scores),
        "tpr_at_val_1pct_fpr": tpr,
        "actual_fpr": fpr,
        "macro_f1": macro_f1,
    }


def _heuristic_score(r: dict[str, Any]) -> float:
    return (
        float(r["static_rule_flags"]["rule_score"])
        + 0.05 * min(4.0, float(r["static_rule_flags"]["hook_reachable_sinks"]))
        + 0.01 * float(r["static_rule_flags"]["has_sensitive_cap"])
    )


def run_5fold_val_locked_eval(
    records: list[dict[str, Any]],
    omc_records: list[dict[str, Any]],
    benign_val_files: list[dict[str, Any]],
    arm_name: str,
) -> dict[str, Any]:
    """Evaluate CPU baseline arms under strict 5-fold val-locked FPR<=1% without OMCBench leakage."""
    folds = np.asarray([int(r["fold"]) for r in records], dtype=np.int64)
    y_all = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
    eco_all = np.asarray([str(r["ecosystem"]) for r in records])
    cids_all = np.asarray([str(r["cluster_id"]) for r in records])
    bytes_all = np.asarray([float(r.get("archive_bytes", 0.0)) for r in records], dtype=np.float64)
    files_all = np.asarray([float(r.get("code_file_count", len(r.get("molot_m3_tokens", [])))) for r in records], dtype=np.float64)

    x_short = np.asarray([r["shortcut_features"] for r in records], dtype=np.float64)
    x_malguard = np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in records], dtype=np.float64)
    x_rule = np.asarray([_heuristic_score(r) for r in records], dtype=np.float64)

    omc_file_recs, omc_file_y = _collect_omc_file_eval_rows(omc_records)
    omc_x_short = np.asarray([r["shortcut_features"] for r in omc_records], dtype=np.float64) if omc_records else np.empty((0, 6))
    omc_x_malguard = (
        np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in omc_records], dtype=np.float64)
        if omc_records
        else np.empty((0, 39))
    )
    omc_x_rule = np.asarray([_heuristic_score(r) for r in omc_records], dtype=np.float64) if omc_records else np.empty(0)
    omc_file_x_short = np.asarray([r["shortcut_features"] for r in omc_file_recs], dtype=np.float64) if omc_file_recs else np.empty((0, 6))
    omc_file_x_malguard = (
        np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in omc_file_recs], dtype=np.float64)
        if omc_file_recs
        else np.empty((0, 39))
    )
    omc_file_x_rule = np.asarray([_heuristic_score(r) for r in omc_file_recs], dtype=np.float64) if omc_file_recs else np.empty(0)

    cal_files = benign_val_files if benign_val_files else _fallback_benign_val_files(records)
    cal_folds = np.asarray([int(r["fold"]) for r in cal_files], dtype=np.int64) if cal_files else np.empty((0,), dtype=np.int64)
    cal_x_short = np.asarray([r["shortcut_features"] for r in cal_files], dtype=np.float64) if cal_files else np.empty((0, 6))
    cal_x_malguard = (
        np.asarray([extract_malguard_tac_bag_features(r["tac_graph"]) for r in cal_files], dtype=np.float64)
        if cal_files
        else np.empty((0, 39))
    )
    cal_x_rule = np.asarray([_heuristic_score(r) for r in cal_files], dtype=np.float64) if cal_files else np.empty(0)

    oof_scores = np.zeros(len(records), dtype=np.float64)
    oof_preds = np.zeros(len(records), dtype=np.int64)
    evaluated_mask = np.zeros(len(records), dtype=bool)
    omc_scores_folds: list[np.ndarray] = []
    omc_preds_folds: list[np.ndarray] = []
    omc_file_scores_folds: list[np.ndarray] = []
    omc_file_preds_folds: list[np.ndarray] = []

    for test_f in range(5):
        val_f = (test_f + 1) % 5
        tr_mask = (folds != test_f) & (folds != val_f)
        va_mask = folds == val_f
        te_mask = folds == test_f
        if not np.any(tr_mask) or not np.any(te_mask) or len(np.unique(y_all[tr_mask])) < 2:
            continue

        va_file_idx = np.where(cal_folds == val_f)[0] if len(cal_files) else np.empty((0,), dtype=np.int64)
        if len(va_file_idx) == 0 and len(cal_files):
            va_file_idx = np.arange(len(cal_files), dtype=np.int64)

        if arm_name == "arm1_shortcut_gbdt":
            clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42 + test_f)
            clf.fit(x_short[tr_mask], y_all[tr_mask])
            s_va = clf.predict_proba(x_short[va_mask])[:, 1] if np.any(va_mask) else np.array([0.5])
            s_te = clf.predict_proba(x_short[te_mask])[:, 1]
            s_omc = clf.predict_proba(omc_x_short)[:, 1] if len(omc_records) else np.empty(0)
            s_omc_file = clf.predict_proba(omc_file_x_short)[:, 1] if len(omc_file_recs) else np.empty(0)
            s_va_files = clf.predict_proba(cal_x_short[va_file_idx])[:, 1] if len(va_file_idx) else np.empty(0)
        elif arm_name == "arm1_shortcut_logreg":
            clf_lr = LogisticRegression(max_iter=1000, random_state=42)
            clf_lr.fit(x_short[tr_mask], y_all[tr_mask])
            s_va = clf_lr.predict_proba(x_short[va_mask])[:, 1] if np.any(va_mask) else np.array([0.5])
            s_te = clf_lr.predict_proba(x_short[te_mask])[:, 1]
            s_omc = clf_lr.predict_proba(omc_x_short)[:, 1] if len(omc_records) else np.empty(0)
            s_omc_file = clf_lr.predict_proba(omc_file_x_short)[:, 1] if len(omc_file_recs) else np.empty(0)
            s_va_files = clf_lr.predict_proba(cal_x_short[va_file_idx])[:, 1] if len(va_file_idx) else np.empty(0)
        elif arm_name == "arm2_malguard_tac_bag_gbdt":
            clf_mg = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=42 + test_f)
            clf_mg.fit(x_malguard[tr_mask], y_all[tr_mask])
            s_va = clf_mg.predict_proba(x_malguard[va_mask])[:, 1] if np.any(va_mask) else np.array([0.5])
            s_te = clf_mg.predict_proba(x_malguard[te_mask])[:, 1]
            s_omc = clf_mg.predict_proba(omc_x_malguard)[:, 1] if len(omc_records) else np.empty(0)
            s_omc_file = clf_mg.predict_proba(omc_file_x_malguard)[:, 1] if len(omc_file_recs) else np.empty(0)
            s_va_files = clf_mg.predict_proba(cal_x_malguard[va_file_idx])[:, 1] if len(va_file_idx) else np.empty(0)
        elif arm_name == "aux_static_cap_heuristic_non_guarddog":
            s_va = x_rule[va_mask] if np.any(va_mask) else np.array([1.0])
            s_te = x_rule[te_mask]
            s_omc = omc_x_rule
            s_omc_file = omc_file_x_rule
            s_va_files = cal_x_rule[va_file_idx] if len(va_file_idx) else np.empty(0)
        else:
            raise ValueError(f"Unsupported CPU diagnostic arm: {arm_name}")

        thresh = _val_locked_threshold(y_all[va_mask], s_va, target_fpr=0.01) if np.any(va_mask) else 0.5
        oof_scores[te_mask] = s_te
        oof_preds[te_mask] = (s_te >= thresh).astype(np.int64)
        evaluated_mask[te_mask] = True
        if len(omc_records):
            omc_scores_folds.append(s_omc)
            omc_preds_folds.append((s_omc >= thresh).astype(np.int64))
        if len(omc_file_recs):
            f_thresh = (
                _val_locked_threshold(np.zeros(len(s_va_files), dtype=np.int64), s_va_files, target_fpr=0.01)
                if len(s_va_files)
                else thresh
            )
            omc_file_scores_folds.append(s_omc_file)
            omc_file_preds_folds.append((s_omc_file >= f_thresh).astype(np.int64))

    ev = evaluated_mask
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
    m_matched = _build_size_file_matched_mask(ev, eco_all, y_all, bytes_all, files_all)

    sub10_dict = _evaluate_binary_slice(y_all[ev & m_sub10kb], oof_scores[ev & m_sub10kb], oof_preds[ev & m_sub10kb])
    sub10_dict.update(_slice_size_medians(ev & m_sub10kb, y_all, bytes_all, files_all))
    micro_dict = _evaluate_binary_slice(y_all[ev & m_micro], oof_scores[ev & m_micro], oof_preds[ev & m_micro])
    micro_dict.update(_slice_size_medians(ev & m_micro, y_all, bytes_all, files_all))
    matched_dict = _evaluate_binary_slice(y_all[m_matched], oof_scores[m_matched], oof_preds[m_matched])
    matched_dict.update(_slice_size_medians(m_matched, y_all, bytes_all, files_all))

    out: dict[str, Any] = {
        "overall_oof": _evaluate_binary_slice(y_all[ev], oof_scores[ev], oof_preds[ev]),
        "hard_benign_fpr": (
            round(float(np.mean(oof_preds[ev & m_hard_ben] == 1)), 6) if np.any(ev & m_hard_ben) else None
        ),
        "hard_benign_n": int(np.sum(ev & m_hard_ben)),
        "sub10kb_stratum": sub10_dict,
        "micro_sub3kb_le2files_stratum": micro_dict,
        "size_file_matched_stratum": matched_dict,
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
    }

    if arm_name != "aux_static_cap_heuristic_non_guarddog":
        npm_m = eco_all == "npm"
        py_m = eco_all == "pypi"
        if np.any(npm_m) and np.any(py_m) and len(np.unique(y_all[npm_m])) > 1 and len(np.unique(y_all[py_m])) > 1:
            for src_name, src_m, tgt_name, tgt_m in (
                ("npm", npm_m, "pypi", py_m),
                ("pypi", py_m, "npm", npm_m),
            ):
                src_tr, src_va = _stratified_cluster_split(
                    np.where(src_m)[0],
                    y_all,
                    cids_all,
                    val_frac=0.20,
                    seed=101 if src_name == "npm" else 202,
                )
                tgt_idx_all = np.where(tgt_m)[0]
                feat_mat = x_malguard if arm_name == "arm2_malguard_tac_bag_gbdt" else x_short
                if arm_name == "arm2_malguard_tac_bag_gbdt":
                    clf_x = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=42)
                elif arm_name == "arm1_shortcut_gbdt":
                    clf_x = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=42)
                else:
                    clf_x = LogisticRegression(max_iter=1000, random_state=42)
                clf_x.fit(feat_mat[src_tr], y_all[src_tr])
                s_va_x = clf_x.predict_proba(feat_mat[src_va])[:, 1]
                s_tg_x = clf_x.predict_proba(feat_mat[tgt_idx_all])[:, 1]
                xt = _val_locked_threshold(y_all[src_va], s_va_x, target_fpr=0.01)
                tgt_preds = (s_tg_x >= xt).astype(np.int64)
                xdict = _evaluate_binary_slice(y_all[tgt_idx_all], s_tg_x, tgt_preds)
                tgt_hb = m_hard_ben[tgt_idx_all]
                xdict["hard_benign_fpr"] = round(float(np.mean(tgt_preds[tgt_hb] == 1)), 6) if np.any(tgt_hb) else None
                out[f"cross_eco_{src_name}_to_{tgt_name}"] = xdict

    if omc_records and omc_scores_folds:
        omc_y = np.asarray([int(r["label"]) for r in omc_records], dtype=np.int64)
        omc_s = np.mean(np.stack(omc_scores_folds, axis=0), axis=0)
        omc_p = (np.mean(np.stack(omc_preds_folds, axis=0), axis=0) >= 0.5).astype(np.int64)
        pkg_dict = _evaluate_binary_slice(omc_y, omc_s, omc_p)
        pkg_dict["val_locked_threshold_leak_free"] = True
        out["omcbench_pkg"] = pkg_dict
    if omc_file_recs and omc_file_scores_folds:
        omc_fs = np.mean(np.stack(omc_file_scores_folds, axis=0), axis=0)
        omc_fp = (np.mean(np.stack(omc_file_preds_folds, axis=0), axis=0) >= 0.5).astype(np.int64)
        file_dict = _evaluate_binary_slice(omc_file_y, omc_fs, omc_fp)
        file_dict.update(_compute_top1_mal_file_loc_acc(omc_file_recs, omc_file_y, omc_fs))
        out["omcbench_file_loc"] = file_dict

    return out


def run_real_batch_cpu_smoke(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run real-batch CPU forward/backward step on Arm-4 MOLOT-M3 (MIL) and Arm-5/6 TACGraphEncoder (`SupCon`)."""
    torch.manual_seed(42)
    pos = [r for r in records if int(r["label"]) == 1 and len(r["tac_graph"]["node_types"]) > 0][:8]
    hard_neg = [
        r
        for r in records
        if int(r["label"]) == 0 and r["strata"]["is_hard_benign"] and len(r["tac_graph"]["node_types"]) > 0
    ][:4]
    other_neg = [
        r
        for r in records
        if int(r["label"]) == 0
        and not r["strata"]["is_hard_benign"]
        and len(r["tac_graph"]["node_types"]) > 0
    ][:4]
    batch = pos + hard_neg + other_neg
    if len(batch) < 4:
        return {"skipped": True, "reason": "fewer than 4 non-empty graphs"}

    tac_net = TACGraphEncoder(d_model=136, n_layers=3, proj_dim=64)
    molot_net = MOLOTM3FlatSequenceEncoder(vocab_size=32, d_model=128, n_layers=3)
    con_loss_fn = CapabilityMatchedContrastiveLoss(tau=0.15, hard_neg_weight=2.0)

    tac_params = sum(p.numel() for p in tac_net.parameters())
    molot_params = sum(p.numel() for p in molot_net.parameters())
    assert tac_params < 15_000_000 and molot_params < 15_000_000
    assert abs(tac_params - molot_params) / molot_params < 0.05

    graphs = [
        {
            "node_types": torch.tensor(r["tac_graph"]["node_types"], dtype=torch.long),
            "node_features": torch.tensor(r["tac_graph"]["node_features"], dtype=torch.float32),
            "edge_src": torch.tensor(r["tac_graph"]["edge_src"], dtype=torch.long),
            "edge_dst": torch.tensor(r["tac_graph"]["edge_dst"], dtype=torch.long),
            "edge_types": torch.tensor(r["tac_graph"]["edge_types"], dtype=torch.long),
            "node_file_idx": torch.tensor(
                r["tac_graph"].get("node_file_idx", [0] * len(r["tac_graph"]["node_types"])),
                dtype=torch.long,
            ),
        }
        for r in batch
    ]
    labels = torch.tensor([float(r["label"]) for r in batch], dtype=torch.float32)
    cids = [str(r["cluster_id"]) for r in batch]
    hard_mask = torch.tensor([bool(r["strata"]["is_hard_benign"]) for r in batch], dtype=torch.bool)
    has_sink_mask = torch.tensor(
        [bool(r["static_rule_flags"]["has_sensitive_cap"]) for r in batch], dtype=torch.bool
    )
    n_code_files = [
        int(r["tac_graph"].get("raw_stats", {}).get("n_code_files", r.get("code_file_count", 0)))
        for r in batch
    ]
    is_code_mal = torch.tensor(
        [
            bool(int(r["label"]) == 1 and not r["strata"].get("is_pkg_json_only_bash_hook", False))
            for r in batch
        ],
        dtype=torch.bool,
    )
    is_benign = labels < 0.5

    before_tac = [p.detach().clone() for p in tac_net.parameters()]
    logits, embs, file_mil = tac_net.forward_batch_mil(graphs, n_code_files, is_code_mal, is_benign)
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    con = con_loss_fn(embs, labels, cids, hard_mask, has_sink_mask=has_sink_mask)
    total_tac_loss = bce + 0.35 * file_mil + 0.08 * con
    total_tac_loss.backward()
    for p in tac_net.parameters():
        if p.grad is not None:
            with torch.no_grad():
                p.sub_(0.01 * p.grad)
    tac_delta = sum(float((p.detach() - b).abs().sum().item()) for p, b in zip(tac_net.parameters(), before_tac, strict=True))

    before_molot = [p.detach().clone() for p in molot_net.parameters()]
    m_logits = molot_net.forward_pkg_batch([encode_molot_pkg_files(r["molot_m3_tokens"]) for r in batch])
    m_loss = F.binary_cross_entropy_with_logits(m_logits, labels)
    m_loss.backward()
    for p in molot_net.parameters():
        if p.grad is not None:
            with torch.no_grad():
                p.sub_(0.01 * p.grad)
    molot_delta = sum(float((p.detach() - b).abs().sum().item()) for p, b in zip(molot_net.parameters(), before_molot, strict=True))

    assert np.isfinite(float(total_tac_loss.item())) and tac_delta > 0.0
    assert np.isfinite(float(m_loss.item())) and molot_delta > 0.0
    return {
        "batch_size": len(batch),
        "tac_params": tac_params,
        "molot_params": molot_params,
        "tac_bce_loss": round(float(bce.item()), 6),
        "tac_file_mil_loss": round(float(file_mil.item()), 6),
        "tac_supcon_loss": round(float(con.item()), 6),
        "tac_param_delta_sum": round(tac_delta, 6),
        "molot_bce_loss": round(float(m_loss.item()), 6),
        "molot_param_delta_sum": round(molot_delta, 6),
    }


def run_metadata_rename_invariance_audit(raw_dir: Path | None) -> dict[str, Any]:
    """Verify identifier/metadata/version invariance on real packages if `--raw-dir` is supplied."""
    checked = 0
    exact_matches = 0
    if raw_dir and raw_dir.exists():
        ben_hooks = sorted((raw_dir / "benign_npm" / "hooks").glob("*.tgz"))[:25]
        npm_zip = raw_dir / "figshare_31869370" / "66774704_NPMStudy.zip"
        candidates: list[tuple[bytes, str]] = [(p.read_bytes(), p.name) for p in ben_hooks]
        if npm_zip.exists():
            with zipfile.ZipFile(npm_zip, "r") as zf:
                entries = [
                    n
                    for n in zf.namelist()
                    if n.startswith("NPMStudy/Dataset/zip_malware/")
                    and not n.startswith("__MACOSX/")
                    and n.endswith(".tgz")
                ][:25]
                for ent in entries:
                    candidates.append((zf.read(ent), ent))

        for raw_b, aname in candidates[:50]:
            parsed = load_snapshot_from_bytes(raw_b, aname, ecosystem="npm")
            snap = parsed["snapshot"]
            if "package.json" not in snap.files:
                continue
            try:
                pj = json.loads(snap.files["package.json"])
            except json.JSONDecodeError:
                continue
            if not isinstance(pj, dict):
                continue
            pj_mut = dict(pj)
            pj_mut["name"] = "renamed-shadow-pkg-check"
            pj_mut["version"] = "99.99.99"
            pj_mut["author"] = "adversary-test"
            files_mut = dict(snap.files)
            files_mut["package.json"] = json.dumps(pj_mut)
            g1 = build_tac_graph(snap)
            g2 = build_tac_graph(PackageSnapshot(files=files_mut, package_name="renamed-shadow-pkg-check"))
            checked += 1
            if (
                g1.node_types == g2.node_types
                and g1.node_features == g2.node_features
                and g1.edge_index == g2.edge_index
                and g1.edge_types == g2.edge_types
            ):
                exact_matches += 1
    return {
        "real_packages_tested": checked,
        "bit_exact_matches": exact_matches,
        "invariance_rate": round(exact_matches / checked, 6) if checked > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 0-GPU CPU Pre-Pilot diagnostics on frozen Paper 5R data.")
    parser.add_argument("--frozen-jsonl", type=Path, required=True)
    parser.add_argument("--omcbench-jsonl", type=Path, required=True)
    parser.add_argument("--benign-val-files-jsonl", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, required=False)
    parser.add_argument("--raw-dir", type=Path, required=False)
    parser.add_argument("--out-receipt", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    records = load_jsonl_gz(args.frozen_jsonl)
    omc_records = load_jsonl_gz(args.omcbench_jsonl)
    bval_path = args.benign_val_files_jsonl
    if bval_path is None:
        sibling = args.frozen_jsonl.parent / "benign_val_files_v13.jsonl.gz"
        if sibling.exists():
            bval_path = sibling
    benign_val_files = load_jsonl_gz(bval_path) if bval_path and bval_path.exists() else []

    # Independent structural contract verification
    fold_clusters: dict[int, set[str]] = defaultdict(set)
    for r in records:
        assert "raw_code" not in r and "package_name" not in r, "Identifier leak in frozen JSONL!"
        fold_clusters[int(r["fold"])].add(str(r["cluster_id"]))
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            assert not (fold_clusters[f1] & fold_clusters[f2]), f"Cluster leak between folds {f1} and {f2}"

    receipt: dict[str, Any] = {
        "contract_version": "v1.3",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_gpu": True,
        "frozen_records_count": len(records),
        "omcbench_records_count": len(omc_records),
        "benign_val_files_count": len(benign_val_files),
        "independent_fold_disjoint_verified": True,
        "summary_ref": (
            json.loads(args.summary_json.read_text(encoding="utf-8"))["clean_corpus_stats"]
            if args.summary_json and args.summary_json.exists()
            else None
        ),
        "metadata_version_invariance_audit": run_metadata_rename_invariance_audit(args.raw_dir),
        "baselines_5fold_val_locked": {
            "arm1_shortcut_gbdt": run_5fold_val_locked_eval(records, omc_records, benign_val_files, "arm1_shortcut_gbdt"),
            "arm1_shortcut_logreg": run_5fold_val_locked_eval(records, omc_records, benign_val_files, "arm1_shortcut_logreg"),
            "arm2_malguard_tac_bag_gbdt": run_5fold_val_locked_eval(records, omc_records, benign_val_files, "arm2_malguard_tac_bag_gbdt"),
            "aux_static_cap_heuristic_non_guarddog": run_5fold_val_locked_eval(
                records, omc_records, benign_val_files, "aux_static_cap_heuristic_non_guarddog"
            ),
        },
        "real_batch_cpu_smoke": run_real_batch_cpu_smoke(records),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out_receipt} ({args.out_receipt.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
