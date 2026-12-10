#!/usr/bin/env python3
"""Pure read-only Stage 4 five-seed aggregator for `CapFlow-SSC v1.3` (`NB-P5R-S4-2`).

Reads completed seed outputs (`results.json`, `preds.json.gz`, `run_meta.json`, `nvidia_smi.txt`)
without touching any frozen v1.3 source/config/corpus file, verifies cross-seed lock identity and
zero binary OOF drift, and emits:
  1. `stage4_v13_5seed_summary.json` (Tables A/B/C: Val-Locked 1% FPR Mean+-SD, Paired Cluster
     Bootstrap contrasts + 5-seed pooled bootstrap CIs, Oracle Matched-FPR 0.5%/1.0%/2.0% ablation
     across OOF packages and OMCBench files, Go/No-Go gates G1..G6, and Stage 5 notes).
  2. `stage4_v13_gcs_manifest.json` (checksums, byte sizes, GCS URIs, Drive relative paths).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

ARM_NAMES: tuple[str, ...] = (
    "arm1_shortcut_only_tabular",
    "arm2_malguard_tac_bag_gbdt",
    "arm3_cerebro_scrubbed",
    "arm4_molot_m3_matched",
    "arm5_tac_graph_no_con",
    "arm6_capflow_ssc_full",
)

CORE_CODE_KEYS: tuple[str, ...] = (
    "src/capflow_ssc/__init__.py",
    "src/capflow_ssc/tac_graph.py",
    "src/capflow_ssc/models.py",
    "scripts/train_capflow_pilot.py",
    "configs/pilot_split_lock.json",
    "planning/PILOT_DESIGN.md",
)

CORE_INPUT_KEYS: tuple[str, ...] = (
    "capflow_v13_frozen.jsonl.gz",
    "omcbench_frozen.jsonl.gz",
    "benign_val_files_v13.jsonl.gz",
)

BASELINE_CONTRAST_KEYS: tuple[str, ...] = (
    "arm6_vs_arm4_molot_m3_matched",
    "arm6_vs_arm3_cerebro_scrubbed",
    "arm6_vs_arm5_tac_graph_no_con",
    "arm6_vs_arm2_malguard_tac_bag_gbdt",
    "arm6_vs_arm1_shortcut_only_tabular",
)

EVASION_SUBTYPE_KEYS: tuple[str, ...] = (
    "ev_pkg_json_bash_hook",
    "ev_pypi_setup_hook",
    "ev_cross_file_split",
    "ev_decode_dyn_eval",
    "ev_obf_high_entropy_hex",
    "ev_env_cred_exfil",
)

ORACLE_TARGET_FPRS: tuple[float, ...] = (0.005, 0.01, 0.02)

ORACLE_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ("arm6_vs_arm2_malguard_tac_bag_gbdt", "arm2_malguard_tac_bag_gbdt"),
    ("arm6_vs_arm5_tac_graph_no_con", "arm5_tac_graph_no_con"),
    ("arm6_vs_arm4_molot_m3_matched", "arm4_molot_m3_matched"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_json_gz(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


def summarize_values(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "sd": round(float(np.std(arr, ddof=ddof)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "values": [round(float(x), 6) for x in arr],
    }


def oracle_matched_fpr_threshold(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Tie-safe conservative quantile threshold guaranteeing `actual_fpr <= target_fpr`."""
    neg = np.sort(scores[y == 0])
    if neg.size == 0:
        return 0.5
    max_fp = int(np.floor(target_fpr * neg.size))
    if max_fp <= 0:
        return float(neg[-1]) + 1e-7
    idx = max(0, neg.size - max_fp - 1)
    return float(neg[idx]) + 1e-7


def evaluate_oracle_binary(y: np.ndarray, scores: np.ndarray, target_fpr: float) -> tuple[float, float, np.ndarray, float]:
    thresh = oracle_matched_fpr_threshold(y, scores, target_fpr)
    preds = (scores >= thresh).astype(np.int64)
    actual_fpr = float(np.mean(preds[y == 0] == 1)) if np.any(y == 0) else 0.0
    if actual_fpr > target_fpr + 1e-12:
        raise AssertionError(f"Oracle FPR violated budget {target_fpr}: actual_fpr={actual_fpr}")
    tpr = float(np.mean(preds[y == 1] == 1)) if np.any(y == 1) else 0.0
    return tpr, actual_fpr, preds, thresh


def resolve_seed_paths(seed_dir: Path, seed: int) -> dict[str, Path]:
    """Resolve Seed-42 (`stage3_v13_seed42_*`) or Stage-4 (`stage4_v13_seed{S}_*`) file bundle."""
    candidates = [f"stage4_v13_seed{seed}", f"stage3_v13_seed{seed}"]
    if seed == 42:
        candidates = [f"stage3_v13_seed{seed}", f"stage4_v13_seed{seed}"]
    for prefix in candidates:
        res_p = seed_dir / f"{prefix}_results.json"
        if res_p.is_file():
            paths = {
                "results": res_p,
                "preds": seed_dir / f"{prefix}_preds.json.gz",
                "run_meta": seed_dir / f"{prefix}_run_meta.json",
                "nvidia_smi": seed_dir / f"{prefix}_nvidia_smi.txt",
            }
            for key, p in paths.items():
                if not p.is_file():
                    raise FileNotFoundError(f"Missing {key} file for seed {seed}: {p}")
            return paths
    raise FileNotFoundError(f"No results.json found for seed {seed} in {seed_dir}")


def _paired_cluster_bootstrap(
    y: np.ndarray,
    cluster_ids: list[str],
    scores_a: np.ndarray,
    preds_a: np.ndarray,
    scores_b: np.ndarray,
    preds_b: np.ndarray,
    *,
    n_boot: int,
    boot_seed: int,
    include_auroc: bool = True,
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        groups[cid].append(idx)
    keys = sorted(groups)
    clu_to_idx = [np.asarray(groups[k], dtype=np.int64) for k in keys]
    n_clusters = len(clu_to_idx)

    def _stats(idx_arr: np.ndarray) -> tuple[float, float, float]:
        yy = y[idx_arr]
        pos = yy == 1
        neg = yy == 0
        tpr_d = float(np.mean(preds_a[idx_arr][pos] - preds_b[idx_arr][pos])) if np.any(pos) else 0.0
        fpr_d = float(np.mean(preds_a[idx_arr][neg] - preds_b[idx_arr][neg])) if np.any(neg) else 0.0
        if include_auroc and len(np.unique(yy)) >= 2:
            auc_d = float(roc_auc_score(yy, scores_a[idx_arr]) - roc_auc_score(yy, scores_b[idx_arr]))
        else:
            auc_d = 0.0
        return tpr_d, fpr_d, auc_d

    point_tpr, point_fpr, point_auc = _stats(np.arange(len(y), dtype=np.int64))
    rng = np.random.default_rng(boot_seed)
    boot_tpr = np.zeros(n_boot, dtype=np.float64)
    boot_fpr = np.zeros(n_boot, dtype=np.float64)
    boot_auc = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        boot_idx = np.concatenate([clu_to_idx[k] for k in sampled])
        boot_tpr[b], boot_fpr[b], boot_auc[b] = _stats(boot_idx)

    out: dict[str, Any] = {
        "n_clusters": n_clusters,
        "n_boot": n_boot,
        "delta_tpr": round(point_tpr, 6),
        "delta_tpr_ci95": [round(float(np.quantile(boot_tpr, 0.025)), 6), round(float(np.quantile(boot_tpr, 0.975)), 6)],
        "delta_fpr": round(point_fpr, 6),
        "delta_fpr_ci95": [round(float(np.quantile(boot_fpr, 0.025)), 6), round(float(np.quantile(boot_fpr, 0.975)), 6)],
    }
    if include_auroc:
        out["delta_auroc"] = round(point_auc, 6)
        out["delta_auroc_ci95"] = [
            round(float(np.quantile(boot_auc, 0.025)), 6),
            round(float(np.quantile(boot_auc, 0.975)), 6),
        ]
    return out


def _verify_and_extract_seed_arrays(
    seed: int,
    res_obj: dict[str, Any],
    preds_obj: dict[str, Any],
) -> dict[str, Any]:
    oof_rows = preds_obj["predictions"]
    y_oof = np.asarray([int(r["label"]) for r in oof_rows], dtype=np.int64)
    pkg_ids = [str(r["pkg_id"]) for r in oof_rows]
    cids = [str(r["cluster_id"]) for r in oof_rows]
    folds = np.asarray([int(r["fold"]) for r in oof_rows], dtype=np.int64)
    val_thresholds_by_arm = preds_obj["val_thresholds_by_arm"]

    oof_scores: dict[str, np.ndarray] = {}
    oof_preds: dict[str, np.ndarray] = {}
    max_bin_diff = 0.0

    for arm in ARM_NAMES:
        scores = np.asarray([float(r["scores_by_arm"][arm]) for r in oof_rows], dtype=np.float64)
        arm_thresh = {int(k): float(v) for k, v in val_thresholds_by_arm[arm].items()}
        thresh_vec = np.asarray([arm_thresh[int(f)] for f in folds], dtype=np.float64)
        bin_preds = (scores >= thresh_vec).astype(np.int64)
        oof_scores[arm] = scores
        oof_preds[arm] = bin_preds

        re_tpr = round(float(np.mean(bin_preds[y_oof == 1] == 1)), 6) if np.any(y_oof == 1) else 0.0
        re_fpr = round(float(np.mean(bin_preds[y_oof == 0] == 1)), 6) if np.any(y_oof == 0) else 0.0
        want_oof = res_obj["arms"][arm]["overall_oof"]
        diff_tpr = abs(re_tpr - float(want_oof["tpr_at_val_1pct_fpr"]))
        diff_fpr = abs(re_fpr - float(want_oof["actual_fpr"]))
        max_bin_diff = max(max_bin_diff, diff_tpr, diff_fpr)

    if max_bin_diff > 1e-12:
        raise AssertionError(f"Seed {seed} OOF binary discrepancy between preds.json.gz and results.json: {max_bin_diff}")

    file_rows = preds_obj["omc_file_predictions"]
    y_file = np.asarray([int(r["label"]) for r in file_rows], dtype=np.int64)
    file_folders = [str(r["pkg_folder"]) for r in file_rows]
    file_scores = {arm: np.asarray([float(r["scores_by_arm"][arm]) for r in file_rows], dtype=np.float64) for arm in ARM_NAMES}

    return {
        "y_oof": y_oof,
        "pkg_ids": pkg_ids,
        "cluster_ids": cids,
        "oof_scores": oof_scores,
        "oof_preds": oof_preds,
        "y_file": y_file,
        "file_folders": file_folders,
        "file_scores": file_scores,
        "max_oof_binary_diff": round(float(max_bin_diff), 8),
    }


def _aggregate_arm_section(
    seed_results: list[dict[str, Any]],
    arm: str,
    section: str,
    metrics: tuple[str, ...],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in metrics:
        vals = [r["arms"][arm][section][m] for r in seed_results]
        if any(v is not None for v in vals):
            out[m] = summarize_values([float(v) for v in vals])
    return out


def aggregate_stage4(
    *,
    outputs_root: Path,
    seeds: list[int],
    gcs_prefix: str,
    drive_prefix: str,
    n_boot: int = 1000,
    boot_seed: int = 20261208,
) -> tuple[dict[str, Any], dict[str, Any]]:
    seed_results: list[dict[str, Any]] = []
    seed_metas: list[dict[str, Any]] = []
    seed_arrays: list[dict[str, Any]] = []
    manifest_seeds: dict[str, Any] = {}

    ref_code_sha: dict[str, str] | None = None
    ref_input_sha: dict[str, str] | None = None
    ref_pkg_ids: list[str] | None = None
    ref_y_oof: np.ndarray | None = None
    ref_file_folders: list[str] | None = None
    ref_y_file: np.ndarray | None = None

    seed_prov: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = outputs_root / f"seed{seed}"
        paths = resolve_seed_paths(seed_dir, seed)
        meta = load_json(paths["run_meta"])
        res = load_json(paths["results"])
        preds = load_json_gz(paths["preds"])

        code_sha = {k: str(meta["code_sha256"][k]) for k in CORE_CODE_KEYS}
        input_sha = {k: str(meta["input_sha256"][k]) for k in CORE_INPUT_KEYS}
        if ref_code_sha is None:
            ref_code_sha = code_sha
            ref_input_sha = input_sha
        else:
            if code_sha != ref_code_sha:
                raise AssertionError(f"Seed {seed} code_sha256 mismatch: {code_sha} != {ref_code_sha}")
            if input_sha != ref_input_sha:
                raise AssertionError(f"Seed {seed} input_sha256 mismatch: {input_sha} != {ref_input_sha}")

        # Verify SHA-256 of artifacts recorded inside run_meta when available
        recorded_out = meta.get("output_artifacts") or {}
        seed_manifest_files: dict[str, Any] = {}
        for ftype in ("results", "preds", "nvidia_smi", "run_meta"):
            p = paths[ftype]
            f_sha = sha256_file(p)
            f_bytes = p.stat().st_size
            if ftype != "run_meta" and p.name in recorded_out:
                want_sha = recorded_out[p.name].get("sha256")
                if want_sha and f_sha != want_sha:
                    raise AssertionError(f"Artifact SHA mismatch for {p}: {f_sha} != {want_sha}")
            seed_manifest_files[p.name] = {
                "bytes": f_bytes,
                "sha256": f_sha,
                "gcs_uri": f"{gcs_prefix.rstrip('/')}/seed{seed}/{p.name}",
                "drive_rel_path": f"{drive_prefix.rstrip('/')}/seed{seed}/{p.name}",
            }
        manifest_seeds[str(seed)] = seed_manifest_files

        arrs = _verify_and_extract_seed_arrays(seed, res, preds)
        if ref_pkg_ids is None:
            ref_pkg_ids = arrs["pkg_ids"]
            ref_y_oof = arrs["y_oof"]
            ref_file_folders = arrs["file_folders"]
            ref_y_file = arrs["y_file"]
        else:
            if arrs["pkg_ids"] != ref_pkg_ids or not np.array_equal(arrs["y_oof"], ref_y_oof):
                raise AssertionError(f"Seed {seed} OOF package/label alignment mismatch vs first seed")
            if arrs["file_folders"] != ref_file_folders or not np.array_equal(arrs["y_file"], ref_y_file):
                raise AssertionError(f"Seed {seed} OMCBench file alignment mismatch vs first seed")

        seed_results.append(res)
        seed_metas.append(meta)
        seed_arrays.append(arrs)
        seed_prov.append(
            {
                "seed": seed,
                "wandb_run_id": meta.get("wandb_run_id"),
                "wandb_url": meta.get("wandb_url"),
                "wandb_error": meta.get("wandb_error"),
                "gpu_desc": meta.get("gpu_desc"),
                "wall_elapsed_sec": meta.get("wall_elapsed_sec"),
                "train_elapsed_sec": meta.get("train_elapsed_sec"),
                "gcs_verified": meta.get("gcs_verified"),
                "max_oof_binary_diff": arrs["max_oof_binary_diff"],
            }
        )

    assert ref_pkg_ids is not None and ref_y_oof is not None and ref_file_folders is not None and ref_y_file is not None
    ref_cids = seed_arrays[0]["cluster_ids"]

    # Table A: Val-locked 1% FPR multi-seed summary
    val_locked: dict[str, Any] = {}
    for arm in ARM_NAMES:
        evasion_summary = {
            ek: {
                "mal_n": int(seed_results[0]["arms"][arm]["evasion_subtypes"][ek]["mal_n"]),
                "recall_at_1pct_fpr": summarize_values(
                    [float(r["arms"][arm]["evasion_subtypes"][ek]["recall_at_1pct_fpr"]) for r in seed_results]
                ),
            }
            for ek in EVASION_SUBTYPE_KEYS
        }
        arm_summary: dict[str, Any] = {
            "overall_oof": _aggregate_arm_section(
                seed_results, arm, "overall_oof", ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "macro_f1", "pos_f1")
            ),
            "cluster_macro_oof": _aggregate_arm_section(
                seed_results, arm, "cluster_macro_oof", ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "macro_f1", "pos_f1")
            ),
            "hard_benign_fpr": summarize_values([float(r["arms"][arm]["hard_benign_fpr"]) for r in seed_results]),
            "sub10kb_stratum": _aggregate_arm_section(
                seed_results, arm, "sub10kb_stratum", ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "pos_f1")
            ),
            "micro_sub3kb_le2files_stratum": _aggregate_arm_section(
                seed_results, arm, "micro_sub3kb_le2files_stratum", ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "pos_f1")
            ),
            "size_file_matched_stratum": _aggregate_arm_section(
                seed_results, arm, "size_file_matched_stratum", ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "pos_f1")
            ),
            "pkg_json_only_bash_hook_recall": summarize_values(
                [float(r["arms"][arm]["pkg_json_only_bash_hook_recall"]) for r in seed_results]
            ),
            "obfuscated_mal_recall": summarize_values(
                [float(r["arms"][arm]["obfuscated_mal_recall"]) for r in seed_results]
            ),
            "source_visible_mal_recall": summarize_values(
                [float(r["arms"][arm]["source_visible_mal_recall"]) for r in seed_results]
            ),
            "evasion_subtypes": evasion_summary,
            "cross_eco_npm_to_pypi": _aggregate_arm_section(
                seed_results,
                arm,
                "cross_eco_npm_to_pypi",
                ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "hard_benign_fpr", "pos_f1"),
            ),
            "cross_eco_pypi_to_npm": _aggregate_arm_section(
                seed_results,
                arm,
                "cross_eco_pypi_to_npm",
                ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "hard_benign_fpr", "pos_f1"),
            ),
            "omcbench_pkg": _aggregate_arm_section(
                seed_results, arm, "omcbench_pkg", ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "macro_f1", "pos_f1")
            ),
            "omcbench_file_loc": _aggregate_arm_section(
                seed_results,
                arm,
                "omcbench_file_loc",
                ("auroc", "pr_auc", "tpr_at_val_1pct_fpr", "actual_fpr", "macro_f1", "pos_f1", "top1_mal_file_loc_acc", "pos_f1_at_0_5"),
            ),
        }
        val_locked[arm] = arm_summary

    # Table B: Paired cluster-bootstrap contrasts (per-seed summary + pooled 5-seed cluster bootstrap)
    mean_oof_scores = {
        arm: np.mean(np.stack([arr["oof_scores"][arm] for arr in seed_arrays], axis=0), axis=0)
        for arm in ARM_NAMES
    }
    mean_oof_preds = {
        arm: np.mean(np.stack([arr["oof_preds"][arm].astype(np.float64) for arr in seed_arrays], axis=0), axis=0)
        for arm in ARM_NAMES
    }

    contrasts_5seed: dict[str, Any] = {}
    for c_key in BASELINE_CONTRAST_KEYS:
        base_arm = c_key.removeprefix("arm6_vs_")
        per_seed_c = [r["paired_cluster_bootstrap_contrasts"][c_key] for r in seed_results]
        pooled = _paired_cluster_bootstrap(
            ref_y_oof,
            ref_cids,
            mean_oof_scores["arm6_capflow_ssc_full"],
            mean_oof_preds["arm6_capflow_ssc_full"],
            mean_oof_scores[base_arm],
            mean_oof_preds[base_arm],
            n_boot=n_boot,
            boot_seed=boot_seed,
            include_auroc=True,
        )
        contrasts_5seed[c_key] = {
            "delta_tpr_at_1pct_fpr": summarize_values([float(c["delta_tpr_at_1pct_fpr"]) for c in per_seed_c]),
            "delta_fpr_at_1pct": summarize_values([float(c["delta_fpr_at_1pct"]) for c in per_seed_c]),
            "delta_auroc": summarize_values([float(c["delta_auroc"]) for c in per_seed_c]),
            "n_seeds_tpr_ci95_gt_0": sum(1 for c in per_seed_c if float(c["delta_tpr_ci95"][0]) > 0.0),
            "n_seeds_fpr_ci95_lt_0": sum(1 for c in per_seed_c if float(c["delta_fpr_ci95"][1]) < 0.0),
            "n_seeds_auroc_ci95_gt_0": sum(1 for c in per_seed_c if float(c["delta_auroc_ci95"][0]) > 0.0),
            "pooled_5seed_cluster_bootstrap": pooled,
        }

    # Table C: NB-P5R-S4-2 Oracle Matched-FPR ablation (0.5%, 1.0%, 2.0%) across OOF & OMCBench files
    mean_file_scores = {
        arm: np.mean(np.stack([arr["file_scores"][arm] for arr in seed_arrays], axis=0), axis=0)
        for arm in ARM_NAMES
    }

    def _compute_oracle_section(score_key: str, y_vec: np.ndarray, clusters: list[str]) -> dict[str, Any]:
        section_out: dict[str, Any] = {}
        for target_fpr in ORACLE_TARGET_FPRS:
            tag = f"target_fpr_{target_fpr:.3f}"
            per_arm_stats: dict[str, Any] = {}
            per_seed_preds: dict[str, list[np.ndarray]] = defaultdict(list)
            per_seed_tprs: dict[str, list[float]] = defaultdict(list)
            per_seed_fprs: dict[str, list[float]] = defaultdict(list)
            for arm in ARM_NAMES:
                for arr in seed_arrays:
                    tpr_v, fpr_v, p_arr, _ = evaluate_oracle_binary(y_vec, arr[score_key][arm], target_fpr)
                    per_seed_tprs[arm].append(tpr_v)
                    per_seed_fprs[arm].append(fpr_v)
                    per_seed_preds[arm].append(p_arr.astype(np.float64))
                per_arm_stats[arm] = {
                    "tpr": summarize_values(per_seed_tprs[arm]),
                    "actual_fpr": summarize_values(per_seed_fprs[arm]),
                }

            deltas: dict[str, Any] = {}
            mean_scores_dict = mean_oof_scores if score_key == "oof_scores" else mean_file_scores
            mean_pred6 = np.mean(np.stack(per_seed_preds["arm6_capflow_ssc_full"], axis=0), axis=0)
            for c_key, base_arm in ORACLE_CONTRAST_PAIRS:
                d_tprs = [a - b for a, b in zip(per_seed_tprs["arm6_capflow_ssc_full"], per_seed_tprs[base_arm], strict=True)]
                d_fprs = [a - b for a, b in zip(per_seed_fprs["arm6_capflow_ssc_full"], per_seed_fprs[base_arm], strict=True)]
                mean_pred_b = np.mean(np.stack(per_seed_preds[base_arm], axis=0), axis=0)
                pooled_c = _paired_cluster_bootstrap(
                    y_vec,
                    clusters,
                    mean_scores_dict["arm6_capflow_ssc_full"],
                    mean_pred6,
                    mean_scores_dict[base_arm],
                    mean_pred_b,
                    n_boot=n_boot,
                    boot_seed=boot_seed + round(target_fpr * 1000),
                    include_auroc=False,
                )
                deltas[c_key] = {
                    "delta_tpr": summarize_values(d_tprs),
                    "delta_fpr": summarize_values(d_fprs),
                    "pooled_5seed_cluster_bootstrap": pooled_c,
                }
            section_out[tag] = {"target_fpr": target_fpr, "arms": per_arm_stats, "contrasts": deltas}
        return section_out

    oracle_ablation = {
        "overall_oof": {
            "n": len(ref_y_oof),
            "cluster_unit": "cluster_id",
            **_compute_oracle_section("oof_scores", ref_y_oof, ref_cids),
        },
        "omcbench_file_loc": {
            "n": len(ref_y_file),
            "cluster_unit": "pkg_folder",
            **_compute_oracle_section("file_scores", ref_y_file, ref_file_folders),
        },
    }

    # Automated Go/No-Go verification across all 5 seeds
    a6 = val_locked["arm6_capflow_ssc_full"]
    a4 = val_locked["arm4_molot_m3_matched"]
    a2 = val_locked["arm2_malguard_tac_bag_gbdt"]
    a1 = val_locked["arm1_shortcut_only_tabular"]

    c_a4 = contrasts_5seed["arm6_vs_arm4_molot_m3_matched"]
    c_a3 = contrasts_5seed["arm6_vs_arm3_cerebro_scrubbed"]
    c_a2 = contrasts_5seed["arm6_vs_arm2_malguard_tac_bag_gbdt"]

    g1_pass = (
        c_a4["delta_tpr_at_1pct_fpr"]["mean"] >= 0.03
        and c_a4["pooled_5seed_cluster_bootstrap"]["delta_tpr_ci95"][0] > 0.0
    )
    g2_pass = (
        c_a3["delta_tpr_at_1pct_fpr"]["mean"] >= 0.03
        and c_a3["pooled_5seed_cluster_bootstrap"]["delta_tpr_ci95"][0] > 0.0
    )
    g3_pass = a6["hard_benign_fpr"]["mean"] <= a4["hard_benign_fpr"]["mean"]
    g4_pass = (
        a6["size_file_matched_stratum"]["tpr_at_val_1pct_fpr"]["mean"]
        > a1["size_file_matched_stratum"]["tpr_at_val_1pct_fpr"]["mean"]
        and a6["micro_sub3kb_le2files_stratum"]["tpr_at_val_1pct_fpr"]["mean"]
        > a1["micro_sub3kb_le2files_stratum"]["tpr_at_val_1pct_fpr"]["mean"]
        and a6["micro_sub3kb_le2files_stratum"]["actual_fpr"]["mean"]
        < a1["micro_sub3kb_le2files_stratum"]["actual_fpr"]["mean"]
    )
    g5_pass = (
        a6["overall_oof"]["auroc"]["mean"] > a2["overall_oof"]["auroc"]["mean"]
        and a6["overall_oof"]["pr_auc"]["mean"] > a2["overall_oof"]["pr_auc"]["mean"]
        and a6["overall_oof"]["tpr_at_val_1pct_fpr"]["mean"] > a2["overall_oof"]["tpr_at_val_1pct_fpr"]["mean"]
        and a6["overall_oof"]["actual_fpr"]["mean"] <= 0.011
        and a6["overall_oof"]["actual_fpr"]["mean"] < a2["overall_oof"]["actual_fpr"]["mean"]
        and a6["omcbench_pkg"]["tpr_at_val_1pct_fpr"]["mean"] > a2["omcbench_pkg"]["tpr_at_val_1pct_fpr"]["mean"]
    )
    g6_pass = (
        a6["omcbench_file_loc"]["tpr_at_val_1pct_fpr"]["mean"] > a4["omcbench_file_loc"]["tpr_at_val_1pct_fpr"]["mean"]
        and a6["omcbench_file_loc"]["top1_mal_file_loc_acc"]["mean"]
        > a4["omcbench_file_loc"]["top1_mal_file_loc_acc"]["mean"]
        and a6["omcbench_file_loc"]["auroc"]["mean"] > a4["omcbench_file_loc"]["auroc"]["mean"]
        and a6["omcbench_file_loc"]["pr_auc"]["mean"] > a4["omcbench_file_loc"]["pr_auc"]["mean"]
    )

    go_no_go = {
        "G1_vs_MOLOT_M3": {
            "status": "PASS" if g1_pass else "FAIL",
            "seeds_passed": sum(
                1
                for c in [r["paired_cluster_bootstrap_contrasts"]["arm6_vs_arm4_molot_m3_matched"] for r in seed_results]
                if float(c["delta_tpr_at_1pct_fpr"]) >= 0.03 and float(c["delta_tpr_ci95"][0]) > 0.0
            ),
            "mean_delta_tpr": c_a4["delta_tpr_at_1pct_fpr"]["mean"],
            "pooled_ci95": c_a4["pooled_5seed_cluster_bootstrap"]["delta_tpr_ci95"],
        },
        "G2_vs_Cerebro": {
            "status": "PASS" if g2_pass else "FAIL",
            "seeds_passed": sum(
                1
                for c in [r["paired_cluster_bootstrap_contrasts"]["arm6_vs_arm3_cerebro_scrubbed"] for r in seed_results]
                if float(c["delta_tpr_at_1pct_fpr"]) >= 0.03 and float(c["delta_tpr_ci95"][0]) > 0.0
            ),
            "mean_delta_tpr": c_a3["delta_tpr_at_1pct_fpr"]["mean"],
            "pooled_ci95": c_a3["pooled_5seed_cluster_bootstrap"]["delta_tpr_ci95"],
        },
        "G3_hard_benign_fpr": {
            "status": "PASS" if g3_pass else "FAIL",
            "seeds_passed": sum(
                1
                for r in seed_results
                if float(r["arms"]["arm6_capflow_ssc_full"]["hard_benign_fpr"])
                <= float(r["arms"]["arm4_molot_m3_matched"]["hard_benign_fpr"])
            ),
            "arm6_mean_fpr": a6["hard_benign_fpr"]["mean"],
            "arm4_mean_fpr": a4["hard_benign_fpr"]["mean"],
        },
        "G4_anti_shortcut": {
            "status": "PASS" if g4_pass else "FAIL",
            "seeds_passed": sum(
                1
                for r in seed_results
                if float(r["arms"]["arm6_capflow_ssc_full"]["size_file_matched_stratum"]["tpr_at_val_1pct_fpr"])
                > float(r["arms"]["arm1_shortcut_only_tabular"]["size_file_matched_stratum"]["tpr_at_val_1pct_fpr"])
                and float(r["arms"]["arm6_capflow_ssc_full"]["micro_sub3kb_le2files_stratum"]["tpr_at_val_1pct_fpr"])
                > float(r["arms"]["arm1_shortcut_only_tabular"]["micro_sub3kb_le2files_stratum"]["tpr_at_val_1pct_fpr"])
            ),
            "arm6_matched_tpr_mean": a6["size_file_matched_stratum"]["tpr_at_val_1pct_fpr"]["mean"],
            "arm1_matched_tpr_mean": a1["size_file_matched_stratum"]["tpr_at_val_1pct_fpr"]["mean"],
            "arm6_micro_tpr_mean": a6["micro_sub3kb_le2files_stratum"]["tpr_at_val_1pct_fpr"]["mean"],
            "arm1_micro_tpr_mean": a1["micro_sub3kb_le2files_stratum"]["tpr_at_val_1pct_fpr"]["mean"],
        },
        "G5_Gap_A_vs_MalGuard_GBDT": {
            "status": "PASS" if g5_pass else "FAIL",
            "seeds_passed": sum(
                1
                for r in seed_results
                if float(r["arms"]["arm6_capflow_ssc_full"]["overall_oof"]["auroc"])
                > float(r["arms"]["arm2_malguard_tac_bag_gbdt"]["overall_oof"]["auroc"])
                and float(r["arms"]["arm6_capflow_ssc_full"]["overall_oof"]["tpr_at_val_1pct_fpr"])
                > float(r["arms"]["arm2_malguard_tac_bag_gbdt"]["overall_oof"]["tpr_at_val_1pct_fpr"])
                and float(r["arms"]["arm6_capflow_ssc_full"]["overall_oof"]["actual_fpr"])
                < float(r["arms"]["arm2_malguard_tac_bag_gbdt"]["overall_oof"]["actual_fpr"])
            ),
            "arm6_auroc_mean": a6["overall_oof"]["auroc"]["mean"],
            "arm2_auroc_mean": a2["overall_oof"]["auroc"]["mean"],
            "arm6_tpr_mean": a6["overall_oof"]["tpr_at_val_1pct_fpr"]["mean"],
            "arm2_tpr_mean": a2["overall_oof"]["tpr_at_val_1pct_fpr"]["mean"],
            "arm6_fpr_mean": a6["overall_oof"]["actual_fpr"]["mean"],
            "arm2_fpr_mean": a2["overall_oof"]["actual_fpr"]["mean"],
            "pooled_delta_fpr_ci95": c_a2["pooled_5seed_cluster_bootstrap"]["delta_fpr_ci95"],
        },
        "G6_Gap_B_OMCBench_file_loc": {
            "status": "PASS" if g6_pass else "FAIL",
            "seeds_passed": sum(
                1
                for r in seed_results
                if float(r["arms"]["arm6_capflow_ssc_full"]["omcbench_file_loc"]["tpr_at_val_1pct_fpr"])
                > float(r["arms"]["arm4_molot_m3_matched"]["omcbench_file_loc"]["tpr_at_val_1pct_fpr"])
                and float(r["arms"]["arm6_capflow_ssc_full"]["omcbench_file_loc"]["top1_mal_file_loc_acc"])
                > float(r["arms"]["arm4_molot_m3_matched"]["omcbench_file_loc"]["top1_mal_file_loc_acc"])
            ),
            "arm6_file_tpr_mean": a6["omcbench_file_loc"]["tpr_at_val_1pct_fpr"]["mean"],
            "arm4_file_tpr_mean": a4["omcbench_file_loc"]["tpr_at_val_1pct_fpr"]["mean"],
            "arm6_top1_mean": a6["omcbench_file_loc"]["top1_mal_file_loc_acc"]["mean"],
            "arm4_top1_mean": a4["omcbench_file_loc"]["top1_mal_file_loc_acc"]["mean"],
        },
        "all_6_gates_pass": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and g6_pass),
    }

    summary = {
        "contract_version": "v1.3",
        "stage": "Stage 4 — 5-Seed Read-Only Aggregation",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": {
            "seeds": seeds,
            "n_seeds": len(seeds),
            "sd_ddof": 1 if len(seeds) > 1 else 0,
            "frozen_code_sha256": ref_code_sha,
            "frozen_input_sha256": ref_input_sha,
            "per_seed": seed_prov,
            "all_seeds_zero_binary_oof_drift": all(p["max_oof_binary_diff"] == 0.0 for p in seed_prov),
        },
        "val_locked_1pct_fpr_5seed": val_locked,
        "paired_cluster_bootstrap_contrasts_5seed": contrasts_5seed,
        "oracle_matched_fpr_ablation_5seed": oracle_ablation,
        "go_no_go_5seed_gates": go_no_go,
        "stage5_notes": {
            "NB-P5R-S4-3_cross_eco_scope": (
                "Frozen `train_capflow_pilot.py` logs aggregate cross-ecosystem metrics (`cross_eco_npm_to_pypi` and "
                "`cross_eco_pypi_to_npm`) in `results.json` rather than dumping per-package zero-shot transfer "
                "score arrays into `preds.json.gz`. Accordingly, Stage 4 aggregates exact 5-seed zero-shot metrics "
                "from `results.json` while keeping frozen code/artifacts strictly untouched, and Stage 5 will "
                "document the `PyPI -> npm` install-hook base-rate shift and perform clean unlabeled target-benign "
                "1% quantile calibration as a dedicated post-freeze boundary check if requested."
            )
        },
    }

    manifest = {
        "contract_version": "v1.3",
        "generated_at_utc": summary["generated_at_utc"],
        "gcs_prefix": gcs_prefix.rstrip("/"),
        "drive_prefix": drive_prefix.rstrip("/"),
        "seeds": manifest_seeds,
        "summary_objects": {},
    }
    return summary, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure read-only 5-seed aggregator for CapFlow-SSC v1.3.")
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--out-summary-json", type=Path, required=True)
    parser.add_argument("--out-manifest-json", type=Path, required=True)
    parser.add_argument(
        "--gcs-prefix",
        type=str,
        default="gs://papers-primary-paper0528kazusa/papers/paper5r-capflow-ssc/outputs_v13",
    )
    parser.add_argument("--drive-prefix", type=str, default="papers/paper5r-capflow-ssc/outputs_v13")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--boot-seed", type=int, default=20261208)
    args = parser.parse_args()

    summary, manifest = aggregate_stage4(
        outputs_root=args.outputs_root,
        seeds=args.seeds,
        gcs_prefix=args.gcs_prefix,
        drive_prefix=args.drive_prefix,
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
    )

    args.out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest["summary_objects"][args.out_summary_json.name] = {
        "bytes": args.out_summary_json.stat().st_size,
        "sha256": sha256_file(args.out_summary_json),
        "gcs_uri": f"{args.gcs_prefix.rstrip('/')}/{args.out_summary_json.name}",
        "drive_rel_path": f"{args.drive_prefix.rstrip('/')}/{args.out_summary_json.name}",
    }
    args.out_manifest_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_summary_json} ({args.out_summary_json.stat().st_size} bytes)")
    print(f"WROTE {args.out_manifest_json} ({args.out_manifest_json.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
