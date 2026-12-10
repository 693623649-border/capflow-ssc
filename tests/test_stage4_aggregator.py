"""Unit tests for pure read-only Stage 4 five-seed aggregator (`NB-P5R-S4-2`)."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

AGG_PATH = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_stage4_v13_5seeds.py"
SPEC = importlib.util.spec_from_file_location("aggregate_stage4_v13_5seeds", AGG_PATH)
assert SPEC is not None and SPEC.loader is not None
AGG = importlib.util.module_from_spec(SPEC)
sys.modules["aggregate_stage4_v13_5seeds"] = AGG
SPEC.loader.exec_module(AGG)


def test_oracle_matched_fpr_tie_safety_and_monotonicity() -> None:
    y = np.asarray([0] * 200 + [1] * 50, dtype=np.int64)
    # Heavy tie cluster among negatives near the cutoff
    neg_scores = np.concatenate([np.linspace(0.0, 0.5, 195), np.asarray([0.85, 0.85, 0.85, 0.90, 0.95])])
    pos_scores = np.linspace(0.4, 0.99, 50)
    scores = np.concatenate([neg_scores, pos_scores])

    prev_thresh = float("inf")
    prev_tpr = -1.0
    for target_fpr in (0.005, 0.01, 0.02):
        tpr, actual_fpr, _, thresh = AGG.evaluate_oracle_binary(y, scores, target_fpr)
        assert actual_fpr <= target_fpr + 1e-12
        assert thresh <= prev_thresh
        assert tpr >= prev_tpr - 1e-12
        prev_thresh = thresh
        prev_tpr = tpr


def _make_synthetic_seed_dir(
    root: Path,
    seed: int,
    *,
    code_override: dict[str, str] | None = None,
    drift_arm6_res_tpr: bool = False,
) -> None:
    prefix = f"stage3_v13_seed{seed}" if seed == 42 else f"stage4_v13_seed{seed}"
    seed_dir = root / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # 1000 packages (500 neg, 500 pos), 5 folds x 200 pkgs, distinct clusters
    n_pkg = 1000
    y_pkg = np.asarray([0 if i < 500 else 1 for i in range(n_pkg)], dtype=np.int64)
    folds = np.asarray([i % 5 for i in range(n_pkg)], dtype=np.int64)
    clusters = [f"clu_{i // 2}" for i in range(n_pkg)]

    # OMCBench files: 100 multi-file packages, 3 files each -> 300 files
    n_files = 300
    y_file = np.asarray([1 if i % 3 == 0 else 0 for i in range(n_files)], dtype=np.int64)
    file_folders = [f"omc_{i // 3}" for i in range(n_files)]

    arm_profiles = {
        "arm1_shortcut_only_tabular": (0.32, 0.45, 0.30, 0.30, 0.05),
        "arm2_malguard_tac_bag_gbdt": (0.58, 0.80, 0.55, 0.52, 0.02),
        "arm3_cerebro_scrubbed": (0.42, 0.65, 0.40, 0.45, 0.02),
        "arm4_molot_m3_matched": (0.35, 0.58, 0.42, 0.40, 0.015),
        "arm5_tac_graph_no_con": (0.72, 0.88, 0.70, 0.68, 0.012),
        "arm6_capflow_ssc_full": (0.78, 0.91, 0.82, 0.75, 0.005),
    }

    rng = np.random.default_rng(seed)
    val_thresholds_by_arm: dict[str, dict[str, float]] = {}
    file_val_thresholds_by_arm: dict[str, dict[str, float]] = {}
    oof_scores: dict[str, np.ndarray] = {}
    oof_preds: dict[str, np.ndarray] = {}
    file_scores: dict[str, np.ndarray] = {}

    for arm, (pos_base, _auc_bias, file_bias, _, fpr_target) in arm_profiles.items():
        neg_s = np.clip(rng.uniform(0.05, 0.65, size=n_pkg), 0.0, 0.99)
        pos_s = np.clip(pos_base + rng.uniform(-0.18, 0.20, size=n_pkg), 0.0, 0.999)
        # Guarantee strictly top-scoring negatives create predictable <= target FPR
        s = np.where(y_pkg == 1, pos_s, neg_s)
        s = np.round(s, 8)
        # Pick threshold per fold that preserves fpr_target strictly
        val_t: dict[str, float] = {}
        p = np.zeros(n_pkg, dtype=np.int64)
        for f in range(5):
            neg_fold = np.sort(s[(folds == f) & (y_pkg == 0)])
            idx = max(0, len(neg_fold) - max(0, int(np.floor(fpr_target * len(neg_fold)))) - 1)
            th = round(float(neg_fold[idx]) + 1e-7, 8)
            val_t[str(f)] = th
            m = folds == f
            p[m] = (s[m] >= th).astype(np.int64)
        val_thresholds_by_arm[arm] = val_t
        oof_scores[arm] = s
        oof_preds[arm] = p

        fs_neg = np.clip(rng.uniform(0.05, 0.50, size=n_files), 0.0, 0.99)
        fs_pos = np.clip(file_bias + rng.uniform(-0.15, 0.20, size=n_files), 0.0, 0.999)
        fs = np.round(np.where(y_file == 1, fs_pos, fs_neg), 8)
        file_scores[arm] = fs
        file_val_thresholds_by_arm[arm] = {str(f): 0.45 for f in range(5)}

    arms_res: dict[str, Any] = {}
    for arm in AGG.ARM_NAMES:
        s = oof_scores[arm]
        p = oof_preds[arm]
        tpr_v = round(float(np.mean(p[y_pkg == 1] == 1)), 6)
        fpr_v = round(float(np.mean(p[y_pkg == 0] == 1)), 6)
        if drift_arm6_res_tpr and arm == "arm6_capflow_ssc_full":
            tpr_v = round(tpr_v + 0.05, 6)
        auroc_v = round(float(roc_auc_score(y_pkg, s)), 6)
        ap_v = round(float(average_precision_score(y_pkg, s)), 6)
        mf1_v = round(float(f1_score(y_pkg, p, average="macro", zero_division=0)), 6)
        pf1_v = round(float(f1_score(y_pkg, p, pos_label=1, zero_division=0)), 6)
        fs = file_scores[arm]
        ft = 0.45
        fp = (fs >= ft).astype(np.int64)
        f_tpr = round(float(np.mean(fp[y_file == 1] == 1)), 6)
        f_fpr = round(float(np.mean(fp[y_file == 0] == 1)), 6)
        f_auc = round(float(roc_auc_score(y_file, fs)), 6)
        f_ap = round(float(average_precision_score(y_file, fs)), 6)
        is_a6 = arm == "arm6_capflow_ssc_full"

        arms_res[arm] = {
            "overall_oof": {
                "n": n_pkg,
                "n_pos": 500,
                "n_neg": 500,
                "auroc": auroc_v,
                "pr_auc": ap_v,
                "tpr_at_val_1pct_fpr": tpr_v,
                "actual_fpr": fpr_v,
                "macro_f1": mf1_v,
                "pos_f1": pf1_v,
            },
            "cluster_macro_oof": {
                "auroc": auroc_v,
                "pr_auc": ap_v,
                "tpr_at_val_1pct_fpr": tpr_v,
                "actual_fpr": fpr_v,
                "macro_f1": mf1_v,
                "pos_f1": pf1_v,
            },
            "hard_benign_fpr": 0.01 if is_a6 else 0.015,
            "sub10kb_stratum": {
                "auroc": auroc_v,
                "pr_auc": ap_v,
                "tpr_at_val_1pct_fpr": tpr_v,
                "actual_fpr": fpr_v,
                "pos_f1": pf1_v,
            },
            "micro_sub3kb_le2files_stratum": {
                "auroc": auroc_v,
                "pr_auc": ap_v,
                "tpr_at_val_1pct_fpr": 0.85 if is_a6 else 0.65,
                "actual_fpr": 0.02 if is_a6 else 0.10,
                "pos_f1": pf1_v,
            },
            "size_file_matched_stratum": {
                "auroc": auroc_v,
                "pr_auc": ap_v,
                "tpr_at_val_1pct_fpr": 0.72 if is_a6 else 0.35,
                "actual_fpr": fpr_v,
                "pos_f1": pf1_v,
            },
            "pkg_json_only_bash_hook_recall": tpr_v,
            "obfuscated_mal_recall": tpr_v,
            "source_visible_mal_recall": tpr_v,
            "evasion_subtypes": {ek: {"mal_n": 25, "recall_at_1pct_fpr": tpr_v} for ek in AGG.EVASION_SUBTYPE_KEYS},
            "cross_eco_npm_to_pypi": {
                "auroc": 0.82 if is_a6 else 0.75,
                "pr_auc": 0.72 if is_a6 else 0.60,
                "tpr_at_val_1pct_fpr": 0.50 if is_a6 else 0.30,
                "actual_fpr": 0.017 if is_a6 else 0.03,
                "hard_benign_fpr": 0.019 if is_a6 else 0.04,
                "pos_f1": 0.63,
            },
            "cross_eco_pypi_to_npm": {
                "auroc": 0.79 if is_a6 else 0.72,
                "pr_auc": 0.75 if is_a6 else 0.65,
                "tpr_at_val_1pct_fpr": 0.62 if is_a6 else 0.55,
                "actual_fpr": 0.21,
                "hard_benign_fpr": 0.30,
                "pos_f1": 0.63,
            },
            "omcbench_pkg": {
                "auroc": 0.97 if is_a6 else 0.90,
                "pr_auc": 0.97 if is_a6 else 0.90,
                "tpr_at_val_1pct_fpr": 0.78 if is_a6 else 0.68,
                "actual_fpr": 0.0025,
                "macro_f1": 0.87,
                "pos_f1": 0.86,
            },
            "omcbench_file_loc": {
                "auroc": f_auc,
                "pr_auc": f_ap,
                "tpr_at_val_1pct_fpr": f_tpr,
                "actual_fpr": f_fpr,
                "macro_f1": 0.85,
                "pos_f1": 0.76 if is_a6 else 0.60,
                "top1_mal_file_loc_acc": 0.92 if is_a6 else 0.85,
                "pos_f1_at_0_5": 0.73,
            },
        }

    s6, p6 = oof_scores["arm6_capflow_ssc_full"], oof_preds["arm6_capflow_ssc_full"]
    contrasts: dict[str, Any] = {}
    for c_key in AGG.BASELINE_CONTRAST_KEYS:
        base_arm = c_key.removeprefix("arm6_vs_")
        sb, pb = oof_scores[base_arm], oof_preds[base_arm]
        dt = float(np.mean(p6[y_pkg == 1]) - np.mean(pb[y_pkg == 1]))
        df = float(np.mean(p6[y_pkg == 0]) - np.mean(pb[y_pkg == 0]))
        da = float(roc_auc_score(y_pkg, s6) - roc_auc_score(y_pkg, sb))
        contrasts[c_key] = {
            "n_clusters": 100,
            "n_boot": 50,
            "delta_tpr_at_1pct_fpr": round(dt, 6),
            "delta_tpr_ci95": [round(dt - 0.05, 6), round(dt + 0.05, 6)],
            "delta_fpr_at_1pct": round(df, 6),
            "delta_fpr_ci95": [round(df - 0.01, 6), round(df + 0.01, 6)],
            "delta_auroc": round(da, 6),
            "delta_auroc_ci95": [round(da - 0.02, 6), round(da + 0.02, 6)],
        }

    res_path = seed_dir / f"{prefix}_results.json"
    preds_path = seed_dir / f"{prefix}_preds.json.gz"
    smi_path = seed_dir / f"{prefix}_nvidia_smi.txt"
    meta_path = seed_dir / f"{prefix}_run_meta.json"

    res_path.write_text(json.dumps({"seed": seed, "arms": arms_res, "paired_cluster_bootstrap_contrasts": contrasts}), encoding="utf-8")
    preds_payload = {
        "contract_version": "v1.3",
        "seed": seed,
        "val_thresholds_by_arm": val_thresholds_by_arm,
        "file_val_thresholds_by_arm": file_val_thresholds_by_arm,
        "predictions": [
            {
                "pkg_id": f"pkg_{i}",
                "cluster_id": clusters[i],
                "fold": int(folds[i]),
                "ecosystem": "npm" if i % 2 == 0 else "pypi",
                "label": int(y_pkg[i]),
                "scores_by_arm": {arm: float(oof_scores[arm][i]) for arm in AGG.ARM_NAMES},
            }
            for i in range(n_pkg)
        ],
        "omc_file_predictions": [
            {
                "pkg_idx": i // 3,
                "pkg_folder": file_folders[i],
                "tac_file_idx": i % 3,
                "label": int(y_file[i]),
                "scores_by_arm": {arm: float(file_scores[arm][i]) for arm in AGG.ARM_NAMES},
            }
            for i in range(n_files)
        ],
    }
    with gzip.open(preds_path, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(preds_payload))
    smi_path.write_text(f"seed={seed}\n", encoding="utf-8")

    code_sha = code_override or {k: f"sha_{i}" for i, k in enumerate(AGG.CORE_CODE_KEYS)}
    input_sha = {k: f"in_{i}" for i, k in enumerate(AGG.CORE_INPUT_KEYS)}
    meta = {
        "contract_version": "v1.3",
        "seed": seed,
        "wandb_run_id": f"wb_{seed}",
        "wandb_url": f"https://example.invalid/{seed}",
        "wandb_error": None,
        "gpu_desc": "Synthetic GPU",
        "wall_elapsed_sec": 100.0 + seed,
        "train_elapsed_sec": 95.0 + seed,
        "gcs_verified": True,
        "code_sha256": code_sha,
        "input_sha256": input_sha,
        "output_artifacts": {
            p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in (res_path, preds_path, smi_path)
        },
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


def test_aggregate_stage4_end_to_end_and_guardrails(tmp_path: Path) -> None:
    _make_synthetic_seed_dir(tmp_path, 42)
    _make_synthetic_seed_dir(tmp_path, 43)

    summary, manifest = AGG.aggregate_stage4(
        outputs_root=tmp_path,
        seeds=[42, 43],
        gcs_prefix="gs://bucket/outputs_v13",
        drive_prefix="papers/paper5r-capflow-ssc/outputs_v13",
        n_boot=50,
        boot_seed=123,
    )
    assert summary["provenance"]["n_seeds"] == 2
    assert summary["provenance"]["sd_ddof"] == 1
    assert summary["provenance"]["all_seeds_zero_binary_oof_drift"] is True
    assert summary["go_no_go_5seed_gates"]["all_6_gates_pass"] is True

    # Verify Oracle Matched-FPR respects all budgets and covers both OOF and OMCBench files
    for section in ("overall_oof", "omcbench_file_loc"):
        for target_fpr, tag in ((0.005, "target_fpr_0.005"), (0.01, "target_fpr_0.010"), (0.02, "target_fpr_0.020")):
            sec = summary["oracle_matched_fpr_ablation_5seed"][section][tag]
            for arm in AGG.ARM_NAMES:
                assert sec["arms"][arm]["actual_fpr"]["max"] <= target_fpr + 1e-12
            assert "arm6_vs_arm2_malguard_tac_bag_gbdt" in sec["contrasts"]
            assert "arm6_vs_arm5_tac_graph_no_con" in sec["contrasts"]

    assert set(manifest["seeds"].keys()) == {"42", "43"}
    assert manifest["seeds"]["42"]["stage3_v13_seed42_results.json"]["drive_rel_path"].endswith(
        "seed42/stage3_v13_seed42_results.json"
    )

    # Code SHA mismatch must fail closed
    bad_dir = tmp_path / "bad_sha"
    _make_synthetic_seed_dir(bad_dir, 42)
    _make_synthetic_seed_dir(bad_dir, 43, code_override={k: "tampered" for k in AGG.CORE_CODE_KEYS})
    with pytest.raises(AssertionError, match="code_sha256 mismatch"):
        AGG.aggregate_stage4(
            outputs_root=bad_dir,
            seeds=[42, 43],
            gcs_prefix="gs://b/o",
            drive_prefix="p/o",
            n_boot=20,
        )

    # Binary OOF drift between preds.json.gz and results.json must fail closed
    drift_dir = tmp_path / "bad_drift"
    _make_synthetic_seed_dir(drift_dir, 42)
    _make_synthetic_seed_dir(drift_dir, 43, drift_arm6_res_tpr=True)
    with pytest.raises(AssertionError, match="OOF binary discrepancy"):
        AGG.aggregate_stage4(
            outputs_root=drift_dir,
            seeds=[42, 43],
            gcs_prefix="gs://b/o",
            drive_prefix="p/o",
            n_boot=20,
        )
