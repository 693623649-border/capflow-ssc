#!/usr/bin/env python3
"""Publication-grade figure generator for Paper 5R (`CapFlow-SSC v1.3`) from frozen 5-seed summary.

Strictly reads `results/stage4_v13_5seed_summary.json` (`sha256=f22042d3...`) with zero hardcoded
experimental numbers and emits three multi-panel vector PDF + 300-DPI PNG figures under
`figures/final/` following `scientific-figure-making` house conventions (`G-P5R-S5-1..4`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

ARM_ORDER: tuple[str, ...] = (
    "arm1_shortcut_only_tabular",
    "arm4_molot_m3_matched",
    "arm3_cerebro_scrubbed",
    "arm2_malguard_tac_bag_gbdt",
    "arm5_tac_graph_no_con",
    "arm6_capflow_ssc_full",
)

ARM_LABELS: dict[str, str] = {
    "arm1_shortcut_only_tabular": "Arm-1: Shortcut Tabular",
    "arm4_molot_m3_matched": "Arm-4: MOLOT-M3 (MIL)",
    "arm3_cerebro_scrubbed": "Arm-3: Cerebro (Scrubbed)",
    "arm2_malguard_tac_bag_gbdt": "Arm-2: MalGuard 39d GBDT",
    "arm5_tac_graph_no_con": "Arm-5: TAC-Graph (w/o SupCon)",
    "arm6_capflow_ssc_full": "Arm-6: CapFlow-SSC (Full)",
}

ARM_SHORT: dict[str, str] = {
    "arm1_shortcut_only_tabular": "Arm-1\nShortcut",
    "arm4_molot_m3_matched": "Arm-4\nMOLOT",
    "arm3_cerebro_scrubbed": "Arm-3\nCerebro",
    "arm2_malguard_tac_bag_gbdt": "Arm-2\nMalGuard",
    "arm5_tac_graph_no_con": "Arm-5\nw/o Con",
    "arm6_capflow_ssc_full": "Arm-6\nCapFlow",
}

ARM_COLORS: dict[str, str] = {
    "arm1_shortcut_only_tabular": "#94A3B8",
    "arm4_molot_m3_matched": "#C85A53",
    "arm3_cerebro_scrubbed": "#9A4D8E",
    "arm2_malguard_tac_bag_gbdt": "#3C939B",
    "arm5_tac_graph_no_con": "#4B86C8",
    "arm6_capflow_ssc_full": "#0F4D92",
}

EVASION_KEYS: tuple[tuple[str, str], ...] = (
    ("ev_pkg_json_bash_hook", "pkg.json\nBash Hook\n(n=1,647)"),
    ("ev_pypi_setup_hook", "PyPI\nsetup.py\n(n=452)"),
    ("ev_cross_file_split", "Cross-File\nPayload Split\n(n=1,160)"),
    ("ev_decode_dyn_eval", "Decode ->\nDynEval\n(n=1,145)"),
    ("ev_obf_high_entropy_hex", "High-Entropy\n/ Hex Obf\n(n=1,783)"),
    ("ev_env_cred_exfil", "Env / Cred\nExfiltration\n(n=1,387)"),
)


def apply_publication_style(font_size: int = 10) -> None:
    """Apply `scientific-figure-making` house typography and vector export defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": font_size,
            "axes.titlesize": font_size + 1,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size,
            "axes.linewidth": 1.15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "legend.frameon": False,
            "legend.fontsize": font_size - 1.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, out_stem: Path, formats: list[str]) -> list[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        p = out_stem.with_suffix(f".{fmt}")
        fig.savefig(p, format=fmt, dpi=300, bbox_inches="tight", pad_inches=0.07)
        saved.append(p)
    plt.close(fig)
    return saved


def plot_fig1_six_arm_detection_and_strata(
    summary: dict[str, Any], out_dir: Path, formats: list[str]
) -> list[Path]:
    """Fig 1: (a) 6-arm TPR@Val-1%FPR across OOF & anti-shortcut strata; (b) FPR safety; (c) Bootstrap CIs."""
    apply_publication_style(font_size=10)
    val_d = summary["val_locked_1pct_fpr_5seed"]
    con_d = summary["paired_cluster_bootstrap_contrasts_5seed"]

    fig = plt.figure(figsize=(14.0, 5.4))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.46, 1.0], height_ratios=[1.05, 1.0], wspace=0.38, hspace=0.46)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel (a): Grouped bars across 4 package cohorts
    cohorts = [
        ("overall_oof", "Overall OOF\n(8,464 pkgs)"),
        ("cluster_macro_oof", "Cluster-Macro\n(5,477 clusters)"),
        ("size_file_matched_stratum", "Size/File-Matched\n(3,688 pkgs)"),
        ("micro_sub3kb_le2files_stratum", "Micro <3KB, <=2F\n(1,953 pkgs)"),
    ]
    x = np.arange(len(cohorts), dtype=np.float64)
    n_arms = len(ARM_ORDER)
    width = 0.132
    offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * width

    for idx, arm in enumerate(ARM_ORDER):
        means = [100.0 * float(val_d[arm][ck]["tpr_at_val_1pct_fpr"]["mean"]) for ck, _ in cohorts]
        sds = [100.0 * float(val_d[arm][ck]["tpr_at_val_1pct_fpr"]["sd"]) for ck, _ in cohorts]
        bars = ax_a.bar(
            x + offsets[idx],
            means,
            width=width * 0.93,
            yerr=sds,
            capsize=2.2,
            color=ARM_COLORS[arm],
            edgecolor="#1E293B" if arm == "arm6_capflow_ssc_full" else "none",
            linewidth=0.9 if arm == "arm6_capflow_ssc_full" else 0.0,
            error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"},
            label=ARM_LABELS[arm],
            zorder=3,
        )
        if arm in ("arm2_malguard_tac_bag_gbdt", "arm6_capflow_ssc_full"):
            for b_rect, m_val, sd_val in zip(bars, means, sds, strict=True):
                y_top = m_val + sd_val + (1.3 if arm == "arm6_capflow_ssc_full" else 0.9)
                ax_a.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    y_top,
                    f"{m_val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if arm == "arm6_capflow_ssc_full" else "normal",
                    color="#0F172A" if arm == "arm6_capflow_ssc_full" else "#1F6E75",
                )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in cohorts], fontsize=9.2)
    ax_a.set_ylabel("Malicious Recall / TPR @ Val-Locked 1% FPR (%)")
    ax_a.set_ylim(0.0, 93.0)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45, zorder=0)
    ax_a.set_title("(a) Five-Seed Cluster-Disjoint Recall & Anti-Shortcut Strata", loc="left", pad=8)
    ax_a.legend(ncol=2, loc="upper left", frameon=False, columnspacing=1.0, handletextpad=0.5)

    # Panel (b): Overall OOF Actual FPR vs Hard-Benign Capability-Hook FPR
    xb = np.arange(len(ARM_ORDER), dtype=np.float64)
    bw = 0.35
    oof_fpr = [100.0 * float(val_d[a]["overall_oof"]["actual_fpr"]["mean"]) for a in ARM_ORDER]
    oof_fpr_sd = [100.0 * float(val_d[a]["overall_oof"]["actual_fpr"]["sd"]) for a in ARM_ORDER]
    hb_fpr = [100.0 * float(val_d[a]["hard_benign_fpr"]["mean"]) for a in ARM_ORDER]
    hb_fpr_sd = [100.0 * float(val_d[a]["hard_benign_fpr"]["sd"]) for a in ARM_ORDER]

    ax_b.bar(
        xb - bw / 2.0,
        oof_fpr,
        width=bw,
        yerr=oof_fpr_sd,
        capsize=2.2,
        color="#CBD5E1",
        edgecolor="#475569",
        linewidth=0.7,
        error_kw={"elinewidth": 0.85, "ecolor": "#334155"},
        label="Overall OOF FPR (5,657 benign)",
        zorder=3,
    )
    hb_bars = ax_b.bar(
        xb + bw / 2.0,
        hb_fpr,
        width=bw,
        yerr=hb_fpr_sd,
        capsize=2.2,
        color=[ARM_COLORS[a] for a in ARM_ORDER],
        edgecolor="#1E293B",
        linewidth=0.7,
        error_kw={"elinewidth": 0.85, "ecolor": "#1E293B"},
        label="Hard-Benign Hook FPR (4,304 pkgs)",
        zorder=3,
    )
    for b_rect, m_val, sd_val in zip(hb_bars, hb_fpr, hb_fpr_sd, strict=True):
        ax_b.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            m_val + sd_val + 0.06,
            f"{m_val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#0F172A",
        )
    ax_b.axhline(1.0, color="#B91C1C", linestyle="--", linewidth=1.0, zorder=2, label="1.0% Val Target")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([ARM_SHORT[a] for a in ARM_ORDER], fontsize=7.9)
    ax_b.set_ylabel("False Positive Rate (%)")
    ax_b.set_ylim(0.0, 3.10)
    ax_b.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45, zorder=0)
    ax_b.set_title("(b) Benign & Hard-Benign Hook FPR (G3 Parity)", loc="left", pad=6)
    ax_b.legend(loc="upper right", fontsize=7.5, ncol=1)

    # Panel (c): Forest plot of Pooled 5-Seed Cluster-Bootstrap 95% CI for Arm-6 minus Baselines
    contrast_specs = [
        ("arm6_vs_arm5_tac_graph_no_con", "vs Arm-5 (w/o Con)"),
        ("arm6_vs_arm2_malguard_tac_bag_gbdt", "vs Arm-2 (MalGuard)"),
        ("arm6_vs_arm3_cerebro_scrubbed", "vs Arm-3 (Cerebro)"),
        ("arm6_vs_arm1_shortcut_only_tabular", "vs Arm-1 (Shortcut)"),
        ("arm6_vs_arm4_molot_m3_matched", "vs Arm-4 (MOLOT-M3)"),
    ]
    yc = np.arange(len(contrast_specs), dtype=np.float64)
    ax_c.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)
    for idx, (ck, clabel) in enumerate(contrast_specs):
        pooled = con_d[ck]["pooled_5seed_cluster_bootstrap"]
        pt = 100.0 * float(pooled["delta_tpr"])
        lo = 100.0 * float(pooled["delta_tpr_ci95"][0])
        hi = 100.0 * float(pooled["delta_tpr_ci95"][1])
        sig = lo > 0.0
        col = "#0F4D92" if sig else "#64748B"
        ax_c.errorbar(
            pt,
            yc[idx],
            xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.6,
            capsize=3.2,
            markersize=5.5,
            zorder=3,
        )
        text_x = min(hi + 0.9, 45.2) if pt < 30 else pt - 1.2
        ha = "left" if pt < 30 else "right"
        y_off = 0.22 if pt >= 30 else 0.0
        ax_c.text(
            text_x,
            yc[idx] + y_off,
            f"{pt:+.2f} pp [{lo:+.2f}, {hi:+.2f}]",
            va="center",
            ha=ha,
            fontsize=7.6,
            fontweight="bold" if sig else "normal",
            color=col,
        )

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for _, lbl in contrast_specs], fontsize=8.3)
    ax_c.set_xlabel("Pooled 5-Seed OOF Delta TPR @ Val-1% FPR (percentage points, 95% CI)")
    ax_c.set_xlim(-4.0, 48.0)
    ax_c.set_ylim(-0.55, len(contrast_specs) - 0.35)
    ax_c.grid(axis="x", linestyle="--", linewidth=0.55, alpha=0.45, zorder=0)
    ax_c.set_title("(c) Paired Cluster-Bootstrap Effect Sizes (5,477 Clusters)", loc="left", pad=6)

    return _save_fig(fig, out_dir / "fig1_six_arm_detection_and_strata", formats)


def plot_fig2_omcbench_and_oracle_curves(
    summary: dict[str, Any], out_dir: Path, formats: list[str]
) -> list[Path]:
    """Fig 2: (a) Zero-overlap OMCBench pkg/file localization; (b) OOF Oracle curve; (c) File Oracle curve."""
    apply_publication_style(font_size=10)
    val_d = summary["val_locked_1pct_fpr_5seed"]
    ora_d = summary["oracle_matched_fpr_ablation_5seed"]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.4, 4.55), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})
    fig.subplots_adjust(wspace=0.33)

    # Panel (a): Zero-overlap OMCBench external generalization
    metrics_a = [
        ("omcbench_pkg", "tpr_at_val_1pct_fpr", "Pkg Recall\n@1% FPR\n(800 pkgs)"),
        ("omcbench_file_loc", "tpr_at_val_1pct_fpr", "File Recall\n@1% FPR\n(9,706 files)"),
        ("omcbench_file_loc", "top1_mal_file_loc_acc", "Multi-File\nTop-1 Acc.\n(222 pkgs)"),
    ]
    xa = np.arange(len(metrics_a), dtype=np.float64)
    width = 0.132
    offsets = (np.arange(len(ARM_ORDER)) - (len(ARM_ORDER) - 1) / 2.0) * width

    for idx, arm in enumerate(ARM_ORDER):
        means = [100.0 * float(val_d[arm][sec][mk]["mean"]) for sec, mk, _ in metrics_a]
        sds = [100.0 * float(val_d[arm][sec][mk]["sd"]) for sec, mk, _ in metrics_a]
        bars = ax_a.bar(
            xa + offsets[idx],
            means,
            width=width * 0.93,
            yerr=sds,
            capsize=2.0,
            color=ARM_COLORS[arm],
            edgecolor="#1E293B" if arm == "arm6_capflow_ssc_full" else "none",
            linewidth=0.85 if arm == "arm6_capflow_ssc_full" else 0.0,
            error_kw={"elinewidth": 0.85, "ecolor": "#1E293B"},
            label=ARM_LABELS[arm],
            zorder=3,
        )
        if arm in ("arm4_molot_m3_matched", "arm6_capflow_ssc_full"):
            for b_rect, m_val, sd_val in zip(bars, means, sds, strict=True):
                ax_a.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    m_val + sd_val + 1.0,
                    f"{m_val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold" if arm == "arm6_capflow_ssc_full" else "normal",
                    color="#0F172A" if arm == "arm6_capflow_ssc_full" else "#991B1B",
                )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, _, lbl in metrics_a], fontsize=8.8)
    ax_a.set_ylabel("Zero-Overlap OMCBench Accuracy / Recall (%)")
    ax_a.set_ylim(0.0, 104.0)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45, zorder=0)
    ax_a.set_title("(a) Zero-Overlap OMCBench Localization", loc="left", pad=8)
    ax_a.legend(loc="lower right", fontsize=7.4, framealpha=0.92, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panels (b) & (c): Oracle Matched-FPR curves (0.5%, 1.0%, 2.0%)
    fpr_tags = [("target_fpr_0.005", 0.5), ("target_fpr_0.010", 1.0), ("target_fpr_0.020", 2.0)]
    x_pos = np.arange(len(fpr_tags), dtype=np.float64)
    markers = {
        "arm1_shortcut_only_tabular": "v",
        "arm4_molot_m3_matched": "s",
        "arm3_cerebro_scrubbed": "D",
        "arm2_malguard_tac_bag_gbdt": "^",
        "arm5_tac_graph_no_con": "P",
        "arm6_capflow_ssc_full": "o",
    }

    for ax, sec_key, title, ylim in (
        (ax_b, "overall_oof", "(b) Oracle Matched-FPR (OOF 8,464 Pkgs)", (20.0, 80.0)),
        (ax_c, "omcbench_file_loc", "(c) Oracle Matched-FPR (OMCBench 9,706 Files)", (22.0, 78.0)),
    ):
        for arm in ARM_ORDER:
            means = [100.0 * float(ora_d[sec_key][tag]["arms"][arm]["tpr"]["mean"]) for tag, _ in fpr_tags]
            sds = [100.0 * float(ora_d[sec_key][tag]["arms"][arm]["tpr"]["sd"]) for tag, _ in fpr_tags]
            lw = 2.2 if arm == "arm6_capflow_ssc_full" else (1.7 if arm in ("arm5_tac_graph_no_con", "arm2_malguard_tac_bag_gbdt") else 1.35)
            ls = "--" if arm == "arm5_tac_graph_no_con" else "-"
            ax.errorbar(
                x_pos,
                means,
                yerr=sds,
                marker=markers[arm],
                markersize=5.6 if arm == "arm6_capflow_ssc_full" else 4.8,
                linewidth=lw,
                linestyle=ls,
                capsize=2.6,
                color=ARM_COLORS[arm],
                label=ARM_SHORT[arm].replace("\n", " "),
                zorder=4 if arm == "arm6_capflow_ssc_full" else 3,
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["0.5% FPR", "1.0% FPR", "2.0% FPR"], fontsize=8.9)
        ax.set_xlabel("Target FPR Budget (actual <= target)", fontsize=9.2)
        ax.set_ylabel("Oracle Matched-FPR Recall (%)")
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.22, 2.22)
        ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.45, zorder=0)
        ax.set_title(title, loc="left", pad=8)

    # Annotate key dual-view takeaways directly from JSON
    d_oof_2 = 100.0 * float(
        ora_d["overall_oof"]["target_fpr_0.020"]["contrasts"]["arm6_vs_arm2_malguard_tac_bag_gbdt"]["delta_tpr"]["mean"]
    )
    d_oof_1_a5 = 100.0 * float(
        ora_d["overall_oof"]["target_fpr_0.010"]["contrasts"]["arm6_vs_arm5_tac_graph_no_con"]["delta_tpr"]["mean"]
    )
    ax_b.annotate(
        f"Arm-6 vs Arm-2 @2%:\n{d_oof_2:+.2f} pp (CI > 0)\n1% vs Arm-5: {d_oof_1_a5:+.2f} pp",
        xy=(1.0, 100.0 * float(ora_d["overall_oof"]["target_fpr_0.010"]["arms"]["arm6_capflow_ssc_full"]["tpr"]["mean"])),
        xytext=(0.55, 49.0),
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9},
    )

    d_file_05_a2 = 100.0 * float(
        ora_d["omcbench_file_loc"]["target_fpr_0.005"]["contrasts"]["arm6_vs_arm2_malguard_tac_bag_gbdt"]["delta_tpr"]["mean"]
    )
    d_file_1_a4 = 100.0 * float(
        ora_d["omcbench_file_loc"]["target_fpr_0.010"]["contrasts"]["arm6_vs_arm4_molot_m3_matched"]["delta_tpr"]["mean"]
    )
    ax_c.annotate(
        f"Arm-6 vs Arm-2 @0.5%: {d_file_05_a2:+.2f} pp\nArm-6 vs Arm-4 @1.0%: {d_file_1_a4:+.2f} pp",
        xy=(0.0, 100.0 * float(ora_d["omcbench_file_loc"]["target_fpr_0.005"]["arms"]["arm6_capflow_ssc_full"]["tpr"]["mean"])),
        xytext=(0.35, 31.0),
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9},
    )

    return _save_fig(fig, out_dir / "fig2_omcbench_and_oracle_curves", formats)


def plot_fig3_evasion_and_cross_ecosystem(
    summary: dict[str, Any], out_dir: Path, formats: list[str]
) -> list[Path]:
    """Fig 3: (a) 6 deterministic evasion subtypes; (b) cross-ecosystem zero-shot ranking & hook FPR shift."""
    apply_publication_style(font_size=10)
    val_d = summary["val_locked_1pct_fpr_5seed"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.2, 4.65), gridspec_kw={"width_ratios": [1.34, 1.04]})
    fig.subplots_adjust(wspace=0.27)

    # Panel (a): 6 Evasion Subtypes
    xe = np.arange(len(EVASION_KEYS), dtype=np.float64)
    focus_arms = (
        "arm1_shortcut_only_tabular",
        "arm4_molot_m3_matched",
        "arm3_cerebro_scrubbed",
        "arm2_malguard_tac_bag_gbdt",
        "arm5_tac_graph_no_con",
        "arm6_capflow_ssc_full",
    )
    width = 0.132
    offsets = (np.arange(len(focus_arms)) - (len(focus_arms) - 1) / 2.0) * width

    for idx, arm in enumerate(focus_arms):
        means = [
            100.0 * float(val_d[arm]["evasion_subtypes"][ek]["recall_at_1pct_fpr"]["mean"])
            for ek, _ in EVASION_KEYS
        ]
        sds = [
            100.0 * float(val_d[arm]["evasion_subtypes"][ek]["recall_at_1pct_fpr"]["sd"])
            for ek, _ in EVASION_KEYS
        ]
        bars = ax_a.bar(
            xe + offsets[idx],
            means,
            width=width * 0.93,
            yerr=sds,
            capsize=1.8,
            color=ARM_COLORS[arm],
            edgecolor="#1E293B" if arm == "arm6_capflow_ssc_full" else "none",
            linewidth=0.8 if arm == "arm6_capflow_ssc_full" else 0.0,
            error_kw={"elinewidth": 0.8, "ecolor": "#1E293B"},
            label=ARM_LABELS[arm],
            zorder=3,
        )
        if arm == "arm6_capflow_ssc_full":
            for b_rect, m_val, sd_val in zip(bars, means, sds, strict=True):
                ax_a.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    m_val + sd_val + 1.0,
                    f"{m_val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#0F172A",
                )

    ax_a.set_xticks(xe)
    ax_a.set_xticklabels([lbl for _, lbl in EVASION_KEYS], fontsize=8.3)
    ax_a.set_ylabel("Malicious Subtype Recall @ Val-1% FPR (%)")
    ax_a.set_ylim(0.0, 105.0)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45, zorder=0)
    ax_a.set_title("(a) Five-Seed Recall Across Six Evasion Subtypes", loc="left", pad=8)
    ax_a.legend(ncol=2, loc="upper left", fontsize=7.5, columnspacing=0.9)

    # Panel (b): Cross-ecosystem threshold-free ranking (AUROC) & source-threshold FPR shift
    cross_arms = (
        "arm4_molot_m3_matched",
        "arm3_cerebro_scrubbed",
        "arm2_malguard_tac_bag_gbdt",
        "arm5_tac_graph_no_con",
        "arm6_capflow_ssc_full",
    )
    xc = np.arange(len(cross_arms), dtype=np.float64)
    bw = 0.185

    n2p_auc = [100.0 * float(val_d[a]["cross_eco_npm_to_pypi"]["auroc"]["mean"]) for a in cross_arms]
    n2p_auc_sd = [100.0 * float(val_d[a]["cross_eco_npm_to_pypi"]["auroc"]["sd"]) for a in cross_arms]
    p2n_auc = [100.0 * float(val_d[a]["cross_eco_pypi_to_npm"]["auroc"]["mean"]) for a in cross_arms]
    p2n_auc_sd = [100.0 * float(val_d[a]["cross_eco_pypi_to_npm"]["auroc"]["sd"]) for a in cross_arms]
    n2p_fpr = [100.0 * float(val_d[a]["cross_eco_npm_to_pypi"]["actual_fpr"]["mean"]) for a in cross_arms]
    p2n_fpr = [100.0 * float(val_d[a]["cross_eco_pypi_to_npm"]["actual_fpr"]["mean"]) for a in cross_arms]

    ax_b.bar(
        xc - 1.5 * bw,
        n2p_auc,
        width=bw,
        yerr=n2p_auc_sd,
        capsize=1.8,
        color="#0F4D92",
        alpha=0.92,
        error_kw={"elinewidth": 0.8, "ecolor": "#1E293B"},
        label="npm->PyPI AUROC (%)",
        zorder=3,
    )
    ax_b.bar(
        xc - 0.5 * bw,
        p2n_auc,
        width=bw,
        yerr=p2n_auc_sd,
        capsize=1.8,
        color="#3C939B",
        alpha=0.92,
        error_kw={"elinewidth": 0.8, "ecolor": "#1E293B"},
        label="PyPI->npm AUROC (%)",
        zorder=3,
    )
    n2p_bars = ax_b.bar(
        xc + 0.5 * bw,
        n2p_fpr,
        width=bw,
        color="#FDE68A",
        edgecolor="#B45309",
        linewidth=0.75,
        label="npm->PyPI Uncal. FPR (%)",
        zorder=3,
    )
    fpr_bars = ax_b.bar(
        xc + 1.5 * bw,
        p2n_fpr,
        width=bw,
        color="#F6CFCB",
        edgecolor="#B64342",
        linewidth=0.8,
        label="PyPI->npm Uncal. FPR (%)",
        zorder=3,
    )
    for b_rect, f_val in zip(n2p_bars, n2p_fpr, strict=True):
        ax_b.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            f_val + 1.1,
            f"{f_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color="#92400E",
        )
    for b_rect, f_val in zip(fpr_bars, p2n_fpr, strict=True):
        ax_b.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            f_val + 1.1,
            f"{f_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#991B1B",
        )

    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([ARM_SHORT[a] for a in cross_arms], fontsize=8.0)
    ax_b.set_ylabel("AUROC (%) / Uncalibrated Source-Threshold FPR (%)")
    ax_b.set_ylim(0.0, 109.0)
    ax_b.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.45, zorder=0)
    ax_b.set_title("(b) Cross-Ecosystem Ranking & Hook Base-Rate Shift", loc="left", pad=8)
    ax_b.legend(loc="upper left", fontsize=7.3, ncol=2, columnspacing=0.8)

    return _save_fig(fig, out_dir / "fig3_evasion_and_cross_ecosystem", formats)


def generate_all_figures(summary_json: Path, out_dir: Path, formats: list[str] | None = None) -> list[Path]:
    fmts = formats or ["pdf", "png"]
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    out: list[Path] = []
    out.extend(plot_fig1_six_arm_detection_and_strata(summary, out_dir, fmts))
    out.extend(plot_fig2_omcbench_and_oracle_curves(summary, out_dir, fmts))
    out.extend(plot_fig3_evasion_and_cross_ecosystem(summary, out_dir, fmts))
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate Paper 5R publication figures from frozen 5-seed summary.")
    parser.add_argument("--summary-json", type=Path, default=root / "results" / "stage4_v13_5seed_summary.json")
    parser.add_argument("--out-dir", type=Path, default=root / "figures" / "final")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()

    saved = generate_all_figures(args.summary_json, args.out_dir, list(args.formats))
    for p in saved:
        print(f"WROTE {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
