#!/usr/bin/env python3
"""Zero-ULP manuscript, citation, highlight, and immutability verifier for Paper 5R (`CapFlow-SSC v1.3`).

Audits `manuscript/{CAPFLOW_SSC_PAPER.tex,references.bib,highlights.txt}` against the frozen Stage 4
5-seed summary (`results/stage4_v13_5seed_summary.json`) and split-lock summary
(`results/capflow_v13_split_lock_summary.json`), asserting:
  1. Zero SHA-256 drift across all 7 frozen `v1.3` source/config/design files.
  2. Exact 0-ULP numeric presence across all Table 1-4 cells and abstract/headline claims.
  3. 100% 1-to-1 BibTeX citation parity (0 missing citations, 0 uncited entries, visible `howpublished` on `@misc`).
  4. Elsevier Highlights compliance (4-5 bullets, every bullet body <= 85 characters).
  5. Zero unresolved placeholders (`\\todo`, `FIXME`, `TBD`) or prose em-dashes.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

FROZEN_V13_SHA256: dict[str, str] = {
    "src/capflow_ssc/__init__.py": "ad3f9ec218c3c127e677e305f40c2412e984e62f2b3045b1667aaf3df459ce4f",
    "src/capflow_ssc/tac_graph.py": "ca53917236536a444dcc25e51fa6ee7739c6f7231d6154bb28fd610736edac85",
    "src/capflow_ssc/models.py": "34414f11fbbfa1318771b6a3c04b9461a969b331c210c4096fbc94bea6b1963a",
    "scripts/freeze_capflow_corpus.py": "12d631867da586b816c6a5d714a010f408a4c9ed8dcb3a7efc0dddd095a3ebd7",
    "scripts/train_capflow_pilot.py": "bdcd0888fb6c81e849601297f0cfddb063cb7f4aae0dda291b38aa549c03d1d9",
    "configs/pilot_split_lock.json": "4b51e539e92ffde88f28eda7697e7076a04a314630e70021b29db82432dc76de",
    "planning/PILOT_DESIGN.md": "5bb8684a596563011dabaa4cc239819800d99117f6d2aba8a01047895f0092ca",
}

ARM_KEYS: tuple[str, ...] = (
    "arm1_shortcut_only_tabular",
    "arm2_malguard_tac_bag_gbdt",
    "arm3_cerebro_scrubbed",
    "arm4_molot_m3_matched",
    "arm5_tac_graph_no_con",
    "arm6_capflow_ssc_full",
)

EVASION_KEYS: tuple[str, ...] = (
    "ev_pkg_json_bash_hook",
    "ev_pypi_setup_hook",
    "ev_cross_file_split",
    "ev_decode_dyn_eval",
    "ev_obf_high_entropy_hex",
    "ev_env_cred_exfil",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_tex_wrappers(tex: str) -> str:
    """Normalize `\\textbf{...}` around numeric cells while keeping exact digits."""
    out = tex
    for _ in range(3):
        out = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", out)
    return out


def audit_manuscript(project_root: Path | None = None) -> dict[str, Any]:
    """Run full 0-ULP manuscript audit and raise AssertionError on any mismatch."""
    root = project_root or Path(__file__).resolve().parents[1]
    tex_path = root / "manuscript/CAPFLOW_SSC_PAPER.tex"
    bib_path = root / "manuscript/references.bib"
    hl_path = root / "manuscript/highlights.txt"
    s4_path = root / "results/stage4_v13_5seed_summary.json"
    sl_path = root / "results/capflow_v13_split_lock_summary.json"

    for rel, expected_sha in FROZEN_V13_SHA256.items():
        actual_sha = _sha256(root / rel)
        assert actual_sha == expected_sha, f"Frozen v1.3 file modified: {rel} ({actual_sha} != {expected_sha})"

    tex_raw = tex_path.read_text(encoding="utf-8")
    tex_norm = _strip_tex_wrappers(tex_raw)
    bib_raw = bib_path.read_text(encoding="utf-8")
    hl_raw = hl_path.read_text(encoding="utf-8")
    s4 = json.loads(s4_path.read_text(encoding="utf-8"))
    sl = json.loads(sl_path.read_text(encoding="utf-8"))

    # 1. Highlights audit (4-5 bullets, each <= 85 chars excluding '- ')
    bullets = [ln.strip() for ln in hl_raw.splitlines() if ln.strip()]
    assert 4 <= len(bullets) <= 5, f"Expected 4-5 Elsevier highlights, got {len(bullets)}"
    bullet_lengths: list[int] = []
    for b in bullets:
        assert b.startswith("- "), f"Highlight must start with '- ': {b}"
        body = b[2:].strip()
        bullet_lengths.append(len(body))
        assert len(body) <= 85, f"Highlight exceeds 85 chars ({len(body)}): {body}"

    # 2. BibTeX coverage & @misc howpublished audit
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex_raw):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cited_keys.add(ks)
    bib_entries = re.findall(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib_raw)
    bib_keys = [k for _, k in bib_entries]
    assert len(bib_keys) == len(set(bib_keys)), f"Duplicate BibTeX keys found: {bib_keys}"
    bib_key_set = set(bib_keys)
    missing_cites = sorted(cited_keys - bib_key_set)
    unused_bibs = sorted(bib_key_set - cited_keys)
    assert not missing_cites, f"Cited keys missing from references.bib: {missing_cites}"
    assert not unused_bibs, f"Unused entries in references.bib: {unused_bibs}"

    for m_misc in re.finditer(r"@misc\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib_raw, re.DOTALL):
        m_key, m_body = m_misc.group(1), m_misc.group(2)
        assert "howpublished" in m_body, f"@misc entry {m_key} missing visible howpublished field"

    # 3. Placeholder & prose hygiene
    for bad_tok in (r"\todo", "FIXME", "TBD", "XXX"):
        assert bad_tok not in tex_raw, f"Unresolved marker {bad_tok} in manuscript"
    for idx, line in enumerate(tex_raw.splitlines(), start=1):
        stripped = line.strip()
        if "&" in stripped or stripped.startswith("%"):
            continue
        assert "---" not in stripped, f"Prose em-dash '---' found on line {idx}: {stripped}"

    # 4. Zero-ULP verification of all Table 1-4 cells & horizontal/vertical row-balance against frozen JSON
    checked_cells = 0
    rp = sl["raw_and_purge_counts"]
    ben_stubs = sum(v for k, v in rp["empty_stubs_dropped_by_source"].items() if k.startswith("benign_"))
    mal_stubs = sum(v for k, v in rp["empty_stubs_dropped_by_source"].items() if not k.startswith("benign_"))
    mal_zero_ev = sum(rp["zero_evidence_mal_stubs_dropped_by_source"].values())
    mal_pure_empty = mal_stubs - mal_zero_ev
    tot_stubs = ben_stubs + mal_stubs
    ben_purged = sum(v for k, v in rp["omcbench_purged_by_source"].items() if k.startswith("benign_"))
    mal_purged = sum(v for k, v in rp["omcbench_purged_by_source"].items() if not k.startswith("benign_"))
    tot_purged = rp["omcbench_purged_by_key"]["total_unique_purged"]
    ben_cap = rp["cluster_cap_dropped_by_label"]["ben"]
    mal_cap = rp["cluster_cap_dropped_by_label"]["mal"]
    tot_cap = ben_cap + mal_cap
    ben_final = sl["clean_corpus_stats"]["by_ecosystem_label"]["npm_0"] + sl["clean_corpus_stats"]["by_ecosystem_label"]["pypi_0"]
    mal_final = sl["clean_corpus_stats"]["by_ecosystem_label"]["npm_1"] + sl["clean_corpus_stats"]["by_ecosystem_label"]["pypi_1"]
    tot_final = rp["clean_internal_total"]
    ben_raw = ben_final + ben_stubs + ben_purged + ben_cap
    mal_raw = mal_final + mal_stubs + mal_purged + mal_cap
    tot_raw = rp["raw_internal_parsed"]

    assert ben_raw - ben_stubs - ben_purged - ben_cap == ben_final
    assert mal_raw - mal_stubs - mal_purged - mal_cap == mal_final
    assert tot_raw - tot_stubs - tot_purged - tot_cap == tot_final
    assert ben_raw + mal_raw == tot_raw
    assert ben_stubs + mal_stubs == tot_stubs
    assert ben_purged + mal_purged == tot_purged
    assert ben_final + mal_final == tot_final
    assert mal_pure_empty + mal_zero_ev == mal_stubs

    # Parse actual Table 1 rows from CAPFLOW_SSC_PAPER.tex and enforce leading-integer horizontal & vertical balance
    tab1_match = re.search(r"\\label\{tab:corpus\}.*?\\midrule(.*?)\\midrule", tex_norm, re.DOTALL)
    assert tab1_match is not None, "Table 1 (tab:corpus) top block not found"
    tab1_rows = [ln.strip() for ln in tab1_match.group(1).strip().splitlines() if "&" in ln]
    assert len(tab1_rows) == 3, f"Expected 3 internal corpus rows in Table 1, got {len(tab1_rows)}"
    parsed_tab1: list[list[int]] = []
    for row_s in tab1_rows:
        cols = [c.strip() for c in row_s.rstrip("\\").split("&")]
        nums: list[int] = []
        for col in cols[1:6]:
            m_num = re.search(r"\$([0-9]+(?:\{,\}[0-9]+)*)\$", col)
            assert m_num is not None, f"Missing leading integer in Table 1 cell: {col}"
            nums.append(int(m_num.group(1).replace("{,}", "")))
        assert nums[0] - nums[1] - nums[2] - nums[3] == nums[4], f"Table 1 horizontal balance failed: {nums}"
        parsed_tab1.append(nums)
    assert parsed_tab1[0] == [ben_raw, ben_stubs, ben_purged, ben_cap, ben_final]
    assert parsed_tab1[1] == [mal_raw, mal_stubs, mal_purged, mal_cap, mal_final]
    assert parsed_tab1[2] == [tot_raw, tot_stubs, tot_purged, tot_cap, tot_final]
    for col_i in range(5):
        assert parsed_tab1[0][col_i] + parsed_tab1[1][col_i] == parsed_tab1[2][col_i]
    checked_cells += 15

    stub_pct_str = f"{rp['empty_stub_rate'] * 100:.2f}\\%"
    expected_counts = [
        f"${mal_stubs}$ (${mal_pure_empty}$ empty, ${mal_zero_ev}$ 0-evid.)",
        f"${tot_stubs}$ (${stub_pct_str}$)",
        f"{sl['clean_corpus_stats']['malicious_clusters_total'] + sl['clean_corpus_stats']['benign_clusters_total']:,}".replace(
            ",", "{,}"
        ),
        f"{sl['clean_corpus_stats']['benign_val_files_count']:,}".replace(",", "{,}"),
    ]
    for tok in expected_counts:
        assert tok in tex_norm, f"Corpus count {tok} missing from manuscript"
        checked_cells += 1
    for stale_tok in ("$258$", "1.73\\%"):
        assert stale_tok not in tex_raw, f"Stale double-counted stub token {stale_tok} still in manuscript"

    html_path = root / "index.html"
    if html_path.exists():
        html_raw = html_path.read_text(encoding="utf-8")
        assert "112 包（93 空壳 + 19 零证据）" in html_raw, "index.html missing M-1 stub fix"
        assert "239 包（1.60%）" in html_raw, "index.html missing 239 (1.60%) total stub fix"
        assert "GELU(LN(W<sub>p</sub>" in html_raw and "LN(GELU(W<sub>p</sub>" not in html_raw, (
            "index.html Eq. (3) LN/GELU order mismatch"
        )

    arms = s4["val_locked_1pct_fpr_5seed"]
    for ak in ARM_KEYS:
        a = arms[ak]
        o = a["overall_oof"]
        cm = a["cluster_macro_oof"]
        hb = a["hard_benign_fpr"]
        mat = a["size_file_matched_stratum"]
        mic = a["micro_sub3kb_le2files_stratum"]
        bash = a["pkg_json_only_bash_hook_recall"]
        omc_p = a["omcbench_pkg"]
        omc_f = a["omcbench_file_loc"]
        n2p = a["cross_eco_npm_to_pypi"]
        p2n = a["cross_eco_pypi_to_npm"]

        expected_strs = [
            f"{o['auroc']['mean']:.4f} ({o['auroc']['sd']:.4f})",
            f"{o['pr_auc']['mean']:.4f} ({o['pr_auc']['sd']:.4f})",
            f"{o['tpr_at_val_1pct_fpr']['mean']*100:.2f} ({o['tpr_at_val_1pct_fpr']['sd']*100:.2f})",
            f"{o['actual_fpr']['mean']*100:.2f} ({o['actual_fpr']['sd']*100:.2f})",
            f"{hb['mean']*100:.2f} ({hb['sd']*100:.2f})",
            f"{cm['tpr_at_val_1pct_fpr']['mean']*100:.2f} ({cm['tpr_at_val_1pct_fpr']['sd']*100:.2f})",
            f"{mat['tpr_at_val_1pct_fpr']['mean']*100:.2f} ({mat['tpr_at_val_1pct_fpr']['sd']*100:.2f})",
            f"{mic['tpr_at_val_1pct_fpr']['mean']*100:.2f} ({mic['tpr_at_val_1pct_fpr']['sd']*100:.2f})",
            f"{bash['mean']*100:.2f} ({bash['sd']*100:.2f})",
            f"{omc_p['auroc']['mean']:.4f} ({omc_p['auroc']['sd']:.4f})",
            f"{omc_p['tpr_at_val_1pct_fpr']['mean']*100:.2f} ({omc_p['tpr_at_val_1pct_fpr']['sd']*100:.2f}) ({omc_p['actual_fpr']['mean']*100:.2f})",
            f"{omc_f['auroc']['mean']:.4f} ({omc_f['auroc']['sd']:.4f})",
            f"{omc_f['tpr_at_val_1pct_fpr']['mean']*100:.2f} ({omc_f['tpr_at_val_1pct_fpr']['sd']*100:.2f}) ({omc_f['actual_fpr']['mean']*100:.2f})",
            f"{omc_f['top1_mal_file_loc_acc']['mean']*100:.2f} ({omc_f['top1_mal_file_loc_acc']['sd']*100:.2f})",
            f"{n2p['auroc']['mean']:.4f} ({n2p['auroc']['sd']:.4f}) / {n2p['pr_auc']['mean']:.4f} ({n2p['pr_auc']['sd']:.4f}) ({n2p['actual_fpr']['mean']*100:.2f})",
            f"{p2n['auroc']['mean']:.4f} ({p2n['auroc']['sd']:.4f}) / {p2n['pr_auc']['mean']:.4f} ({p2n['pr_auc']['sd']:.4f}) ({p2n['actual_fpr']['mean']*100:.2f})",
        ]
        for ek in EVASION_KEYS:
            ev = a["evasion_subtypes"][ek]["recall_at_1pct_fpr"]
            expected_strs.append(f"{ev['mean']*100:.2f} ({ev['sd']*100:.2f})")

        for dom in ("overall_oof", "omcbench_file_loc"):
            for bud in ("target_fpr_0.005", "target_fpr_0.010", "target_fpr_0.020"):
                av = s4["oracle_matched_fpr_ablation_5seed"][dom][bud]["arms"][ak]
                expected_strs.append(
                    f"{av['tpr']['mean']*100:.2f} ({av['tpr']['sd']*100:.2f}) [{av['actual_fpr']['mean']*100:.2f}]"
                )

        for s in expected_strs:
            assert s in tex_norm, f"0-ULP mismatch for {ak}: expected '{s}' in CAPFLOW_SSC_PAPER.tex"
            checked_cells += 1

    # Paired bootstrap contrasts
    for ck, cv in s4["paired_cluster_bootstrap_contrasts_5seed"].items():
        p = cv["pooled_5seed_cluster_bootstrap"]
        dt = cv["delta_tpr_at_1pct_fpr"]
        s_dt = f"${dt['mean']*100:+.2f} \\pm {dt['sd']*100:.2f}$"
        s_ci = f"$[{p['delta_tpr_ci95'][0]*100:+.2f},\\, {p['delta_tpr_ci95'][1]*100:+.2f}]$ ({cv['n_seeds_tpr_ci95_gt_0']}/5)"
        assert s_dt in tex_norm, f"Contrast {ck} missing {s_dt}"
        assert s_ci in tex_norm, f"Contrast {ck} missing {s_ci}"
        checked_cells += 2

    # Oracle contrasts
    for dom in ("overall_oof", "omcbench_file_loc"):
        for bud in ("target_fpr_0.005", "target_fpr_0.010", "target_fpr_0.020"):
            for ck, cv in s4["oracle_matched_fpr_ablation_5seed"][dom][bud]["contrasts"].items():
                p = cv["pooled_5seed_cluster_bootstrap"]
                s_oc = f"${cv['delta_tpr']['mean']*100:+.2f}$ $[{p['delta_tpr_ci95'][0]*100:+.2f}, {p['delta_tpr_ci95'][1]*100:+.2f}]$"
                assert s_oc in tex_norm, f"Oracle contrast {dom}/{bud}/{ck} missing {s_oc}"
                checked_cells += 1

    return {
        "status": "PASS",
        "frozen_v13_files_verified": len(FROZEN_V13_SHA256),
        "numeric_cells_verified_0_ulp": checked_cells,
        "citations_verified_1to1": len(bib_key_set),
        "highlight_bullet_lengths": bullet_lengths,
    }


def main() -> int:
    res = audit_manuscript()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
