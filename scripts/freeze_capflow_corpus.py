#!/usr/bin/env python3
"""Freeze Paper 5R (`CapFlow-SSC v1.3`) external corpora into leak-free 5-fold artifacts (`0` GPU).

Safety & scientific integrity guarantees (`B-P5R-1 .. B-P5R-5` + `B-P5R-G2-1..5` + `B-P5R-S3-1..3`):
- Reads untrusted archives strictly in-memory with size/file-count/path-traversal caps (zero execution).
- Purges 100% of `OMCBench` overlap across normalized name, non-trivial file SHA-256, and Type-3 AST MinHash.
- Filters empty/takedown stubs (including `<500 B` zero-evidence malicious stubs) while keeping obfuscated clusters.
- Exports structural `node_file_idx` (`-1` hook / `0..F-1` file) and natural-distribution `benign_val_files_v13.jsonl.gz`.
- Outputs identifier-free `TACGraph`, `MOLOT-M3` sequences, and `Shortcut-Only` vectors only (zero raw code).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import posixpath
import re
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capflow_ssc.tac_graph import (
    EDGE_TYPES,
    LIFECYCLE_HOOKS,
    NODE_TYPES,
    SINK_NODE_TYPES,
    PackageSnapshot,
    TACGraph,
    build_tac_graph,
    build_tac_graph_with_file_map,
    compute_type3_ast_signature,
    extract_cerebro_scrubbed_sequence,
    extract_flat_molot_m3_sequence,
    extract_shortcut_features,
)

MAX_FILE_BYTES = 262_144
MAX_PKG_TEXT_BYTES = 2_097_152
MAX_PKG_CODE_FILES = 64
MAX_BENIGN_CAL_FILES_PER_PKG = 12
NATURAL_BENIGN_CAL_SOURCES = frozenset({"benign_npm_general", "benign_pypi"})
MIN_SHA_DEDUP_BYTES = 64
CODE_EXTS = frozenset({".js", ".mjs", ".cjs", ".ts", ".tsx", ".py", ".sh"})
META_FILENAMES = frozenset(
    {"package.json", "setup.py", "setup.cfg", "pyproject.toml", "pkg-info", "metadata"}
)
SKIP_PATH_PARTS = frozenset({"node_modules", ".git", "__pycache__", "__macosx"})
_RE_VER_SUFFIX = re.compile(r"[-@](\d+\.\d+.*)$")
_RE_OMC_DATE_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}-")
_RE_GH_OWNER = re.compile(r"github\.com[:/]([A-Za-z0-9_.-]+)/", re.IGNORECASE)
_RE_EMAIL_DOM = re.compile(r"@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def normalize_pkg_name(name: str, ecosystem: str) -> str:
    """Normalize npm or PyPI package names for cross-corpus exclusion and deduplication."""
    s = name.strip().lower()
    if "##" in s:
        s = s.replace("##", "/", 1)
    if s.startswith("@") and s.count("@") >= 2 and "/" not in s:
        idx = s.find("@", 1)
        s = f"{s[:idx]}/{s[idx + 1 :]}"
    if ecosystem == "pypi":
        s = re.sub(r"[-_.]+", "-", s).strip("-")
    return s


def pkg_name_from_archive_filename(filename: str, ecosystem: str) -> str:
    """Best-effort package name extraction from `.tgz`/`.tar.gz`/`.zip`/`.whl` filename."""
    base = posixpath.basename(filename)
    for ext in (".tar.gz", ".tgz", ".zip", ".whl"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    base = _RE_OMC_DATE_PREFIX.sub("", base)
    if base.lower().endswith(".whl") or "-py2.py3-" in base or "-py3-" in base or "-cp3" in base:
        parts = base.split("-")
        if len(parts) >= 2:
            return normalize_pkg_name(parts[0], ecosystem)
    if ecosystem == "npm":
        if base.startswith("@") and "@" in base[1:]:
            if "/" in base or "##" in base:
                m = re.match(r"^(@[^@]+)@(\d+.*)$", base)
                if m:
                    return normalize_pkg_name(m.group(1), "npm")
            else:
                # Format `@scope@name-1.2.3`
                idx = base.find("@", 1)
                rest = _RE_VER_SUFFIX.sub("", base[idx + 1 :])
                return normalize_pkg_name(f"{base[:idx]}/{rest}", "npm")
        return normalize_pkg_name(_RE_VER_SUFFIX.sub("", base), "npm")
    m = re.match(r"^(.+?)-(\d+(?:\.\d+)*.*)$", base)
    stem = m.group(1) if m else base
    return normalize_pkg_name(stem, ecosystem)


def _is_safe_member_path(raw_path: str) -> str | None:
    raw_clean = raw_path.replace("\\", "/")
    if "\x00" in raw_clean or raw_clean.startswith("/"):
        return None
    raw_parts = [p for p in raw_clean.split("/") if p not in ("", ".")]
    if not raw_parts or any(p == ".." or p.lower() in SKIP_PATH_PARTS for p in raw_parts):
        return None
    norm = posixpath.normpath("/".join(raw_parts))
    if not norm or norm == "." or norm.startswith(("/", "..")):
        return None
    return norm


def _strip_single_archive_root(rel_paths: dict[str, bytes]) -> dict[str, bytes]:
    if not rel_paths:
        return {}
    first_parts = {p.split("/", 1)[0] for p in rel_paths if "/" in p}
    if len(first_parts) == 1:
        root = next(iter(first_parts))
        if root == "package" or root.count("-") >= 1:
            stripped: dict[str, bytes] = {}
            prefix = f"{root}/"
            for k, v in rel_paths.items():
                nk = k.removeprefix(prefix) if k.startswith(prefix) else k
                stripped[nk] = v
            return stripped
    return rel_paths


def _iter_archive_files(raw_bytes: bytes, ext_hint: str) -> tuple[dict[str, bytes], str | None]:
    raw_map: dict[str, bytes] = {}
    err: str | None = None
    lower = ext_hint.lower()
    total_text = 0

    def _wanted(norm_path: str, size: int) -> bool:
        if size <= 0 or size > MAX_FILE_BYTES:
            return False
        base = posixpath.basename(norm_path).lower()
        suf = posixpath.splitext(base)[1]
        if base in META_FILENAMES or suf in CODE_EXTS:
            return not base.endswith(".min.map")
        return False

    try:
        if lower.endswith((".zip", ".whl")):
            with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
                for zi in zf.infolist():
                    if zi.is_dir() or (zi.flag_bits & 0x1):
                        continue
                    norm = _is_safe_member_path(zi.filename)
                    if not norm or not _wanted(norm, zi.file_size):
                        continue
                    data = zf.read(zi.filename)[:MAX_FILE_BYTES]
                    raw_map[norm] = data
                    total_text += len(data)
                    if total_text >= MAX_PKG_TEXT_BYTES or len(raw_map) >= MAX_PKG_CODE_FILES * 2:
                        break
        else:
            with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    norm = _is_safe_member_path(m.name)
                    if not norm or not _wanted(norm, m.size):
                        continue
                    fh = tf.extractfile(m)
                    if fh is None:
                        continue
                    data = fh.read(MAX_FILE_BYTES)
                    raw_map[norm] = data
                    total_text += len(data)
                    if total_text >= MAX_PKG_TEXT_BYTES or len(raw_map) >= MAX_PKG_CODE_FILES * 2:
                        break
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, OSError, ValueError) as exc:
        err = f"archive_parse_error:{type(exc).__name__}"

    return raw_map, err


def _extract_maintainer_hint(pkg_name: str, files: dict[str, str], ecosystem: str) -> str | None:
    if ecosystem == "npm" and pkg_name.startswith("@") and "/" in pkg_name:
        return f"scope:{pkg_name.split('/', 1)[0]}"
    pj_txt = files.get("package.json")
    if pj_txt:
        try:
            pj = json.loads(pj_txt)
        except json.JSONDecodeError:
            pj = {}
        if isinstance(pj, dict):
            repo = pj.get("repository")
            repo_url = repo.get("url", "") if isinstance(repo, dict) else str(repo or "")
            m = _RE_GH_OWNER.search(repo_url)
            if m:
                return f"gh:{m.group(1).lower()}"
            author = pj.get("author")
            auth_str = author.get("email", "") or author.get("name", "") if isinstance(author, dict) else str(author or "")
            if auth_str.strip():
                em = _RE_EMAIL_DOM.search(auth_str)
                return f"auth:{em.group(1).lower() if em else auth_str.strip().lower()[:40]}"
    for meta_key in ("PKG-INFO", "METADATA"):
        txt = files.get(meta_key)
        if txt:
            m = _RE_GH_OWNER.search(txt)
            if m:
                return f"gh:{m.group(1).lower()}"
            for ln in txt.splitlines()[:40]:
                if ln.lower().startswith("author-email:"):
                    em = _RE_EMAIL_DOM.search(ln)
                    if em:
                        return f"auth:{em.group(1).lower()}"
    return None


def load_snapshot_from_bytes(
    raw_bytes: bytes,
    archive_name: str,
    *,
    ecosystem: str,
    explicit_pkg_name: str | None = None,
) -> dict[str, Any]:
    """Safely parse raw archive bytes into a PackageSnapshot + hashes + provenance metadata."""
    raw_map, err = _iter_archive_files(raw_bytes, archive_name)
    norm_files_bytes = _strip_single_archive_root(raw_map)

    code_shas: set[str] = set()
    files_text: dict[str, str] = {}
    code_file_count = 0
    for rel_p in sorted(norm_files_bytes):
        b = norm_files_bytes[rel_p]
        base = posixpath.basename(rel_p).lower()
        suf = posixpath.splitext(base)[1]
        is_code = suf in CODE_EXTS
        if is_code and code_file_count >= MAX_PKG_CODE_FILES:
            continue
        if is_code:
            code_file_count += 1
            if len(b) >= MIN_SHA_DEDUP_BYTES:
                code_shas.add(hashlib.sha256(b).hexdigest())
        files_text[rel_p] = b.decode("utf-8", errors="replace")

    derived_name = explicit_pkg_name or pkg_name_from_archive_filename(archive_name, ecosystem)
    if "package.json" in files_text:
        try:
            pj = json.loads(files_text["package.json"])
            if isinstance(pj, dict) and isinstance(pj.get("name"), str) and pj["name"].strip():
                derived_name = normalize_pkg_name(pj["name"], "npm")
        except json.JSONDecodeError:
            pass
    norm_name = normalize_pkg_name(derived_name, ecosystem)
    maintainer = _extract_maintainer_hint(norm_name, files_text, ecosystem)
    return {
        "package_name": norm_name,
        "snapshot": PackageSnapshot(files=files_text, package_name=norm_name),
        "raw_member_paths": sorted(raw_map.keys()),
        "member_sha256_by_raw_path": {
            rp: hashlib.sha256(raw_map[rp]).hexdigest()
            for rp in raw_map
            if posixpath.splitext(rp)[1].lower() in CODE_EXTS
        },
        "code_file_sha256s": sorted(code_shas),
        "code_file_count": code_file_count,
        "archive_bytes": len(raw_bytes),
        "maintainer_hint": maintainer,
        "parse_error": err,
    }


def _compute_static_rule_flags(pkg: PackageSnapshot, g: TACGraph) -> dict[str, Any]:
    node_names = [NODE_TYPES[i] for i in g.node_types]
    edge_names = [EDGE_TYPES[i] for i in g.edge_types]
    has_hook = "TRIGGER_HOOK" in node_names
    reach_sinks = 0
    has_data_taint_or_decode_eval = any(
        et in ("DATA_TAINT_TO", "DECODE_FEEDS_EVAL") for et in edge_names
    )
    max_ent = 0.0
    max_hex = 0.0
    has_url = False
    has_ip = False
    has_sensitive_cap = False
    for nt_name, feat in zip(node_names, g.node_features, strict=True):
        if nt_name in SINK_NODE_TYPES:
            has_sensitive_cap = True
            if feat[11] >= 0.5:
                reach_sinks += 1
        if feat[0] >= 0.5:
            has_url = True
        if feat[1] >= 0.5:
            has_ip = True
        max_ent = max(max_ent, float(feat[6]))
        max_hex = max(max_hex, float(feat[8]))

    rule_score = (
        int(has_hook)
        + int(reach_sinks > 0)
        + 2 * int(has_data_taint_or_decode_eval)
        + int(has_url or has_ip)
        + int(max_ent >= 0.72 or max_hex >= 0.05)
    )
    return {
        "has_hook": has_hook,
        "has_sensitive_cap": has_sensitive_cap,
        "hook_reachable_sinks": reach_sinks,
        "has_taint_or_decode_eval": has_data_taint_or_decode_eval,
        "has_url_or_ip": has_url or has_ip,
        "high_entropy_or_hex": max_ent >= 0.72 or max_hex >= 0.05,
        "rule_score": rule_score,
    }


def _compute_strata_flags(
    pkg: PackageSnapshot,
    g: TACGraph,
    archive_bytes: int,
    code_file_count: int,
    label: int,
) -> dict[str, bool]:
    node_names = [NODE_TYPES[i] for i in g.node_types]
    n_hooks = int(g.raw_stats.get("n_hooks", 0))
    has_sensitive = any(nt in SINK_NODE_TYPES for nt in node_names)

    # Identify package.json-only shell-hook slice (B-P5R-2): hook present, zero JS/TS/Py code files
    has_js_py_code = any(p.lower().endswith((".js", ".mjs", ".cjs", ".ts", ".tsx", ".py")) for p in pkg.files)
    is_pkg_json_only_bash_hook = bool(n_hooks > 0 and not has_js_py_code and has_sensitive)

    # Identify obfuscated/eval-staged slice (B-P5R-3)
    is_obfuscated = False
    for nt_name, feat in zip(node_names, g.node_features, strict=True):
        if nt_name in ("DYN_EVAL", "DECODE_STAGE") and (
            feat[6] >= 0.72 or feat[8] >= 0.05 or feat[9] >= 0.5
        ):
            is_obfuscated = True
            break

    is_hard_benign = bool(label == 0 and (n_hooks > 0 or has_sensitive))
    return {
        "is_sub10kb": archive_bytes < 10_240,
        "is_micro_sub3kb_le2files": bool(archive_bytes < 3_072 and code_file_count <= 2),
        "is_pkg_json_only_bash_hook": is_pkg_json_only_bash_hook,
        "is_obfuscated_or_eval_staged": is_obfuscated,
        "is_hard_benign": is_hard_benign,
    }


def _compute_evasion_subtypes(
    pkg: PackageSnapshot,
    g: TACGraph,
    rules: dict[str, Any],
    ecosystem: str,
) -> dict[str, bool]:
    node_names = [NODE_TYPES[i] for i in g.node_types]
    edge_names = [EDGE_TYPES[i] for i in g.edge_types]
    n_hooks = int(g.raw_stats.get("n_hooks", 0))
    n_cross = int(g.raw_stats.get("n_cross_file_edges", 0))
    has_setup_py = any(
        posixpath.basename(p).lower() == "setup.py" and pkg.files[p].strip() for p in pkg.files
    )
    return {
        "ev_pkg_json_bash_hook": bool(ecosystem == "npm" and _has_lifecycle_scripts(pkg) and n_hooks > 0),
        "ev_pypi_setup_hook": bool(ecosystem == "pypi" and has_setup_py),
        "ev_cross_file_split": bool(n_cross > 0),
        "ev_decode_dyn_eval": bool(
            "DECODE_STAGE" in node_names
            or "DYN_EVAL" in node_names
            or any(et == "DECODE_FEEDS_EVAL" for et in edge_names)
        ),
        "ev_obf_high_entropy_hex": bool(
            rules["high_entropy_or_hex"] or any(float(f[9]) >= 0.5 for f in g.node_features)
        ),
        "ev_env_cred_exfil": bool(
            any(nt in ("ENV_READ", "CRED_READ") for nt in node_names)
            or any(float(f[3]) >= 0.5 or float(f[4]) >= 0.5 for f in g.node_features)
        ),
    }


def _has_lifecycle_scripts(pkg: PackageSnapshot) -> bool:
    for p, txt in pkg.files.items():
        if posixpath.basename(p) == "package.json":
            try:
                obj = json.loads(txt)
            except json.JSONDecodeError:
                continue
            scripts = obj.get("scripts")
            if isinstance(scripts, dict) and any(
                isinstance(scripts.get(h), str) and scripts[h].strip() for h in LIFECYCLE_HOOKS
            ):
                return True
    return False


def _extract_single_record(task: tuple[str, str, str, int, bytes | Path, str | None]) -> dict[str, Any]:
    """Worker: extract identifier-free features + MinHash + benign calibration files."""
    pkg_id, source, ecosystem, label, raw_or_path, archive_name = task
    raw_bytes = raw_or_path.read_bytes() if isinstance(raw_or_path, Path) else raw_or_path
    parsed = load_snapshot_from_bytes(raw_bytes, archive_name or pkg_id, ecosystem=ecosystem)
    snap: PackageSnapshot = parsed["snapshot"]
    has_scripts = _has_lifecycle_scripts(snap)
    is_empty_stub = parsed["code_file_count"] == 0 and not has_scripts

    g, file_to_tac_idx = build_tac_graph_with_file_map(snap)
    rules = _compute_static_rule_flags(snap, g)
    code_text_bytes = sum(
        len(v.encode("utf-8", errors="replace"))
        for p, v in snap.files.items()
        if posixpath.splitext(p)[1].lower() in CODE_EXTS
    )
    cmdclass_hit = any("cmdclass" in txt.lower() for txt in snap.files.values())
    is_zero_evidence_mal_stub = bool(
        label == 1
        and parsed["code_file_count"] > 0
        and not has_scripts
        and not rules["has_sensitive_cap"]
        and not rules["has_url_or_ip"]
        and not rules["high_entropy_or_hex"]
        and code_text_bytes < 500
        and not cmdclass_hit
    )
    if (len(g.node_types) == 0 and not has_scripts and parsed["code_file_count"] == 0) or is_zero_evidence_mal_stub:
        is_empty_stub = True

    _, sig = compute_type3_ast_signature(snap)
    cerebro_tokens = extract_cerebro_scrubbed_sequence(snap)
    molot_seqs = extract_flat_molot_m3_sequence(snap)
    shortcut = extract_shortcut_features(snap, graph=g)
    strata = _compute_strata_flags(snap, g, parsed["archive_bytes"], parsed["code_file_count"], label)
    evasion_subtypes = _compute_evasion_subtypes(snap, g, rules, ecosystem)

    benign_cal_files: list[dict[str, Any]] = []
    if label == 0 and not is_empty_stub and source in NATURAL_BENIGN_CAL_SOURCES:
        code_rel_paths = [
            p for p in sorted(snap.files) if posixpath.splitext(p)[1].lower() in CODE_EXTS
        ]
        if len(code_rel_paths) == 1 and not has_scripts:
            rel_only = code_rel_paths[0]
            benign_cal_files.append(
                {
                    "source": source,
                    "tac_file_idx": file_to_tac_idx.get(rel_only, 0),
                    "shortcut_features": shortcut,
                    "static_rule_flags": rules,
                    "cerebro_tokens": cerebro_tokens,
                    "molot_m3_tokens": molot_seqs,
                    "tac_graph": {
                        "node_types": g.node_types,
                        "node_features": g.node_features,
                        "edge_src": g.edge_index[0],
                        "edge_dst": g.edge_index[1],
                        "edge_types": g.edge_types,
                        "node_file_idx": g.node_file_idx,
                    },
                }
            )
        else:
            # Uniform deterministic sampling across natural package files (NEVER setup.py-first skew!)
            code_rel_paths.sort(
                key=lambda p: (
                    hashlib.blake2b(snap.files[p].encode("utf-8", errors="replace"), digest_size=8).hexdigest(),
                    file_to_tac_idx.get(p, -1),
                )
            )
            for rel_p in code_rel_paths[:MAX_BENIGN_CAL_FILES_PER_PKG]:
                f_snap = PackageSnapshot(files={rel_p: snap.files[rel_p]}, package_name=parsed["package_name"])
                fg = build_tac_graph(f_snap)
                benign_cal_files.append(
                    {
                        "source": source,
                        "tac_file_idx": file_to_tac_idx.get(rel_p, -1),
                        "shortcut_features": extract_shortcut_features(f_snap, graph=fg),
                        "static_rule_flags": _compute_static_rule_flags(f_snap, fg),
                        "cerebro_tokens": extract_cerebro_scrubbed_sequence(f_snap),
                        "molot_m3_tokens": extract_flat_molot_m3_sequence(f_snap),
                        "tac_graph": {
                            "node_types": fg.node_types,
                            "node_features": fg.node_features,
                            "edge_src": fg.edge_index[0],
                            "edge_dst": fg.edge_index[1],
                            "edge_types": fg.edge_types,
                            "node_file_idx": fg.node_file_idx,
                        },
                    }
                )

    return {
        "pkg_id": pkg_id,
        "package_name": parsed["package_name"],
        "source": source,
        "ecosystem": ecosystem,
        "label": label,
        "archive_bytes": parsed["archive_bytes"],
        "code_file_count": parsed["code_file_count"],
        "code_file_sha256s": parsed["code_file_sha256s"],
        "maintainer_hint": parsed["maintainer_hint"],
        "parse_error": parsed["parse_error"],
        "is_empty_stub": is_empty_stub,
        "is_zero_evidence_mal_stub": is_zero_evidence_mal_stub,
        "minhash_u64": sig.tolist(),
        "strata": strata,
        "evasion_subtypes": evasion_subtypes,
        "shortcut_features": shortcut,
        "static_rule_flags": rules,
        "cerebro_tokens": cerebro_tokens,
        "molot_m3_tokens": molot_seqs,
        "tac_graph": {
            "node_types": g.node_types,
            "node_features": g.node_features,
            "edge_src": g.edge_index[0],
            "edge_dst": g.edge_index[1],
            "edge_types": g.edge_types,
            "node_file_idx": g.node_file_idx,
            "raw_stats": g.raw_stats,
        },
        "benign_cal_files": benign_cal_files,
    }


def _extract_omcbench_worker(task: tuple[str, str, int, Path, list[dict[str, Any]]]) -> dict[str, Any]:
    """Worker: extract package-level and per-file representations for one OMCBench package."""
    folder_name, ecosystem, label_int, archive_path, label_rows = task
    raw_bytes = archive_path.read_bytes()
    parsed = load_snapshot_from_bytes(
        raw_bytes, folder_name, ecosystem="pypi" if ecosystem == "py" else "npm"
    )
    snap: PackageSnapshot = parsed["snapshot"]
    g, file_to_tac_idx = build_tac_graph_with_file_map(snap)
    _, sig = compute_type3_ast_signature(snap)
    cerebro_tokens = extract_cerebro_scrubbed_sequence(snap)
    molot_seqs = extract_flat_molot_m3_sequence(snap)
    shortcut = extract_shortcut_features(snap, graph=g)
    rules = _compute_static_rule_flags(snap, g)
    strata = _compute_strata_flags(snap, g, parsed["archive_bytes"], parsed["code_file_count"], label_int)
    evasion_subtypes = _compute_evasion_subtypes(snap, g, rules, "pypi" if ecosystem == "py" else "npm")

    # Index file truth labels by sha256 and normalized relative filename
    by_sha: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for row in label_rows:
        fsha = str(row.get("file_sha256") or "").lower()
        fname = str(row.get("filename") or "").replace("\\", "/").lstrip("./")
        flab = str(row.get("file_label") or "").lower()
        if flab in ("benign", "malicious"):
            info = {"file_label": 1 if flab == "malicious" else 0, "filename": fname}
            if fsha:
                by_sha[fsha] = info
            if fname:
                by_name[fname] = info

    file_records: list[dict[str, Any]] = []
    matched_truth = 0
    sha_map = parsed["member_sha256_by_raw_path"]
    for idx, rel_p in enumerate(sorted(snap.files)):
        ext = posixpath.splitext(rel_p)[1].lower()
        if ext not in CODE_EXTS:
            continue
        f_snap = PackageSnapshot(files={rel_p: snap.files[rel_p]}, package_name=parsed["package_name"])
        fg = build_tac_graph(f_snap)
        fcerebro = extract_cerebro_scrubbed_sequence(f_snap)
        fm = extract_flat_molot_m3_sequence(f_snap)
        fs = extract_shortcut_features(f_snap, graph=fg)
        fr = _compute_static_rule_flags(f_snap, fg)

        matched = None
        for rp, sha_v in sha_map.items():
            if (rp == rel_p or rp.endswith("/" + rel_p)) and sha_v in by_sha:
                matched = by_sha[sha_v]
                break
        if matched is None:
            for cand_name in (rel_p, rel_p.split("/", 1)[-1] if "/" in rel_p else rel_p):
                if cand_name in by_name:
                    matched = by_name[cand_name]
                    break

        if matched is not None:
            matched_truth += 1
            f_lab = matched["file_label"]
            label_source = "file"
        else:
            f_lab = 0 if label_int == 0 else -1  # -1 = unconfirmed file inside malicious pkg
            label_source = "package_fallback"

        file_records.append(
            {
                "file_idx": idx,
                "tac_file_idx": file_to_tac_idx.get(rel_p, -1),
                "file_label": f_lab,
                "label_source": label_source,
                "shortcut_features": fs,
                "static_rule_flags": fr,
                "cerebro_tokens": fcerebro,
                "molot_m3_tokens": fm,
                "tac_graph": {
                    "node_types": fg.node_types,
                    "node_features": fg.node_features,
                    "edge_src": fg.edge_index[0],
                    "edge_dst": fg.edge_index[1],
                    "edge_types": fg.edge_types,
                    "node_file_idx": fg.node_file_idx,
                },
            }
        )

    return {
        "folder_name": folder_name,
        "package_name": parsed["package_name"],
        "ecosystem": "pypi" if ecosystem == "py" else "npm",
        "label": label_int,
        "archive_bytes": parsed["archive_bytes"],
        "code_file_count": parsed["code_file_count"],
        "code_file_sha256s": parsed["code_file_sha256s"],
        "minhash_u64": sig.tolist(),
        "strata": strata,
        "evasion_subtypes": evasion_subtypes,
        "shortcut_features": shortcut,
        "static_rule_flags": rules,
        "cerebro_tokens": cerebro_tokens,
        "molot_m3_tokens": molot_seqs,
        "tac_graph": {
            "node_types": g.node_types,
            "node_features": g.node_features,
            "edge_src": g.edge_index[0],
            "edge_dst": g.edge_index[1],
            "edge_types": g.edge_types,
            "node_file_idx": g.node_file_idx,
            "raw_stats": g.raw_stats,
        },
        "file_records_count": len(file_records),
        "file_labels_matched": matched_truth,
        "file_records": file_records,
    }


def _group_unique_sigs(sigs: list[np.ndarray]) -> tuple[list[np.ndarray], list[list[int]]]:
    uniq_map: dict[bytes, int] = {}
    uniq_sigs: list[np.ndarray] = []
    groups: list[list[int]] = []
    for idx, s in enumerate(sigs):
        key = s.tobytes()
        uid = uniq_map.get(key)
        if uid is None:
            uid = len(uniq_sigs)
            uniq_map[key] = uid
            uniq_sigs.append(s)
            groups.append([idx])
        else:
            groups[uid].append(idx)
    return uniq_sigs, groups


def lsh_similar_pairs(
    sigs_a: list[np.ndarray],
    sigs_b: list[np.ndarray] | None = None,
    *,
    threshold: float = 0.70,
    band_width: int = 2,
) -> list[tuple[int, int]]:
    """Find all `(i, j)` pairs whose 64-hash MinHash Jaccard >= `threshold` via exact LSH + verify."""
    if not sigs_a or (sigs_b is not None and not sigs_b):
        return []
    n_hashes = int(sigs_a[0].shape[0])
    n_bands = n_hashes // band_width
    uniq_a, groups_a = _group_unique_sigs(sigs_a)

    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for ua, s in enumerate(uniq_a):
        for b in range(n_bands):
            sl = s[b * band_width : (b + 1) * band_width].tobytes()
            buckets[(b, sl)].append(ua)

    verified: list[tuple[int, int]] = []
    if sigs_b is None:
        if 1.0 >= threshold:
            for grp in groups_a:
                if len(grp) > 1:
                    for p in range(len(grp)):
                        for q in range(p + 1, len(grp)):
                            verified.append((grp[p], grp[q]))
        candidates: set[tuple[int, int]] = set()
        for idxs in buckets.values():
            if len(idxs) > 1:
                for p in range(len(idxs)):
                    for q in range(p + 1, len(idxs)):
                        ua, va = idxs[p], idxs[q]
                        candidates.add((min(ua, va), max(ua, va)))
        for ua, va in sorted(candidates):
            if float(np.mean(uniq_a[ua] == uniq_a[va])) >= threshold:
                for i in groups_a[ua]:
                    for j in groups_a[va]:
                        verified.append((min(i, j), max(i, j)))
    else:
        uniq_b, groups_b = _group_unique_sigs(sigs_b)
        candidates_ab: set[tuple[int, int]] = set()
        for ub, s in enumerate(uniq_b):
            for b in range(n_bands):
                sl = s[b * band_width : (b + 1) * band_width].tobytes()
                for ua in buckets.get((b, sl), ()):
                    candidates_ab.add((ua, ub))
        for ua, ub in sorted(candidates_ab):
            if float(np.mean(uniq_a[ua] == uniq_b[ub])) >= threshold:
                for i in groups_a[ua]:
                    for j in groups_b[ub]:
                        verified.append((i, j))

    verified.sort()
    return verified


def lsh_cluster_signatures(
    sigs: list[np.ndarray],
    extra_keys: list[str | None] | None = None,
    *,
    threshold: float = 0.70,
    prefix: str = "clu",
) -> list[str]:
    """Union-Find clustering over exact 64-hash LSH similarity AND optional maintainer/scope keys."""
    n = len(sigs)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    uniq_sigs, groups = _group_unique_sigs(sigs)
    for grp in groups:
        rep = grp[0]
        for idx in grp[1:]:
            _union(rep, idx)

    n_hashes = int(uniq_sigs[0].shape[0])
    band_width = 2
    n_bands = n_hashes // band_width
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for uid, s in enumerate(uniq_sigs):
        for b in range(n_bands):
            sl = s[b * band_width : (b + 1) * band_width].tobytes()
            buckets[(b, sl)].append(uid)

    checked_neg: set[tuple[int, int]] = set()
    for uids in buckets.values():
        if len(uids) < 2:
            continue
        for p in range(len(uids)):
            ua = uids[p]
            rep_a = groups[ua][0]
            for q in range(p + 1, len(uids)):
                ub = uids[q]
                rep_b = groups[ub][0]
                if _find(rep_a) == _find(rep_b):
                    continue
                pair = (ua, ub) if ua < ub else (ub, ua)
                if pair in checked_neg:
                    continue
                if float(np.mean(uniq_sigs[ua] == uniq_sigs[ub])) >= threshold:
                    _union(rep_a, rep_b)
                else:
                    checked_neg.add(pair)

    if extra_keys is not None:
        by_key: dict[str, int] = {}
        for i, key in enumerate(extra_keys):
            if not key:
                continue
            if key in by_key:
                _union(i, by_key[key])
            else:
                by_key[key] = i

    root_map: dict[int, str] = {}
    out: list[str] = []
    for i in range(n):
        r = _find(i)
        if r not in root_map:
            root_map[r] = f"{prefix}_{len(root_map):05d}"
        out.append(root_map[r])
    return out


def assign_cluster_disjoint_folds(
    records: list[dict[str, Any]],
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Deterministically assign cluster IDs to `n_folds` stratified by `(ecosystem, label)`."""
    rng = np.random.default_rng(seed)
    clu_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        clu_buckets[rec["cluster_id"]].append(rec)

    strata_clusters: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for cid, items in clu_buckets.items():
        eco = Counter(it["ecosystem"] for it in items).most_common(1)[0][0]
        lab = Counter(it["label"] for it in items).most_common(1)[0][0]
        strata_clusters[(eco, lab)].append((cid, len(items)))

    fold_totals = {(eco, lab): [0] * n_folds for eco, lab in strata_clusters}
    fold_cluster_totals = {(eco, lab): [0] * n_folds for eco, lab in strata_clusters}
    cluster_to_fold: dict[str, int] = {}

    for key in sorted(strata_clusters):
        cl_list = list(strata_clusters[key])
        rng.shuffle(cl_list)
        # Largest clusters first for balanced LPT greedy scheduling
        cl_list.sort(key=lambda x: (-x[1], x[0]))
        counts = fold_totals[key]
        clu_counts = fold_cluster_totals[key]
        for cid, sz in cl_list:
            best_f = min(range(n_folds), key=lambda f: (counts[f], clu_counts[f], f))
            cluster_to_fold[cid] = best_f
            counts[best_f] += sz
            clu_counts[best_f] += 1

    for rec in records:
        rec["fold"] = cluster_to_fold[rec["cluster_id"]]
    return cluster_to_fold


def _collect_omcbench_tasks(raw_dir: Path) -> list[tuple[str, str, int, Path, list[dict[str, Any]]]]:
    omc_dir = raw_dir / "omcbench"
    tbl = pq.read_table(
        omc_dir / "data" / "file_labels.parquet",
        columns=["project_name", "ecosystem", "filename", "file_sha256", "file_label"],
    )
    by_proj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tbl.to_pylist():
        by_proj[str(row["project_name"])].append(row)

    tasks: list[tuple[str, str, int, Path, list[dict[str, Any]]]] = []
    with (omc_dir / "results" / "manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            fn = row["folder_name"].strip()
            eco = row["ecosystem"].strip().lower()
            lab = 1 if row["label_true"].strip().lower() == "malicious" else 0
            arch = omc_dir / "packages" / fn
            if arch.exists():
                tasks.append((fn, eco, lab, arch, by_proj.get(fn, [])))
    return tasks


def _iter_internal_tasks(raw_dir: Path) -> Iterable[tuple[str, str, str, int, bytes | Path, str | None]]:
    """Yield internal corpus tasks lazily to avoid loading 2+ GB archives into memory at once."""
    # 1. Malicious NPM (`NPMStudy/Dataset/zip_malware` from 66774704_NPMStudy.zip)
    npm_zip = raw_dir / "figshare_31869370" / "66774704_NPMStudy.zip"
    if npm_zip.exists():
        with zipfile.ZipFile(npm_zip, "r") as zf:
            mal_entries = sorted(
                n
                for n in zf.namelist()
                if n.startswith("NPMStudy/Dataset/zip_malware/")
                and not n.startswith("__MACOSX/")
                and n.endswith((".tgz", ".tar.gz", ".zip"))
            )
            for idx, entry in enumerate(mal_entries):
                yield (f"npm_mal_{idx:05d}", "npmstudy_malware", "npm", 1, zf.read(entry), entry)

    # 2. Malicious PyPI (`Zenodo 20814365` malicious_2134.tar.gz)
    py_tar = raw_dir / "zenodo_20814365" / "malicious_2134.tar.gz"
    if py_tar.exists():
        with tarfile.open(py_tar, "r:gz") as outer:
            members = [m for m in outer if m.isfile() and m.name.endswith((".tar.gz", ".tgz", ".zip"))]
            members.sort(key=lambda m: m.name)
            for idx, m in enumerate(members):
                fh = outer.extractfile(m)
                if fh is not None:
                    yield (f"pypi_mal_{idx:05d}", "zenodo_20814365", "pypi", 1, fh.read(), m.name)

    # 3. Benign NPM (general + hooks) and Benign PyPI fetched archives
    for folder, src_name, eco in (
        ("benign_npm/general", "benign_npm_general", "npm"),
        ("benign_npm/hooks", "benign_npm_hooks", "npm"),
        ("benign_pypi", "benign_pypi", "pypi"),
    ):
        base = raw_dir / folder
        if not base.exists():
            continue
        files = sorted(
            p for p in base.iterdir() if p.is_file() and p.name.endswith((".tgz", ".tar.gz", ".zip", ".whl"))
        )
        for idx, p in enumerate(files):
            yield (f"{src_name}_{idx:05d}", src_name, eco, 0, p, p.name)


def _run_bounded_pool(
    pool: ProcessPoolExecutor,
    fn: Any,
    task_iter: Iterable[Any],
    *,
    max_in_flight: int,
    label: str,
    log_every: int,
) -> list[dict[str, Any]]:
    """Run tasks with a bounded in-flight window to cap RAM and report streaming progress."""
    it = iter(task_iter)
    pending: set[Future[dict[str, Any]]] = set()
    results: list[dict[str, Any]] = []

    def _refill() -> bool:
        while len(pending) < max_in_flight:
            try:
                item = next(it)
            except StopIteration:
                return False
            pending.add(pool.submit(fn, item))
        return True

    exhausted = not _refill()
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for fut in done:
            results.append(fut.result())
            if log_every > 0 and len(results) % log_every == 0:
                print(f"[freeze] {label}: processed {len(results)}", flush=True)
        if not exhausted:
            exhausted = not _refill()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze Paper 5R corpora into cluster-disjoint 5-fold artifacts.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pkgs-per-cluster", type=int, default=25)
    args = parser.parse_args()

    t0 = time.monotonic()
    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    max_in_flight = max(16, args.workers * 4)

    print("[freeze] Loading OMCBench benchmark packages...", flush=True)
    omc_tasks = _collect_omcbench_tasks(raw_dir)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        omc_records = _run_bounded_pool(
            pool,
            _extract_omcbench_worker,
            omc_tasks,
            max_in_flight=max_in_flight,
            label="OMCBench",
            log_every=200,
        )
    omc_records.sort(key=lambda r: r["folder_name"])

    omc_names = {r["package_name"] for r in omc_records if r["package_name"]}
    omc_shas = {sha for r in omc_records for sha in r["code_file_sha256s"]}
    omc_sigs = [np.asarray(r["minhash_u64"], dtype=np.uint64) for r in omc_records]

    print(f"[freeze] OMCBench loaded: {len(omc_records)} pkgs ({len(omc_shas)} code SHAs)", flush=True)

    print("[freeze] Streaming & parsing internal corpora in bounded parallel pool...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        raw_internal = _run_bounded_pool(
            pool,
            _extract_single_record,
            _iter_internal_tasks(raw_dir),
            max_in_flight=max_in_flight,
            label="Internal",
            log_every=1000,
        )
    raw_internal.sort(key=lambda r: r["pkg_id"])
    print(f"[freeze] Internal parsed: {len(raw_internal)} raw archives", flush=True)

    # Drop empty / placeholder / zero-evidence stubs (B-P5R-1 + B-P5R-G2-1(c))
    stub_dropped: Counter[str] = Counter()
    zero_evidence_mal_dropped: Counter[str] = Counter()
    parse_err_counts: Counter[str] = Counter()
    non_stub: list[dict[str, Any]] = []
    for rec in raw_internal:
        if rec["parse_error"]:
            parse_err_counts[rec["source"]] += 1
        if rec["is_empty_stub"]:
            stub_dropped[rec["source"]] += 1
            if rec.get("is_zero_evidence_mal_stub"):
                zero_evidence_mal_dropped[rec["source"]] += 1
            continue
        non_stub.append(rec)

    print(f"[freeze] Stubs dropped: {dict(stub_dropped)}; surviving={len(non_stub)}", flush=True)

    # Strict 3-key OMCBench zero-overlap purge (B-P5R-1)
    int_sigs = [np.asarray(r["minhash_u64"], dtype=np.uint64) for r in non_stub]
    lsh_omc_hits = lsh_similar_pairs(omc_sigs, int_sigs, threshold=0.70)
    minhash_hit_idx = {j for _, j in lsh_omc_hits}

    purged_by_key: Counter[str] = Counter()
    purged_by_source: Counter[str] = Counter()
    clean_internal: list[dict[str, Any]] = []
    for idx, rec in enumerate(non_stub):
        name_hit = rec["package_name"] in omc_names
        sha_hit = any(s in omc_shas for s in rec["code_file_sha256s"])
        mh_hit = idx in minhash_hit_idx
        if name_hit or sha_hit or mh_hit:
            if name_hit:
                purged_by_key["package_name"] += 1
            if sha_hit:
                purged_by_key["code_file_sha256"] += 1
            if mh_hit:
                purged_by_key["type3_ast_minhash_ge_0.70"] += 1
            purged_by_key["total_unique_purged"] += 1
            purged_by_source[rec["source"]] += 1
            continue
        clean_internal.append(rec)

    # Post-purge residual zero-overlap assertion across all 3 keys
    rem_names = {r["package_name"] for r in clean_internal}
    rem_shas = {s for r in clean_internal for s in r["code_file_sha256s"]}
    rem_sigs = [np.asarray(r["minhash_u64"], dtype=np.uint64) for r in clean_internal]
    rem_mh = lsh_similar_pairs(omc_sigs, rem_sigs, threshold=0.70) if rem_sigs else []
    assert not (rem_names & omc_names), "Residual OMCBench package_name overlap!"
    assert not (rem_shas & omc_shas), "Residual OMCBench code_file_sha256 overlap!"
    assert len(rem_mh) == 0, f"Residual OMCBench Type-3 MinHash overlap: {len(rem_mh)}"

    # Cluster malicious (Type-3 AST >= 0.70) and benign (@scope/maintainer + Type-3 AST >= 0.70)
    mal_idxs = [i for i, r in enumerate(clean_internal) if r["label"] == 1]
    ben_idxs = [i for i, r in enumerate(clean_internal) if r["label"] == 0]

    mal_cids = lsh_cluster_signatures(
        [rem_sigs[i] for i in mal_idxs], extra_keys=None, threshold=0.70, prefix="mal"
    )
    for pos, cid in zip(mal_idxs, mal_cids, strict=True):
        clean_internal[pos]["cluster_id"] = cid

    ben_cids = lsh_cluster_signatures(
        [rem_sigs[i] for i in ben_idxs],
        extra_keys=[clean_internal[i]["maintainer_hint"] for i in ben_idxs],
        threshold=0.70,
        prefix="ben",
    )
    for pos, cid in zip(ben_idxs, ben_cids, strict=True):
        clean_internal[pos]["cluster_id"] = cid

    # Deterministic per-cluster capping preserving 100% of unique clusters & eliminating clone bias
    uncapped_clean_internal_total = len(clean_internal)
    cluster_cap_dropped_by_label: Counter[str] = Counter()
    if args.max_pkgs_per_cluster > 0:
        clean_internal.sort(key=lambda r: r["pkg_id"])
        cluster_seen: Counter[str] = Counter()
        capped_internal: list[dict[str, Any]] = []
        for rec in clean_internal:
            cid = rec["cluster_id"]
            if cluster_seen[cid] >= args.max_pkgs_per_cluster:
                cluster_cap_dropped_by_label["mal" if rec["label"] == 1 else "ben"] += 1
                continue
            cluster_seen[cid] += 1
            capped_internal.append(rec)
        clean_internal = capped_internal

    mal_idxs = [i for i, r in enumerate(clean_internal) if r["label"] == 1]
    ben_idxs = [i for i, r in enumerate(clean_internal) if r["label"] == 0]

    # Cluster balance check + deterministic 5-fold assignment
    assign_cluster_disjoint_folds(clean_internal, n_folds=5, seed=args.seed)

    # Verify strict fold disjointness
    fold_clusters: dict[int, set[str]] = defaultdict(set)
    for r in clean_internal:
        fold_clusters[r["fold"]].add(r["cluster_id"])
    for f1 in range(5):
        for f2 in range(f1 + 1, 5):
            assert not (fold_clusters[f1] & fold_clusters[f2]), f"Cluster leakage between fold {f1} and {f2}"

    # Write compressed JSONL bundles (drop intermediate uint64/sha arrays & calibration sub-list)
    frozen_path = out_dir / "capflow_v13_frozen.jsonl.gz"
    omc_out_path = out_dir / "omcbench_frozen.jsonl.gz"
    ben_val_files_path = out_dir / "benign_val_files_v13.jsonl.gz"
    drop_keys = {
        "package_name",
        "minhash_u64",
        "code_file_sha256s",
        "maintainer_hint",
        "parse_error",
        "is_empty_stub",
        "is_zero_evidence_mal_stub",
        "benign_cal_files",
    }

    benign_cal_rows_count = 0
    benign_val_by_source: Counter[str] = Counter()
    benign_val_hook_count = 0
    with gzip.open(frozen_path, "wt", encoding="utf-8") as gz, gzip.open(
        ben_val_files_path, "wt", encoding="utf-8"
    ) as gz_ben:
        for r in clean_internal:
            row = {k: v for k, v in r.items() if k not in drop_keys}
            row["pkg_name_hash"] = hashlib.sha256(r["package_name"].encode("utf-8")).hexdigest()[:12]
            gz.write(json.dumps(row, separators=(",", ":")) + "\n")
            if r["label"] == 0:
                for f_idx, bf in enumerate(r.get("benign_cal_files", [])):
                    cal_row = {
                        "pkg_id": r["pkg_id"],
                        "file_idx": f_idx,
                        "tac_file_idx": bf["tac_file_idx"],
                        "source": bf["source"],
                        "cluster_id": r["cluster_id"],
                        "fold": r["fold"],
                        "ecosystem": r["ecosystem"],
                        "shortcut_features": bf["shortcut_features"],
                        "static_rule_flags": bf["static_rule_flags"],
                        "cerebro_tokens": bf["cerebro_tokens"],
                        "molot_m3_tokens": bf["molot_m3_tokens"],
                        "tac_graph": bf["tac_graph"],
                    }
                    gz_ben.write(json.dumps(cal_row, separators=(",", ":")) + "\n")
                    benign_cal_rows_count += 1
                    benign_val_by_source[str(bf["source"])] += 1
                    if bf["static_rule_flags"].get("has_hook"):
                        benign_val_hook_count += 1

    with gzip.open(omc_out_path, "wt", encoding="utf-8") as gz:
        for r in omc_records:
            row = {k: v for k, v in r.items() if k not in {"minhash_u64", "code_file_sha256s"}}
            gz.write(json.dumps(row, separators=(",", ":")) + "\n")

    # Compute exhaustive statistics summary (< 300 KB, zero code)
    mal_clu_counts = Counter(clean_internal[i]["cluster_id"] for i in mal_idxs)
    ben_clu_counts = Counter(clean_internal[i]["cluster_id"] for i in ben_idxs)
    max_mal_clu, max_mal_cnt = mal_clu_counts.most_common(1)[0] if mal_clu_counts else ("none", 0)
    max_ben_clu, max_ben_cnt = ben_clu_counts.most_common(1)[0] if ben_clu_counts else ("none", 0)
    max_mal_share = round(max_mal_cnt / max(1, len(mal_idxs)), 6)
    max_ben_share = round(max_ben_cnt / max(1, len(ben_idxs)), 6)
    if len(mal_idxs) >= 500:
        assert max_mal_share <= 0.05, f"max_mal_cluster_share={max_mal_share:.6f} > 0.05!"
        assert max_ben_share <= 0.05, f"max_ben_cluster_share={max_ben_share:.6f} > 0.05!"

    by_source = Counter(r["source"] for r in clean_internal)
    by_eco_lab = Counter(f"{r['ecosystem']}_{r['label']}" for r in clean_internal)
    strata_counts: dict[str, Counter[str]] = defaultdict(Counter)
    evasion_counts: dict[str, Counter[str]] = defaultdict(Counter)
    fold_summary: dict[str, dict[str, int]] = {}
    for f in range(5):
        f_rows = [r for r in clean_internal if r["fold"] == f]
        fold_summary[str(f)] = {
            "total": len(f_rows),
            "malicious": sum(1 for r in f_rows if r["label"] == 1),
            "benign": sum(1 for r in f_rows if r["label"] == 0),
            "npm_mal": sum(1 for r in f_rows if r["ecosystem"] == "npm" and r["label"] == 1),
            "pypi_mal": sum(1 for r in f_rows if r["ecosystem"] == "pypi" and r["label"] == 1),
            "npm_mal_hooks": sum(
                1 for r in f_rows if r["ecosystem"] == "npm" and r["label"] == 1 and r["tac_graph"]["raw_stats"]["n_hooks"] > 0
            ),
            "pypi_mal_hooks": sum(
                1 for r in f_rows if r["ecosystem"] == "pypi" and r["label"] == 1 and r["tac_graph"]["raw_stats"]["n_hooks"] > 0
            ),
            "npm_mal_clusters": len({r["cluster_id"] for r in f_rows if r["ecosystem"] == "npm" and r["label"] == 1}),
            "pypi_mal_clusters": len({r["cluster_id"] for r in f_rows if r["ecosystem"] == "pypi" and r["label"] == 1}),
            "mal_clusters": len({r["cluster_id"] for r in f_rows if r["label"] == 1}),
            "ben_clusters": len({r["cluster_id"] for r in f_rows if r["label"] == 0}),
            "hard_benign": sum(1 for r in f_rows if r["strata"]["is_hard_benign"]),
        }
    for r in clean_internal:
        tag = "mal" if r["label"] == 1 else "ben"
        for s_k, s_v in r["strata"].items():
            if s_v:
                strata_counts[tag][s_k] += 1
        for e_k, e_v in r["evasion_subtypes"].items():
            if e_v:
                evasion_counts[tag][e_k] += 1

    def _sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            while ch := fh.read(1048576):
                h.update(ch)
        return h.hexdigest()

    max_nodes_seen = max((len(r["tac_graph"]["node_types"]) for r in clean_internal), default=0)
    npm_mal_rows = [r for r in clean_internal if r["ecosystem"] == "npm" and r["label"] == 1]
    pypi_mal_rows = [r for r in clean_internal if r["ecosystem"] == "pypi" and r["label"] == 1]
    zero_sink_mal_rows = [
        r for r in clean_internal if r["label"] == 1 and not r["static_rule_flags"]["has_sensitive_cap"]
    ]

    summary = {
        "contract_version": "v1.3",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "zero_gpu": True,
        "omcbench_zero_overlap_verified": True,
        "fold_cluster_disjoint_verified": True,
        "max_pkgs_per_cluster_cap": args.max_pkgs_per_cluster,
        "omcbench_stats": {
            "total_packages": len(omc_records),
            "by_ecosystem_label": dict(Counter(f"{r['ecosystem']}_{r['label']}" for r in omc_records)),
            "total_file_records": sum(r["file_records_count"] for r in omc_records),
            "file_labels_matched_parquet": sum(r["file_labels_matched"] for r in omc_records),
            "omcbench_frozen_path": str(omc_out_path),
            "omcbench_frozen_bytes": omc_out_path.stat().st_size,
            "omcbench_frozen_sha256": _sha256_file(omc_out_path),
        },
        "raw_and_purge_counts": {
            "raw_internal_parsed": len(raw_internal),
            "parse_errors_by_source": dict(parse_err_counts),
            "empty_stubs_dropped_by_source": dict(stub_dropped),
            "zero_evidence_mal_stubs_dropped_by_source": dict(zero_evidence_mal_dropped),
            "empty_stub_rate": round(sum(stub_dropped.values()) / max(1, len(raw_internal)), 6),
            "omcbench_purged_by_key": dict(purged_by_key),
            "omcbench_purged_by_source": dict(purged_by_source),
            "uncapped_clean_internal_total": uncapped_clean_internal_total,
            "cluster_cap_dropped_by_label": dict(cluster_cap_dropped_by_label),
            "clean_internal_total": len(clean_internal),
        },
        "clean_corpus_stats": {
            "by_source": dict(by_source),
            "by_ecosystem_label": dict(by_eco_lab),
            "malicious_clusters_total": len(mal_clu_counts),
            "benign_clusters_total": len(ben_clu_counts),
            "max_mal_cluster_id": max_mal_clu,
            "max_mal_cluster_count": max_mal_cnt,
            "max_mal_cluster_share": max_mal_share,
            "max_ben_cluster_id": max_ben_clu,
            "max_ben_cluster_count": max_ben_cnt,
            "max_ben_cluster_share": max_ben_share,
            "top10_mal_cluster_sizes": [c for _, c in mal_clu_counts.most_common(10)],
            "max_nodes_per_pkg_observed": max_nodes_seen,
            "npm_mal_trigger_hook_pct": round(
                100.0 * sum(1 for r in npm_mal_rows if r["tac_graph"]["raw_stats"]["n_hooks"] > 0) / max(1, len(npm_mal_rows)),
                2,
            ),
            "pypi_mal_trigger_hook_pct": round(
                100.0 * sum(1 for r in pypi_mal_rows if r["tac_graph"]["raw_stats"]["n_hooks"] > 0) / max(1, len(pypi_mal_rows)),
                2,
            ),
            "mal_zero_sink_count": len(zero_sink_mal_rows),
            "strata_counts": {k: dict(v) for k, v in strata_counts.items()},
            "evasion_subtype_counts": {k: dict(v) for k, v in evasion_counts.items()},
            "folds": fold_summary,
            "frozen_jsonl_path": str(frozen_path),
            "frozen_jsonl_bytes": frozen_path.stat().st_size,
            "frozen_jsonl_sha256": _sha256_file(frozen_path),
            "benign_val_files_count": benign_cal_rows_count,
            "benign_val_files_by_source": dict(benign_val_by_source),
            "benign_val_files_trigger_hook_pct": round(
                100.0 * benign_val_hook_count / max(1, benign_cal_rows_count),
                2,
            ),
            "benign_val_files_path": str(ben_val_files_path),
            "benign_val_files_bytes": ben_val_files_path.stat().st_size,
            "benign_val_files_sha256": _sha256_file(ben_val_files_path),
        },
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.summary_json} ({args.summary_json.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
