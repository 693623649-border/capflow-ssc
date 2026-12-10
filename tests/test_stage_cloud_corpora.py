"""Unit tests for 0-GPU cloud corpus staging & safe archive inspection (`stage_cloud_corpora.py`)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "stage_cloud_corpora.py"
_SPEC = importlib.util.spec_from_file_location("stage_cloud_corpora", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
stage_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["stage_cloud_corpora"] = stage_mod
_SPEC.loader.exec_module(stage_mod)


def test_normalize_and_verify_md5(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    payload = b"capflow-ssc-test-payload"
    p.write_bytes(payload)
    exp = hashlib.md5(payload).hexdigest()

    res_ok = stage_mod.verify_file_md5(p, f"md5:{exp.upper()}")
    assert res_ok["md5"] == exp
    assert res_ok["md5_match"] is True
    assert res_ok["bytes"] == len(payload)

    res_bad = stage_mod.verify_file_md5(p, "0" * 32)
    assert res_bad["md5_match"] is False


def test_parse_zip_eocd_tail_and_zip_safe(tmp_path: Path) -> None:
    zpath = tmp_path / "synthetic.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("malicious/pkg_a/package.json", '{"name":"a"}')
        zf.writestr("malicious/pkg_a/index.js", "console.log(1)")
        zf.writestr("benign/pkg_b/index.js", "module.exports = 1")

    raw = zpath.read_bytes()
    eocd = stage_mod.parse_zip_eocd_tail(raw[-65536:], head_bytes=raw[:4096])
    assert eocd["looks_like_zip"] is True
    assert eocd["eocd_found"] is True
    assert eocd["total_entries"] == 3
    assert eocd["tail_cd_entries_parsed"] == 3
    assert eocd["tail_cd_encrypted_entries"] == 0
    assert eocd["tail_top_dirs"] == {"malicious": 2, "benign": 1}

    zinfo = stage_mod.inspect_zip_safe(zpath)
    assert zinfo["file_count"] == 3
    assert zinfo["encrypted_entries"] == 0
    assert zinfo["top_dirs_top25"] == {"malicious": 2, "benign": 1}
    assert zinfo["second_dirs_top30"]["malicious/pkg_a"] == 2
    assert zinfo["extension_counts_top20"][".js"] == 2


def test_zenodo_21414060_benign_guard_and_jsonl_scanner(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="B-P5R-1"):
        stage_mod.enforce_zenodo_21414060_benign_guard(["dedup_malicious_packages_satadog.jsonl"])
    with pytest.raises(ValueError, match="B-P5R-1"):
        stage_mod.enforce_zenodo_21414060_benign_guard(["malicious_packages_satadog.jsonl"])
    stage_mod.enforce_zenodo_21414060_benign_guard(["packages_with_all_scripts.jsonl"])

    jpath = tmp_path / "packages_with_all_scripts.jsonl"
    records = [
        {"name": "@acme/tool-a", "scripts": {"preinstall": "node build.js", "test": "jest"}},
        {"name": "@acme/tool-b", "scripts": {"build": "tsc"}},
        {"name": "plain-pkg", "scripts": {"postinstall": "node install.js"}},
    ]
    jpath.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    stats = stage_mod.inspect_zenodo_21414060_jsonl(jpath)
    assert stats["total_lines"] == 3
    assert stats["json_parse_errors"] == 0
    assert stats["unique_package_names"] == 3
    assert stats["unique_scoped_packages"] == 2
    assert stats["unique_scopes_count"] == 1
    assert stats["top_scopes_15"]["@acme"] == 2
    assert stats["records_with_lifecycle_hooks"] == 2
    assert "node build.js" not in json.dumps(stats)


def test_inspect_tar_gz_safe_and_omcbench_repo(tmp_path: Path) -> None:
    tpath = tmp_path / "malicious_2134.tar.gz"
    with tarfile.open(tpath, "w:gz") as tf:
        for path, body in (
            ("pkg_one/setup.py", b"print('x')"),
            ("pkg_one/mod/helper.py", b"import os"),
            ("pkg_two/setup.py", b"print('y')"),
        ):
            ti = tarfile.TarInfo(name=path)
            ti.size = len(body)
            tf.addfile(ti, io.BytesIO(body))

    tinfo = stage_mod.inspect_tar_gz_safe(tpath)
    assert tinfo["file_count"] == 3
    assert tinfo["unique_top_dirs"] == 2
    assert tinfo["top_dirs_top20"] == {"pkg_one": 2, "pkg_two": 1}
    assert tinfo["extension_counts_top20"][".py"] == 3

    repo = tmp_path / "omcbench"
    (repo / "data").mkdir(parents=True)
    (repo / "packages").mkdir(parents=True)
    (repo / "LICENSE").write_text("BSD 2-Clause License\n", encoding="utf-8")
    (repo / "data" / "labels.csv").write_text("pkg,file,label\np1,a.py,1\n", encoding="utf-8")
    (repo / "packages" / "a.py").write_text("SECRET_RAW_CODE = 123\n", encoding="utf-8")

    repo_info = stage_mod.inspect_omcbench_repo(repo)
    assert repo_info["license_first_line"] == "BSD 2-Clause License"
    assert repo_info["subdir_file_counts"]["data"] == 1
    assert repo_info["subdir_file_counts"]["packages"] == 1
    assert repo_info["zip_stats"] == {"zip_count": 0, "encrypted_zips": 0}
    assert repo_info["manifest_summaries"][0]["rows"] == 1
    assert "SECRET_RAW_CODE" not in json.dumps(repo_info)
