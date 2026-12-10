"""Unit tests for Stage 5 zero-ULP manuscript, citation, and highlight audit."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from verify_manuscript_numbers import audit_manuscript


def test_manuscript_zero_ulp_and_citations() -> None:
    root = Path(__file__).resolve().parents[1]
    res = audit_manuscript(root)
    assert res["status"] == "PASS"
    assert res["frozen_v13_files_verified"] == 7
    assert res["numeric_cells_verified_0_ulp"] >= 215
    assert res["citations_verified_1to1"] == 20
    assert all(ln <= 85 for ln in res["highlight_bullet_lengths"])
