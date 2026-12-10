"""Unit tests for Paper 5R (`CapFlow-SSC v1.3`) publication figure generator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

PLOT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "plot_paper5r_figures.py"
SPEC = importlib.util.spec_from_file_location("plot_paper5r_figures", PLOT_PATH)
assert SPEC is not None and SPEC.loader is not None
PLOT_MOD = importlib.util.module_from_spec(SPEC)
sys.modules["plot_paper5r_figures"] = PLOT_MOD
SPEC.loader.exec_module(PLOT_MOD)


def test_generate_all_paper5r_figures_from_frozen_5seed_summary(tmp_path: Path) -> None:
    summary_path = Path(__file__).resolve().parents[1] / "results" / "stage4_v13_5seed_summary.json"
    assert summary_path.is_file()
    saved = PLOT_MOD.generate_all_figures(summary_path, tmp_path, ["pdf", "png"])
    assert len(saved) == 6
    for p in saved:
        assert p.is_file()
        assert p.stat().st_size > 8_000
