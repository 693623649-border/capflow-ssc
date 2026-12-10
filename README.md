# CapFlow-SSC (`v1.3`): Trigger-Anchored Capability-Flow Graphs & In-Context File MIL

Official code, frozen split-lock contracts, unit tests, figure scripts, and 5-seed evaluation summaries for:

> **CapFlow-SSC: Trigger-Anchored Capability-Flow Graphs, Multi-Scale Injective Readout, and In-Context File Localization for Cross-Ecosystem Software Supply-Chain Malware Detection**
> Xingqi Wang (ORCID: [0009-0009-6620-4333](https://orcid.org/0009-0009-6620-4333))
> Key Laboratory of Mathematics and Information Networks (Beijing University of Posts and Telecommunications), Ministry of Education, China

## Security & Data Hygiene Notice

To prevent redistribution of live malicious `npm` / `PyPI` archives, **this repository contains zero raw malicious packages or binaries**. All experiments are deterministically reproducible from the cited public benchmarks (`NPMStudy` Figshare 31869370, `Zenodo 20814365`, `Zenodo 21414060`, `DataDog GuardDog`, and `OMCBench`) using `scripts/freeze_capflow_corpus.py` and the locked split contract `configs/pilot_split_lock.json`.

## Repository Layout

- `src/capflow_ssc/` — Identifier-free cross-language `TAC-Graph` extractor (`tac_graph.py`) and 304,911-parameter `CapFlow-SSC` / capacity-matched baseline architectures (`models.py`).
- `configs/pilot_split_lock.json` — Pre-registered split contract, cluster caps, and evaluation gates.
- `scripts/` — Corpus freezing & triple-key `OMCBench` decontamination (`freeze_capflow_corpus.py`), 6-arm training & evaluation (`train_capflow_pilot.py`), 5-seed dual-view aggregator (`aggregate_stage4_v13_5seeds.py`), publication figures (`plot_paper5r_figures.py`), and 0-ULP manuscript verifier (`verify_manuscript_numbers.py`).
- `tests/` — Deterministic unit tests (`pytest`).
- `results/` — Frozen 5-seed summary JSON (`stage4_v13_5seed_summary.json`), corpus lock summary (`capflow_v13_split_lock_summary.json`), and per-seed metric receipts (`Seeds 42..46`).
- `figures/final/` — Publication-ready figures (PDF & 300-DPI PNG).

## Quick Verification

```bash
uv sync
pytest -q tests
```

## License

MIT License (see `LICENSE`).
