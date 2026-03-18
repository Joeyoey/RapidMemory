# RapidMemory

RapidMemory is a local, CPU-first lexical retrieval tool for chat memory, code search, and large directory search.

It takes a natural-language query, turns it into a small batch of targeted `grep` and `glob` calls, expands the best matches with focused reads, and returns grounded `path:line` evidence. The hot path is lexical-first and deterministic. Semantic search is optional and off by default.

## What It Does

- Searches local folders without requiring a vector database on the hot path
- Uses parallel lexical probes instead of one broad keyword search
- Expands top hits with cached line-window reads
- Returns grounded excerpts in `relative/path:line: content` form
- Works well for:
  - chat memory stored in markdown or text files
  - codebase search
  - noisy logs and mixed document folders
- Runs on consumer CPUs with a small local footprint

## Retrieval Strategy

RapidMemory uses a lexical-first retrieval loop:

1. Distill the query into high-signal probes.
2. Route those probes to focused file globs.
3. Run parallel `grep` searches.
4. Rank the hits for answer-line quality.
5. Run a deeper lexical recovery pass if first-pass hits are sparse.
6. Expand the top hits with direct line-window reads.
7. Return grounded excerpts.

The default runtime does not require a planner model.

## Requirements

- Python `3.10+`
- `ripgrep` (`rg`) on `PATH`

Optional:

- `ollama` if you want to use the optional tiny probe planner workflow later

## Install

Core install:

```bash
python -m pip install -e .
```

Optional semantic extras:

```bash
python -m pip install -e .[semantic]
```

## Quick Start

Search a local memory folder:

```bash
remember swe-grep "Who flagged token budget regressions in long sessions?" --project-root . --directory .
```

Search a codebase:

```bash
remember swe-grep "Where is the persistent cache directory configured?" --project-root . --directory . --include-glob "**/*.py"
```

Search a large mixed folder:

```bash
remember swe-grep "What authentication mode is enabled?" --project-root . --directory C:/Users/johns/Downloads
```

Run the smoke test:

```bash
python scripts/smoke_swe_grep.py "Where is the persistent cache directory configured?" --project-root . --directory . --include-glob "**/*.py"
```

Run the benchmark script:

```bash
python scripts/benchmark_search.py --project-root . --directory . --query "Who proposed moving ingestion to async workers?" --query "Where is the persistent cache directory configured?"
```

## CLI

Main commands:

- `remember swe-grep`
  - lexical-first grounded retrieval for memory, code, and generic directories
- `remember query`
  - multi-turn query path with the broader subagent loop
- `remember inspect-planner`
  - inspect a trained probe planner JSON
- `remember build-index`
  - optional semantic index build path

Show help:

```bash
remember --help
remember swe-grep --help
```

## Output

RapidMemory returns:

- a short summary
- runtime facts
- grounded excerpts

Example excerpt:

```text
src/remember_subagent/config.py:29:    cache_dir: Path = Field(default=Path("data/cache"))
```

## Optional Tiny Planner

RapidMemory can optionally use a tiny probe planner to rerank lexical probes before search.

Train the planner:

```bash
python scripts/train_probe_planner.py --project-root . --suite-file benchmarks/hard_suites.json --output data/cache/probe_planner.json
```

Use it during retrieval:

```bash
remember swe-grep "Which supported baud rates can SWITCH_BAUD_RATE_REQ ask for?" --project-root . --directory C:/Users/johns/Downloads/nrf_sniffer_for_bluetooth_le_4.1.1 --probe-planner-path data/cache/probe_planner.json --probe-planner-blend 0.5
```

The planner is optional. The default behavior remains lexical-first.

## Repository Layout

- `src/remember_subagent/`
  - runtime code
- `scripts/benchmark_search.py`
  - benchmark helper
- `scripts/smoke_swe_grep.py`
  - smoke test for the main retrieval path
- `scripts/train_probe_planner.py`
  - optional tiny planner trainer
- `benchmarks/hard_suites.json`
  - compact benchmark suite for planner training and regression checks
- `memory/`
  - sample memory files

## Local Generated Files

RapidMemory creates local cache and experiment data during use. These are ignored by default:

- `data/`
- `artifacts/`
- local experiment markdown files

Those files do not need to be committed for normal use.

## Notes

- The hot path is lexical-first by design.
- Semantic search is optional and not required for the main runtime.
- Current defaults favor grounded answer quality while staying well under interactive latency on CPU.
