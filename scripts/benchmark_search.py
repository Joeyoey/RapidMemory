from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
from pathlib import Path

try:
    from remember_subagent.config import RememberConfig
    from remember_subagent.subagent import RememberSubagent
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from remember_subagent.config import RememberConfig
    from remember_subagent.subagent import RememberSubagent


def _extract_int(pattern: str, text: str) -> int | None:
    match = re.search(pattern, text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _merge_globs(user_values: list[str] | None, defaults: list[str]) -> list[str]:
    merged: list[str] = []
    for value in [*(defaults or []), *(user_values or [])]:
        if value and value not in merged:
            merged.append(value)
    return merged


async def _run_query(agent: RememberSubagent, query: str, token_limit: int) -> dict[str, object]:
    result = await agent.remember_swe_grep(query=query, max_tokens=token_limit)
    key_facts = result.key_facts or []
    stats_line = next((fact for fact in key_facts if str(fact).startswith("stats:")), "")
    elapsed_ms = _extract_int(r"elapsed_ms=(\d+)", str(stats_line)) if stats_line else None
    lexical_hits = _extract_int(r"lexical_hits=(\d+)", str(stats_line)) if stats_line else None
    lexical_parallel_calls = _extract_int(r"lexical_parallel_calls=(\d+)", str(stats_line)) if stats_line else None
    semantic_hits = _extract_int(r"semantic_hits=(\d+)", str(stats_line)) if stats_line else None
    deterministic_fast_path = any("deterministic_fast_path:" in str(fact) for fact in key_facts)
    grounded_excerpt_count = sum(1 for excerpt in (result.excerpts or []) if re.search(r"[^:\n]+:\d+:", str(excerpt)))
    return {
        "query": query,
        "elapsed_ms": elapsed_ms,
        "lexical_hits": lexical_hits,
        "lexical_parallel_calls": lexical_parallel_calls,
        "semantic_hits": semantic_hits,
        "deterministic_fast_path": deterministic_fast_path,
        "grounded_excerpt_count": grounded_excerpt_count,
        "summary": result.summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark swe-grep retrieval latency and grounding quality")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--model", default="smollm2:135m")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--token-limit", type=int, default=12000)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--include-glob", action="append", default=None)
    parser.add_argument("--exclude-glob", action="append", default=None)
    parser.add_argument("--query", action="append", required=True)
    args = parser.parse_args()

    cfg = RememberConfig(
        memory_root=args.directory,
        search_root=args.directory,
        llm_model=args.model,
        embedding_model=args.embedding_model,
        include_globs=_merge_globs(args.include_glob, RememberConfig().include_globs),
        exclude_globs=_merge_globs(args.exclude_glob, RememberConfig().exclude_globs),
    )
    agent = RememberSubagent(cfg, project_root=args.project_root.resolve())

    rows: list[dict[str, object]] = []
    for _ in range(max(1, args.repeat)):
        for query in args.query:
            rows.append(asyncio.run(_run_query(agent=agent, query=query, token_limit=args.token_limit)))

    elapsed_values = [int(row["elapsed_ms"]) for row in rows if isinstance(row.get("elapsed_ms"), int)]
    grounded_values = [int(row["grounded_excerpt_count"]) for row in rows]
    summary = {
        "runs": len(rows),
        "median_elapsed_ms": int(statistics.median(elapsed_values)) if elapsed_values else None,
        "min_elapsed_ms": min(elapsed_values) if elapsed_values else None,
        "max_elapsed_ms": max(elapsed_values) if elapsed_values else None,
        "avg_grounded_excerpts": round(sum(grounded_values) / len(grounded_values), 2) if grounded_values else 0.0,
        "rows": rows,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
