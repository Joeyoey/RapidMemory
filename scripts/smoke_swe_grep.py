from __future__ import annotations

import argparse
import asyncio
import re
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


def _extract_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _merge_globs(user_values: list[str] | None, defaults: list[str]) -> list[str]:
    merged: list[str] = []
    for value in [*(defaults or []), *(user_values or [])]:
        if value and value not in merged:
            merged.append(value)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test swe-grep behavior through the production subagent path")
    parser.add_argument("query")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--directory", type=Path, default=Path("."))
    parser.add_argument("--model", default="smollm2:135m")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--token-limit", type=int, default=12000)
    parser.add_argument("--include-glob", action="append", default=None)
    parser.add_argument("--exclude-glob", action="append", default=None)
    parser.add_argument("--min-tool-calls", type=int, default=1)
    parser.add_argument("--min-lexical-parallel", type=int, default=5)
    parser.add_argument("--min-avg-parallel", type=float, default=1.2)
    parser.add_argument("--min-max-parallel", type=int, default=2)
    parser.add_argument("--max-elapsed-ms", type=int, default=None)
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

    result = asyncio.run(agent.remember_swe_grep(query=args.query, max_tokens=args.token_limit))

    failures: list[str] = []
    summary = (result.summary or "").strip()
    if not summary:
        failures.append("empty summary")

    key_facts = result.key_facts or []
    stats_line = next((fact for fact in key_facts if str(fact).startswith("stats:")), "")
    runtime_line = next((fact for fact in key_facts if "runtime:" in str(fact)), "")
    deterministic_fast_path = any("deterministic_fast_path:" in str(fact) for fact in key_facts)

    if not stats_line:
        failures.append("missing swe-grep stats fact")
    if not runtime_line and not deterministic_fast_path:
        failures.append("missing runtime tool-call stats fact")

    tool_calls = _extract_int(r"tool_calls=(\d+)", str(runtime_line)) if runtime_line else None
    if tool_calls is None and not deterministic_fast_path:
        failures.append("unable to parse tool_calls")
    elif tool_calls is not None and tool_calls < args.min_tool_calls:
        failures.append(f"tool_calls below threshold: {tool_calls} < {args.min_tool_calls}")

    avg_parallel = _extract_float(r"avg_parallel_calls=([0-9]+(?:\.[0-9]+)?)", str(runtime_line)) if runtime_line else None
    if avg_parallel is None and not deterministic_fast_path:
        failures.append("unable to parse avg_parallel_calls")
    elif avg_parallel is not None and avg_parallel < args.min_avg_parallel:
        failures.append(
            f"avg_parallel_calls below threshold: {avg_parallel:.2f} < {args.min_avg_parallel:.2f}"
        )

    max_parallel = _extract_int(r"max_parallel_calls=(\d+)", str(runtime_line)) if runtime_line else None
    if max_parallel is None and not deterministic_fast_path:
        failures.append("unable to parse max_parallel_calls")
    elif max_parallel is not None and max_parallel < args.min_max_parallel:
        failures.append(f"max_parallel_calls below threshold: {max_parallel} < {args.min_max_parallel}")

    elapsed_ms = _extract_int(r"elapsed_ms=(\d+)", str(runtime_line)) if runtime_line else None
    if elapsed_ms is None and stats_line:
        elapsed_ms = _extract_int(r"elapsed_ms=(\d+)", str(stats_line))
    if elapsed_ms is None:
        failures.append("unable to parse elapsed_ms")
    elif args.max_elapsed_ms is not None and elapsed_ms > args.max_elapsed_ms:
        failures.append(f"elapsed_ms above threshold: {elapsed_ms} > {args.max_elapsed_ms}")

    lexical_hits = _extract_int(r"lexical_hits=(\d+)", str(stats_line)) if stats_line else None
    if lexical_hits is None:
        failures.append("unable to parse lexical_hits")
    lexical_parallel = _extract_int(r"lexical_parallel_calls=(\d+)", str(stats_line)) if stats_line else None
    if lexical_parallel is None:
        failures.append("unable to parse lexical_parallel_calls")
    elif lexical_parallel < args.min_lexical_parallel:
        failures.append(
            f"lexical_parallel_calls below threshold: {lexical_parallel} < {args.min_lexical_parallel}"
        )

    excerpts = [str(x).strip() for x in (result.excerpts or []) if str(x).strip()]
    if not excerpts:
        failures.append("no evidence excerpts returned")
    elif not any(re.search(r"[^:\n]+:\d+:", excerpt) for excerpt in excerpts):
        failures.append("excerpts are not grounded with path:line evidence")

    print("swe-grep smoke")
    print(f"summary_non_empty={bool(summary)}")
    print(f"deterministic_fast_path={deterministic_fast_path}")
    print(f"tool_calls={tool_calls}")
    print(f"avg_parallel_calls={avg_parallel}")
    print(f"max_parallel_calls={max_parallel}")
    print(f"elapsed_ms={elapsed_ms}")
    print(f"lexical_parallel_calls={lexical_parallel}")
    print(f"lexical_hits={lexical_hits}")
    print(f"excerpt_count={len(excerpts)}")
    print(f"summary={summary}")
    print(f"key_facts={key_facts}")
    print(f"excerpts={excerpts}")
    
    if failures:
        print("FAIL: " + "; ".join(failures))
        raise SystemExit(2)

    print("PASS")


if __name__ == "__main__":
    main()
