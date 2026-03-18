from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

try:
    from remember_subagent.config import RememberConfig
    from remember_subagent.probe_planner import FastProbePlanner
    from remember_subagent.subagent import RememberSubagent
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from remember_subagent.config import RememberConfig
    from remember_subagent.probe_planner import FastProbePlanner
    from remember_subagent.subagent import RememberSubagent


async def _label_probe(agent: RememberSubagent, query: str, probe: str, expected_any: list[str]) -> bool:
    query_mode = agent._query_mode(query)
    if query_mode == "memory":
        path_globs = ["memory/*.md"]
    elif query_mode == "code":
        path_globs = [glob for glob in agent._code_path_globs(query=query, planned_calls=2) if glob]
    else:
        path_globs = [glob for glob in agent._generic_path_globs(query=query, planned_calls=2) if glob]
    if not path_globs:
        path_globs = [None]

    expected = [value.lower() for value in expected_any]
    for path_glob in path_globs:
        result = await agent.tools.grep(pattern=probe, path_glob=path_glob, limit=40)
        haystack = result.lower()
        if any(value in haystack for value in expected):
            return True
    return False


async def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny lexical probe planner")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--suite-file", type=Path, default=Path("benchmarks/hard_suites.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    suites = json.loads(args.suite_file.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []

    for suite in suites.values():
        directory = Path(str(suite["directory"]))
        cfg = RememberConfig(memory_root=directory, search_root=directory, planner_enabled=False, semantic_search_enabled=False)
        agent = RememberSubagent(cfg, project_root=args.project_root.resolve())
        for item in suite["queries"]:
            query = str(item["query"])
            expected_any = [str(value) for value in item["expected_any"]]
            query_mode = agent._query_mode(query)
            probes = agent._distill_lexical_probes(query, limit=24)
            for probe in probes:
                label = await _label_probe(agent=agent, query=query, probe=probe, expected_any=expected_any)
                rows.append(
                    {
                        "query": query,
                        "probe": probe,
                        "query_mode": query_mode,
                        "label": 1 if label else 0,
                    }
                )

    planner = FastProbePlanner.train(rows)
    planner.save(args.output)
    summary = {
        "rows": len(rows),
        "positives": sum(int(row["label"]) for row in rows),
        "output": str(args.output),
        "top_weights": planner.describe(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
