from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from .config import RememberConfig
from .probe_planner import FastProbePlanner
from .subagent import RememberSubagent

app = typer.Typer(help="Remember subagent CLI")


def _merge_globs(user_values: list[str] | None, defaults: list[str]) -> list[str]:
    merged: list[str] = []
    for value in [*(defaults or []), *(user_values or [])]:
        if value and value not in merged:
            merged.append(value)
    return merged


def _print_result(result) -> None:
    typer.echo("Summary:\n" + result.summary)
    if result.key_facts:
        typer.echo("\nKey facts:")
        for fact in result.key_facts:
            typer.echo(f"- {fact}")

    if result.excerpts:
        typer.echo("\nExcerpts:")
        for excerpt in result.excerpts[:5]:
            typer.echo(f"- {excerpt}")


@app.command("build-index")
def build_index(
    project_root: Path = typer.Option(Path("."), help="Project root"),
    memory_root: Path = typer.Option(Path("."), help="Root directory to ingest for indexing"),
    embedding_model: str = typer.Option(
        "sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model id (use an ungated model unless you have HF access)",
    ),
    include_glob: list[str] | None = typer.Option(None, help="Include glob(s), e.g. **/*.py (repeatable)"),
    exclude_glob: list[str] | None = typer.Option(None, help="Exclude glob(s), e.g. .venv/** (repeatable)"),
):
    cfg = RememberConfig(
        memory_root=memory_root,
        search_root=memory_root,
        embedding_model=embedding_model,
        include_globs=_merge_globs(include_glob, RememberConfig().include_globs),
        exclude_globs=_merge_globs(exclude_glob, RememberConfig().exclude_globs),
    )
    agent = RememberSubagent(cfg, project_root=project_root.resolve())
    n = agent.index.build(
        memory_root=agent.config.memory_root,
        chunk_size=agent.config.chunk_size_chars,
        overlap=agent.config.chunk_overlap_chars,
        include_globs=agent.config.include_globs,
        exclude_globs=agent.config.exclude_globs,
    )
    typer.echo(f"Indexed chunks: {n}")


@app.command("query")
def query_memory(
    query: str,
    project_root: Path = typer.Option(Path("."), help="Project root"),
    directory: Path = typer.Option(
        Path("."),
        "--directory",
        "--memory-root",
        help="Root directory for index/search scope",
    ),
    model: str = typer.Option("smollm2:135m", help="Ollama model name"),
    embedding_model: str = typer.Option(
        "sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model id used for retrieval index and semantic search",
    ),
    token_limit: int = typer.Option(
        15000,
        "--token-limit",
        "--max-tokens",
        help="Output token budget",
    ),
    depth: int | None = typer.Option(None, help="Depth rounds"),
    include_glob: list[str] | None = typer.Option(None, help="Include glob(s), repeatable"),
    exclude_glob: list[str] | None = typer.Option(None, help="Exclude glob(s), repeatable"),
):
    cfg = RememberConfig(
        memory_root=directory,
        search_root=directory,
        llm_model=model,
        embedding_model=embedding_model,
        include_globs=_merge_globs(include_glob, RememberConfig().include_globs),
        exclude_globs=_merge_globs(exclude_glob, RememberConfig().exclude_globs),
    )
    agent = RememberSubagent(cfg, project_root=project_root.resolve())

    result = asyncio.run(agent.remember(query=query, max_tokens=token_limit, depth=depth))
    _print_result(result)


@app.command("swe-grep")
def swe_grep(
    query: str,
    project_root: Path = typer.Option(Path("."), help="Project root"),
    directory: Path = typer.Option(
        Path("."),
        "--directory",
        "--memory-root",
        help="Root directory for lexical + semantic search scope",
    ),
    model: str = typer.Option("smollm2:135m", help="Ollama model name"),
    embedding_model: str = typer.Option(
        "sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model id used for retrieval index and semantic search",
    ),
    token_limit: int = typer.Option(
        15000,
        "--token-limit",
        "--max-tokens",
        help="Output token budget",
    ),
    include_glob: list[str] | None = typer.Option(None, help="Include glob(s), repeatable"),
    exclude_glob: list[str] | None = typer.Option(None, help="Exclude glob(s), repeatable"),
    probe_planner_path: Path | None = typer.Option(None, help="Path to a trained probe-planner JSON"),
    probe_planner_blend: float = typer.Option(0.0, help="Blend weight for learned probe ranking"),
):
    cfg = RememberConfig(
        memory_root=directory,
        search_root=directory,
        llm_model=model,
        embedding_model=embedding_model,
        include_globs=_merge_globs(include_glob, RememberConfig().include_globs),
        exclude_globs=_merge_globs(exclude_glob, RememberConfig().exclude_globs),
        probe_planner_path=probe_planner_path,
        probe_planner_blend=probe_planner_blend,
    )
    agent = RememberSubagent(cfg, project_root=project_root.resolve())

    result = asyncio.run(agent.remember_swe_grep(query=query, max_tokens=token_limit))
    _print_result(result)


@app.command("inspect-planner")
def inspect_planner(
    planner_path: Path = typer.Argument(..., help="Path to a trained probe planner JSON"),
):
    planner = FastProbePlanner.load(planner_path)
    typer.echo("Top weights:")
    for name, weight in planner.describe():
        typer.echo(f"- {name}: {weight:.4f}")


if __name__ == "__main__":
    app()
