from __future__ import annotations

import fnmatch
from pathlib import Path


def iter_markdown_files(root: Path):
    for path in root.rglob("*.md"):
        if path.is_file():
            yield path


def iter_search_files(root: Path, include_globs: list[str], exclude_globs: list[str]):
    for path in root.rglob("*"):
        if not path.is_file():
            continue

        rel = path.relative_to(root).as_posix()
        if exclude_globs and any(fnmatch.fnmatch(rel, pattern) for pattern in exclude_globs):
            continue
        if include_globs and not any(fnmatch.fnmatch(rel, pattern) for pattern in include_globs):
            continue
        yield path


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not text.strip():
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def locate_line_span(content: str, snippet: str) -> tuple[int, int]:
    if not snippet:
        return (1, 1)
    idx = content.find(snippet[: min(80, len(snippet))])
    if idx < 0:
        return (1, min(20, content.count("\n") + 1))

    start_line = content[:idx].count("\n") + 1
    line_count = max(1, snippet.count("\n") + 1)
    return (start_line, start_line + line_count - 1)
