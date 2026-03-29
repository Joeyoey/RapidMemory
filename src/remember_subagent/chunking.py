from __future__ import annotations

import fnmatch
from pathlib import Path


def iter_markdown_files(root: Path):
    for path in root.rglob("*.md"):
        if path.is_file():
            yield path


def _glob_variants(pattern: str) -> list[str]:
    normalized = pattern.replace("\\", "/")
    variants = [normalized]
    if normalized.startswith("**/"):
        variants.append(normalized[3:])
    return variants


def _matches_any(path_text: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path_text, variant) for pattern in patterns for variant in _glob_variants(pattern))


def iter_search_files(root: Path, include_globs: list[str], exclude_globs: list[str]):
    for path in root.rglob("*"):
        if not path.is_file():
            continue

        rel = path.relative_to(root).as_posix()
        if exclude_globs and _matches_any(rel, exclude_globs):
            continue
        if include_globs and not _matches_any(rel, include_globs):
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
