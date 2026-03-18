from __future__ import annotations

import asyncio
import fnmatch
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import RememberConfig
from .chunking import iter_search_files
from .index_store import MemoryIndex


@dataclass
class CachedTextFile:
    rel_path: str
    path: Path
    lines: list[str]
    lower_lines: list[str]


class RememberTools:
    def __init__(self, config: RememberConfig, index: MemoryIndex):
        self.config = config
        self.index = index
        self._memory_cache: dict[str, CachedTextFile] | None = None
        self._search_file_cache: list[str] | None = None
        self._text_file_cache: dict[str, CachedTextFile] = {}
        self._cache_dir = self.config.cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _glob_variants(pattern: str | None) -> list[str]:
        if not pattern:
            return []
        normalized = pattern.replace("\\", "/")
        variants = [normalized]
        if normalized.startswith("**/"):
            variants.append(normalized[3:])
        return variants

    async def qmd_search(self, query: str, limit: int = 20, mode: str = "hybrid") -> str:
        mode_key = (mode or "hybrid").lower()
        use_semantic = mode_key in {"hybrid", "semantic"}
        use_lexical = mode_key in {"hybrid", "bm25", "lexical"}

        semantic = self.index.semantic_search(query, top_k=limit) if use_semantic else []
        lexical = self.index.bm25_search(query, top_k=limit) if use_lexical else []

        lines: list[str] = []
        seen: set[str] = set()

        for record, score in semantic + lexical:
            key = f"{record.file}:{record.start_line}:{record.end_line}"
            if key in seen:
                continue
            seen.add(key)
            preview = record.text.replace("\n", " ")[:220]
            display_path = self._display_path(Path(record.file))
            lines.append(f"{display_path}:{record.start_line}:{record.end_line} score={score:.4f} :: {preview}")
            if len(lines) >= limit:
                break

        if lines:
            return "\n".join(lines)
        if self.config.openclaw_enabled:
            return await self._openclaw_search(query=query, limit=limit)
        return "No results"

    async def _openclaw_search(self, query: str, limit: int) -> str:
        if not self.config.openclaw_endpoint:
            return "OpenClaw fallback enabled but no endpoint configured."
        return f"OpenClaw fallback TODO for {self.config.openclaw_endpoint}."

    def _resolve_path(self, path: str) -> Path:
        file_path = Path(path)
        if not file_path.is_absolute():
            file_path = (self.config.search_root / file_path).resolve()
        return file_path

    def _display_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.config.search_root.resolve()).as_posix()
        except Exception:
            return path.as_posix().replace("\\", "/")

    def _is_memory_glob(self, path_glob: str | None) -> bool:
        if not path_glob:
            return False
        normalized = path_glob.replace("\\", "/").lower()
        return normalized.startswith("memory/") and normalized.endswith(".md")

    def _ensure_memory_cache(self) -> dict[str, CachedTextFile]:
        if self._memory_cache is not None:
            return self._memory_cache

        cache: dict[str, CachedTextFile] = {}
        memory_root = (self.config.search_root / "memory").resolve()
        if memory_root.exists():
            for path in memory_root.rglob("*.md"):
                if not path.is_file():
                    continue
                rel_path = self._display_path(path)
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
                cache[rel_path] = CachedTextFile(
                    rel_path=rel_path,
                    path=path,
                    lines=lines,
                    lower_lines=[line.lower() for line in lines],
                )
        self._memory_cache = cache
        return cache

    def _search_cache_file(self) -> Path:
        root_key = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.config.search_root.resolve()))
        return self._cache_dir / f"search_surface_{root_key}.json"

    def _search_cache_signature(self) -> dict[str, object]:
        root = self.config.search_root.resolve()
        try:
            root_stat = root.stat()
            root_mtime_ns = int(root_stat.st_mtime_ns)
        except OSError:
            root_mtime_ns = 0
        return {
            "root": str(root),
            "root_mtime_ns": root_mtime_ns,
            "include_globs": list(self.config.include_globs),
            "exclude_globs": list(self.config.exclude_globs),
        }

    def _load_persistent_search_cache(self) -> list[str] | None:
        cache_file = self._search_cache_file()
        if not cache_file.exists():
            return None
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("signature") != self._search_cache_signature():
            return None
        files = payload.get("files")
        if not isinstance(files, list):
            return None
        return [str(item).replace("\\", "/") for item in files if item]

    def _save_persistent_search_cache(self, files: list[str]) -> None:
        cache_file = self._search_cache_file()
        payload = {
            "signature": self._search_cache_signature(),
            "files": files,
        }
        try:
            cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            return

    def _build_search_file_cache(self) -> list[str]:
        persisted = self._load_persistent_search_cache()
        if persisted is not None:
            return persisted

        root = self.config.search_root
        try:
            proc = subprocess.run(
                ["rg", "--files", "."],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                candidates = [
                    line.strip().replace("\\", "/").removeprefix("./").removeprefix(".\\")
                    for line in proc.stdout.splitlines()
                    if line.strip()
                ]
            else:
                candidates = []
        except FileNotFoundError:
            candidates = []

        if not candidates:
            candidates = [path.relative_to(root).as_posix() for path in iter_search_files(root, [], [])]

        filtered: list[str] = []
        seen: set[str] = set()
        for rel_path in candidates:
            if rel_path in seen:
                continue
            seen.add(rel_path)
            if not self._is_allowed_path(rel_path):
                continue
            filtered.append(rel_path)
        self._save_persistent_search_cache(filtered)
        return filtered

    def _ensure_search_file_cache(self) -> list[str]:
        if self._search_file_cache is None:
            self._search_file_cache = self._build_search_file_cache()
        return self._search_file_cache

    def _get_cached_file(self, path: str) -> CachedTextFile | None:
        cache = self._ensure_memory_cache()
        rel_path = path.replace("\\", "/")
        if rel_path in cache:
            return cache[rel_path]
        file_path = self._resolve_path(path)
        return cache.get(self._display_path(file_path))

    def _load_cached_text_file(self, path: str) -> CachedTextFile | None:
        rel_path = path.replace("\\", "/")
        memory_cached = self._get_cached_file(rel_path)
        if memory_cached is not None:
            return memory_cached

        if rel_path in self._text_file_cache:
            return self._text_file_cache[rel_path]

        file_path = self._resolve_path(rel_path)
        if not file_path.exists() or not file_path.is_file():
            return None

        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        cached = CachedTextFile(
            rel_path=self._display_path(file_path),
            path=file_path,
            lines=lines,
            lower_lines=[line.lower() for line in lines],
        )
        self._text_file_cache[cached.rel_path] = cached
        return cached

    def _parse_line_range(self, line_range: str) -> tuple[int, int]:
        if not line_range:
            return 1, 1
        cleaned = line_range.replace(" ", "")
        if ":" in cleaned:
            start_s, end_s = cleaned.split(":", 1)
        elif "-" in cleaned:
            start_s, end_s = cleaned.split("-", 1)
        else:
            start_s, end_s = cleaned, cleaned
        try:
            start = int(start_s)
            end = int(end_s)
        except ValueError:
            return 1, 1
        if end < start:
            start, end = end, start
        return max(1, start), max(1, end - start + 1)

    def _read_lines(self, path: Path, start_line: int, num_lines: int) -> str:
        all_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        start_idx = max(0, start_line - 1)
        end_idx = min(len(all_lines), start_idx + num_lines)
        snippet = all_lines[start_idx:end_idx]
        rel_path = self._display_path(path)
        header = f"path={rel_path} lines={start_idx + 1}:{max(start_idx + 1, end_idx)}"
        body = "\n".join(f"{rel_path}:{i + 1}: {line}" for i, line in enumerate(snippet, start=start_idx))
        return "\n".join([header, body]).strip()

    def _read_cached_lines(self, cached: CachedTextFile, start_line: int, num_lines: int) -> str:
        start_idx = max(0, start_line - 1)
        end_idx = min(len(cached.lines), start_idx + num_lines)
        snippet = cached.lines[start_idx:end_idx]
        header = f"path={cached.rel_path} lines={start_idx + 1}:{max(start_idx + 1, end_idx)}"
        body = "\n".join(
            f"{cached.rel_path}:{i + 1}: {line}" for i, line in enumerate(snippet, start=start_idx)
        )
        return "\n".join([header, body]).strip()

    def _is_allowed_path(self, rel_path: str, requested_glob: str | None = None) -> bool:
        exclude_patterns = [variant for pattern in self.config.exclude_globs for variant in self._glob_variants(pattern)]
        include_patterns = [variant for pattern in self.config.include_globs for variant in self._glob_variants(pattern)]
        requested_patterns = self._glob_variants(requested_glob)
        if exclude_patterns and any(fnmatch.fnmatch(rel_path, pattern) for pattern in exclude_patterns):
            return False
        if include_patterns and not any(fnmatch.fnmatch(rel_path, pattern) for pattern in include_patterns):
            return False
        if requested_patterns and not any(fnmatch.fnmatch(rel_path, pattern) for pattern in requested_patterns):
            return False
        return True

    async def memory_get(self, path: str, line_range: str) -> str:
        start_line, num_lines = self._parse_line_range(line_range)
        cached = self._get_cached_file(path)
        if cached is not None:
            return self._read_cached_lines(cached, start_line, num_lines)
        file_path = self._resolve_path(path)
        if not file_path.exists():
            return f"File not found: {path}"
        return self._read_lines(file_path, start_line, num_lines)

    def _cached_memory_grep(self, pattern: str, path_glob: str, limit: int) -> str:
        cache = self._ensure_memory_cache()
        regex_hints = ("\\d", "\\w", "\\s", "[", "]", "(", ")", "{", "}", "|", "^", "$")
        use_regex = any(hint in pattern for hint in regex_hints)
        try:
            rx = re.compile(pattern if use_regex else re.escape(pattern), re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)

        hits: list[str] = []
        for rel_path, cached in cache.items():
            if not any(fnmatch.fnmatch(rel_path, pattern) for pattern in self._glob_variants(path_glob)):
                continue
            for line_no, line in enumerate(cached.lines, start=1):
                if rx.search(line):
                    hits.append(f"{rel_path}:{line_no}:{line[:200]}")
                    if len(hits) >= limit:
                        return "\n".join(hits)
        return "\n".join(hits) if hits else "No hits"

    def _cached_surface_grep(self, pattern: str, path_glob: str | None, limit: int) -> str:
        regex_hints = ("\\d", "\\w", "\\s", "[", "]", "(", ")", "{", "}", "|", "^", "$")
        use_regex = any(hint in pattern for hint in regex_hints)
        try:
            rx = re.compile(pattern if use_regex else re.escape(pattern), re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)

        hits: list[str] = []
        for rel_path in self._ensure_search_file_cache():
            if path_glob and not any(fnmatch.fnmatch(rel_path, pattern) for pattern in self._glob_variants(path_glob)):
                continue
            cached = self._load_cached_text_file(rel_path)
            if cached is None:
                continue
            for line_no, line in enumerate(cached.lines, start=1):
                if rx.search(line):
                    hits.append(f"{cached.rel_path}:{line_no}:{line[:200]}")
                    if len(hits) >= limit:
                        return "\n".join(hits)
        return "\n".join(hits) if hits else "No hits"

    async def grep(self, pattern: str, path_glob: str | None = "memory/**/*.md", limit: int = 200) -> str:
        root = self.config.search_root
        include_globs = (
            [variant for variant in self._glob_variants(path_glob)]
            if path_glob
            else [variant for pattern in self.config.include_globs for variant in self._glob_variants(pattern)]
        )
        exclude_globs = [variant for pattern in self.config.exclude_globs for variant in self._glob_variants(pattern)]
        if path_glob and self._is_memory_glob(path_glob):
            return self._cached_memory_grep(pattern=pattern, path_glob=path_glob, limit=limit)

        requested_pattern = pattern
        regex_hints = ("\\d", "\\w", "\\s", "[", "]", "(", ")", "{", "}", "|", "^", "$")
        use_regex = any(hint in requested_pattern for hint in regex_hints)
        rg_fixed = not use_regex

        rg_cmd = ["rg", "-n", "--no-heading", "--color", "never", "-m", str(max(1, limit))]
        if not use_regex:
            rg_cmd.append("-F")
        for include in include_globs:
            rg_cmd.extend(["-g", include])
        for exclude in exclude_globs:
            rg_cmd.extend(["-g", f"!{exclude}"])
        rg_cmd.extend([requested_pattern, "."])

        err_text = ""
        try:
            proc = await asyncio.create_subprocess_exec(
                *rg_cmd,
                cwd=str(root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await proc.communicate()
            err_text = err.decode("utf-8", errors="ignore").strip()
            if proc.returncode != 0 and "regex parse error" in err_text.lower():
                rg_fixed = True
                literal_cmd = [
                    "rg",
                    "-n",
                    "--no-heading",
                    "--color",
                    "never",
                    "-F",
                    "-m",
                    str(max(1, limit)),
                ]
                for include in include_globs:
                    literal_cmd.extend(["-g", include])
                for exclude in exclude_globs:
                    literal_cmd.extend(["-g", f"!{exclude}"])
                literal_cmd.extend([requested_pattern, "."])
                proc = await asyncio.create_subprocess_exec(
                    *literal_cmd,
                    cwd=str(root),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, err = await proc.communicate()
                err_text = err.decode("utf-8", errors="ignore").strip()
            if proc.returncode == 0 and out:
                raw_hits = out.decode("utf-8", errors="ignore").splitlines()
                filtered_hits: list[str] = []
                for line in raw_hits:
                    parts = line.split(":", 2)
                    if len(parts) < 3:
                        continue
                    rel = parts[0].replace("\\", "/").removeprefix("./").removeprefix(".\\")
                    if self._is_allowed_path(rel, requested_glob=path_glob):
                        filtered_hits.append(f"{rel}:{parts[1]}:{parts[2]}")
                    if len(filtered_hits) >= limit:
                        break
                if filtered_hits:
                    return "\n".join(filtered_hits)
        except FileNotFoundError:
            err_text = "rg not available on PATH"

        cached_hits = self._cached_surface_grep(pattern=requested_pattern, path_glob=path_glob, limit=limit)
        if cached_hits != "No hits":
            return cached_hits
        if err_text:
            if rg_fixed:
                return f"No hits; fallback literal match attempted; rg error: {err_text}"
            return f"No hits; rg error: {err_text}"
        return "No hits"

    async def glob(self, path_glob: str = "memory/**", limit: int = 200) -> str:
        if path_glob.replace("\\", "/").lower().startswith("memory/"):
            cache = self._ensure_memory_cache()
            patterns = self._glob_variants(path_glob)
            hits = [rel for rel in sorted(cache) if any(fnmatch.fnmatch(rel, pattern) for pattern in patterns)]
            return "\n".join(hits[:limit]) if hits else "No matches"
        hits = [rel for rel in self._ensure_search_file_cache() if self._is_allowed_path(rel, requested_glob=path_glob)]
        hits = hits[:limit]
        if not hits:
            return "No matches"
        return "\n".join(sorted(hits))

    async def read_file_head_tail(self, path: str, head: int = 40, tail: int = 40) -> str:
        cached = self._load_cached_text_file(path)
        if cached is not None:
            lines = cached.lines
            rel_path = cached.rel_path
        else:
            file_path = self._resolve_path(path)
            if not file_path.exists():
                return f"File not found: {path}"
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            rel_path = self._display_path(file_path)
        if head < 0:
            head = 0
        if tail < 0:
            tail = 0
        if len(lines) <= head + tail or tail == 0:
            return "\n".join([f"path={rel_path} lines=1:{len(lines)}", *[f"{rel_path}:{i + 1}: {line}" for i, line in enumerate(lines)]])

        head_lines = [f"{rel_path}:{i + 1}: {line}" for i, line in enumerate(lines[:head])]
        tail_start = max(head, len(lines) - tail)
        tail_lines = [
            f"{rel_path}:{i + 1}: {line}" for i, line in enumerate(lines[tail_start:], start=tail_start)
        ]
        omitted = max(0, len(lines) - head - tail)
        marker = f"... {omitted} lines omitted ..."
        header = f"path={rel_path} lines=1:{len(lines)}"
        return "\n".join([header, *head_lines, marker, *tail_lines])

    async def read_file_window(self, path: str, center_line: int, before: int = 8, after: int = 8) -> str:
        cached = self._load_cached_text_file(path)
        if cached is None:
            file_path = self._resolve_path(path)
            if not file_path.exists():
                return f"File not found: {path}"
            cached = self._load_cached_text_file(self._display_path(file_path))
            if cached is None:
                return f"File not found: {path}"
        start_line = max(1, int(center_line) - max(0, before))
        num_lines = max(1, before + after + 1)
        return self._read_cached_lines(cached, start_line, num_lines)

    async def semantic_batch_search(self, queries: list[str], top_k: int = 5) -> str:
        if not isinstance(queries, list) or not queries:
            return "No queries provided"

        outputs: list[str] = []
        for query in queries:
            rows = self.index.semantic_search(query=str(query), top_k=top_k)
            if not rows:
                outputs.append(f"Query: {query}\nNo semantic hits")
                continue
            lines = [
                f"{self._display_path(Path(r.file))}:{r.start_line}:{r.end_line} score={s:.4f} :: {r.text[:220]}"
                for r, s in rows
            ]
            outputs.append(f"Query: {query}\n" + "\n".join(lines))
        return "\n\n".join(outputs)

    async def summarize_chunk(self, text: str, focus: str) -> str:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if not sentences:
            return ""

        focus_terms = set(focus.lower().split())

        def score(sentence: str) -> int:
            terms = set(re.findall(r"\w+", sentence.lower()))
            return len(terms.intersection(focus_terms))

        ranked = sorted(sentences, key=score, reverse=True)
        top = ranked[:4]
        return " ".join(top)

    def tool_map(self):
        return {
            "qmd_search": self.qmd_search,
            "memory_get": self.memory_get,
            "grep": self.grep,
            "glob": self.glob,
            "read_file_head_tail": self.read_file_head_tail,
            "read_file_window": self.read_file_window,
            "semantic_batch_search": self.semantic_batch_search,
            "summarize_chunk": self.summarize_chunk,
        }
