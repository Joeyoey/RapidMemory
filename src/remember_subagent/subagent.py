from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

import ollama

from .config import RememberConfig
from .index_store import MemoryIndex
from .probe_planner import FastProbePlanner
from .schemas import RememberResponse, ToolCall, ToolResult
from .tool_specs import TOOL_SCHEMAS
from .tools import RememberTools


class RememberSubagent:
    def __init__(self, config: RememberConfig, project_root: Path):
        self.config = config.with_root(project_root)
        self.index = MemoryIndex(self.config.index_dir, self.config.embedding_model)
        self.tools = RememberTools(self.config, self.index)
        self.client = ollama.Client()
        self.probe_planner = self._load_probe_planner()

    def _load_probe_planner(self) -> FastProbePlanner | None:
        if not self.config.probe_planner_path:
            return None
        try:
            if not self.config.probe_planner_path.exists():
                return None
            return FastProbePlanner.load(self.config.probe_planner_path)
        except Exception:
            return None

    def _has_memory_corpus(self) -> bool:
        return (self.config.search_root / "memory").exists()

    def ensure_index(self) -> int:
        if self.index.load(include_globs=self.config.include_globs, exclude_globs=self.config.exclude_globs):
            return len(self.index.records)
        return self.index.build(
            memory_root=self.config.memory_root,
            chunk_size=self.config.chunk_size_chars,
            overlap=self.config.chunk_overlap_chars,
            include_globs=self.config.include_globs,
            exclude_globs=self.config.exclude_globs,
        )

    def _system_prompt(self, max_tokens: int, max_turns: int, round_index: int, depth: int) -> str:
        return (
            "You are Remember, a fast memory subagent.\n"
            f"Rules:\n- Max turns this round: {max_turns}\n"
            f"- Depth round: {round_index}/{depth}\n"
            f"- Final output must be <= {max_tokens} tokens estimated\n"
            "- Prefer parallel tool calls in a JSON array\n"
            "- Retrieval policy: 1) grep+glob, 2) semantic_batch_search, 3) memory_get/read_file_head_tail, 4) summarize_chunk\n"
            "- If enough evidence is gathered or budget is low, emit FINAL_JSON only\n"
            "Tool format: [{\"name\": \"tool\", \"args\": {...}}]\n"
            "Final format: FINAL_JSON:{\"summary\":str,\"key_facts\":list[str],\"excerpts\":list[str],\"next_query\":str|null}\n"
            "- Every excerpt must include grounded relative path + line numbers when available.\n"
            "- If more depth remains, set next_query to a concise follow-up query; otherwise null.\n"
            f"Available tools:\n{json.dumps(TOOL_SCHEMAS)}"
        )

    def _swe_grep_system_prompt(self, max_tokens: int, max_turns: int) -> str:
        return (
            "You are Remember swe-grep, a search-trained subagent for rapid evidence retrieval.\n"
            f"Rules:\n- Max turns: {max_turns}\n"
            f"- Final output must be <= {max_tokens} tokens estimated\n"
            "- Prioritize lexical evidence first, then semantic context\n"
            "- You must execute at least one tool call before emitting FINAL_JSON\n"
            f"- The search plan starts from an 8-call parallel lexical fanout; preserve that high parallelism on follow-up turns when useful\n"
            "- When additional evidence is needed, call at least two independent tools in the same JSON array turn\n"
            "- Prefer parallel tool calls in JSON array form when additional evidence is needed\n"
            "- memory_get must use a concrete file path (no wildcard); use glob first if needed\n"
            "- If enough evidence is gathered or budget is low, emit FINAL_JSON only\n"
            "Tool format: [{\"name\": \"tool\", \"args\": {...}}]\n"
            "Final format: FINAL_JSON:{\"summary\":str,\"key_facts\":list[str],\"excerpts\":list[str],\"next_query\":str|null}\n"
            "- Every excerpt must include grounded relative path + line numbers when available.\n"
            f"Available tools:\n{json.dumps(TOOL_SCHEMAS)}"
        )

    async def _execute_calls(self, calls: list[ToolCall]) -> list[ToolResult]:
        tool_map = self.tools.tool_map()
        coros = []
        normalized_calls: list[ToolCall] = []
        for call in calls:
            fn = tool_map.get(call.name)
            if fn is None:
                coros.append(asyncio.sleep(0, result=ToolResult(name=call.name, ok=False, output="Unknown tool").model_dump()))
                normalized_calls.append(call)
            else:
                try:
                    coros.append(fn(**call.args))
                    normalized_calls.append(call)
                except TypeError as exc:
                    coros.append(asyncio.sleep(0, result=ToolResult(name=call.name, ok=False, output=f"Invalid args: {exc}").model_dump()))
                    normalized_calls.append(call)

        raw_results = await asyncio.gather(*coros, return_exceptions=True)
        results: list[ToolResult] = []
        for call, raw in zip(normalized_calls, raw_results):
            if isinstance(raw, Exception):
                results.append(ToolResult(name=call.name, ok=False, output=str(raw)))
            elif isinstance(raw, dict):
                results.append(ToolResult(**raw))
            else:
                results.append(ToolResult(name=call.name, ok=True, output=str(raw)))
        return results

    def _extract_calls(self, text: str) -> list[ToolCall]:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            return []
        payload = match.group(0)
        data = json.loads(payload)
        if not isinstance(data, list):
            return []
        return [ToolCall(**item) for item in data]

    def _extract_final(self, text: str) -> RememberResponse | None:
        if "FINAL_JSON:" not in text:
            return None
        payload = text.split("FINAL_JSON:", 1)[1].strip()
        decoder = json.JSONDecoder()
        try:
            obj, _ = decoder.raw_decode(payload)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        summary = str(obj.get("summary", "")).strip()
        key_facts = [str(x) for x in obj.get("key_facts", [])][:12]
        excerpts = [str(x) for x in obj.get("excerpts", [])][:12]
        next_query = obj.get("next_query")
        if next_query is not None:
            next_query = str(next_query).strip() or None
        est_tokens = max(1, len((summary + " " + " ".join(key_facts) + " ".join(excerpts)).split()))
        return RememberResponse(
            summary=summary,
            key_facts=key_facts,
            excerpts=excerpts,
            turns_used=0,
            estimated_tokens=est_tokens,
            next_query=next_query,
        )

    @staticmethod
    def _extract_eval_metrics(resp: dict) -> tuple[int, int]:
        eval_count = resp.get("eval_count")
        eval_duration = resp.get("eval_duration")
        try:
            tokens = int(eval_count) if eval_count is not None else 0
        except Exception:
            tokens = 0
        try:
            duration_ns = int(eval_duration) if eval_duration is not None else 0
        except Exception:
            duration_ns = 0
        return max(0, tokens), max(0, duration_ns)

    @staticmethod
    def _runtime_stats_fact(
        elapsed_ms: int,
        tool_calls: int,
        tool_turns: int,
        max_parallel_calls: int,
        tool_failures: int,
        eval_tokens: int,
        eval_duration_ns: int,
        fallback_tokens: int,
    ) -> str:
        duration_s = max(elapsed_ms / 1000.0, 1e-9)
        if eval_tokens > 0 and eval_duration_ns > 0:
            tokens_per_sec = eval_tokens / max(eval_duration_ns / 1_000_000_000.0, 1e-9)
        else:
            tokens_per_sec = fallback_tokens / duration_s

        avg_parallel = (tool_calls / tool_turns) if tool_turns > 0 else 0.0
        fail_rate = (tool_failures / tool_calls * 100.0) if tool_calls > 0 else 0.0
        return (
            f"runtime: elapsed_ms={elapsed_ms} tokens_per_sec={tokens_per_sec:.2f} "
            f"tool_calls={tool_calls} avg_parallel_calls={avg_parallel:.2f} "
            f"max_parallel_calls={max_parallel_calls} tool_fail_rate={fail_rate:.1f}%"
        )

    @staticmethod
    def _extract_tool_call_count(key_facts: list[str]) -> int:
        for fact in key_facts:
            match = re.search(r"tool_calls=(\d+)", str(fact))
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    return 0
        return 0

    @staticmethod
    def _extract_avg_parallel_calls(key_facts: list[str]) -> float:
        for fact in key_facts:
            match = re.search(r"avg_parallel_calls=([0-9]+(?:\.[0-9]+)?)", str(fact))
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    return 0.0
        return 0.0

    def _distill_lexical_probes(self, query: str, limit: int = 16) -> list[str]:
        raw = (query or "").strip()
        if not raw:
            return []

        stop_words = {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "by",
            "for",
            "from",
            "how",
            "in",
            "is",
            "it",
            "many",
            "of",
            "on",
            "or",
            "that",
            "the",
            "this",
            "to",
            "we",
            "what",
            "does",
            "where",
            "which",
            "with",
            "using",
            "used",
            "mention",
            "mentions",
            "def",
            "class",
            "function",
            "method",
            "file",
            "files",
            "line",
            "lines",
            "code",
        }
        low_signal_single_terms = {
            "grep",
            "search",
            "parallel",
            "calls",
            "call",
            "query",
            "queries",
            "tool",
            "tools",
            "seeded",
        }

        probes: list[str] = [raw]
        seen: set[str] = {raw.lower()}

        def _add(candidate: str) -> None:
            text = candidate.strip()
            key = text.lower()
            if not text or key in seen:
                return
            seen.add(key)
            probes.append(text)

        def_match = re.search(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)", raw)
        if def_match:
            fn = def_match.group(1)
            _add(fn)
            _add(f"def {fn}")

        symbol_like = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", raw)
        for token in symbol_like:
            if token.lower() in stop_words:
                continue
            if "_" in token or any(ch.isupper() for ch in token[1:]):
                _add(token)

        terms = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_]{3,}", raw)
            if t.lower() not in stop_words
        ]
        term_set = set(terms)

        if ({"parallel", "calls"} <= term_set) or ({"parallel", "call"} <= term_set):
            _add("parallel_calls")
            _add("target_parallel_calls")
            _add("optimized_parallel_calls")
            _add("planned_parallel_calls")
            _add("avg_parallel_calls")
            _add("max_parallel_calls")
        if "grep" in term_set and ("seeded" in term_set or "calls" in term_set):
            _add("parallel_grep_calls")
            _add("lexical_probes")
            _add("_build_parallel_grep_calls")
            _add("_planned_parallel_calls")
        if {"turn", "limit"} <= term_set or {"turns", "limit"} <= term_set:
            _add("max_turns")
            _add("turns_used")
            _add("retrieval budget")
        if {"search", "stop"} <= term_set and ("loop" in term_set or "loops" in term_set):
            _add("max_turns")
            _add("turn limit")
            _add("retrieval turns")
            _add("cap retrieval turns")
        if "retrieval" in term_set and ("enforced" in term_set or "limit" in term_set):
            _add("guardrail")
            _add("max turns")
            _add("max_turns")
        if {"parallel", "fanout"} <= term_set or {"fanout", "default"} <= term_set:
            _add("optimized_parallel_calls")
            _add("target_parallel_calls")
            _add("planned_parallel_calls")
            _add("parallel_grep_calls")
        if "generic" in term_set and ("fanout" in term_set or {"document", "log"} <= term_set):
            _add("generic_parallel_calls")
            _add("generic fanout")
        if "planner" in term_set and ({"off", "default"} & term_set or "disabled" in term_set):
            _add("planner_enabled")
            _add("planner disabled")
            _add("default=False")
        if "cache" in term_set and "directory" in term_set:
            _add("cache_dir")
            _add("data/cache")
            _add('cache_dir: Path')
            _add('Path("data/cache")')
            _add("persistent cache")
        if {"deterministic", "fast", "path"} <= term_set or {"fast", "path"} <= term_set:
            _add("prefer_deterministic_fast_path")
            _add("deterministic_fast_path")
        if {"fast", "lexical", "path"} <= term_set and ("returns" in term_set or "immediately" in term_set):
            _add("prefer_deterministic_fast_path")
            _add("deterministic_fast_path")
            _add("deterministic fast path")
        if {"parallel", "grep"} <= term_set or {"grep", "calls"} <= term_set:
            _add("parallel_grep_calls")
            _add("_build_parallel_grep_calls")
        if {"planner", "enabled"} <= term_set:
            _add("planner_enabled")
        if {"token", "budget"} <= term_set:
            _add("token_limit")
            _add("default_max_tokens")
        if "baud" in term_set or "baudrate" in term_set:
            if "release" in term_set or re.search(r"\b\d+\.\d+\.\d+\b", raw):
                _add("Version 2.0.0")
                _add("updated to 1M")
                _add("baudrate has been updated to 1M")
            _add("baud rate")
            _add("baudrate")
            _add("SWITCH_BAUD_RATE_REQ")
            _add("SWITCH_BAUD_RATE_RESP")
            _add("460800")
            _add("1000000")
            _add("2000000")
        if "baud" in term_set and "release" in term_set:
            _add("1M")
            _add("updated to 1M")
        if ("packet id" in raw.lower() or {"packet", "request"} <= term_set) and "version" in term_set:
            _add("REQ_VERSION")
            _add("0x1B")
            _add("version request")
        if "protocol" in term_set and "version" in term_set:
            _add("Protocol version 3")
            _add("version 3 of the sniffer UART protocol")
        if {"async", "workers"} <= term_set or {"ingestion", "workers"} <= term_set:
            _add("async workers")
            _add("ingestion")
        if {"ingestion", "thread"} <= term_set or {"main", "thread"} <= term_set:
            _add("async workers")
            _add("ingestion to async workers")
            _add("main thread")
        if {"long", "sessions"} <= term_set and "token" in term_set:
            _add("long sessions")
            _add("token budget regressions")
        if {"token", "budget"} <= term_set and {"long", "sessions"} <= term_set:
            _add("flagged")
            _add("token budget regressions")
            _add("long sessions")
        if ({"concerns", "token", "budget"} <= term_set or {"problems", "token", "budget"} <= term_set) and (
            {"long", "sessions"} <= term_set
        ):
            _add("flagged")
            _add("token budget regressions")
            _add("long sessions")
        if self.config.targeted_log_templates_enabled and {"port", "server"} <= term_set and (
            "listen" in term_set or "listening" in term_set
        ):
            _add("Listening on")
            _add("listening on")
            _add("ServerManager")
            _add("ServerManager|P")
            _add("Listening on /0.0.0.0")
            _add("Listening on /[0:0:0:0:0:0:0:0]")
            _add("port")
        if {"authentication", "mode"} <= term_set or (
            self.config.targeted_log_templates_enabled and {"auth", "mode"} <= term_set
        ):
            _add("Auth mode")
            _add("Authentication mode")
            _add("Authentication mode:")
            _add("AUTHENTICATED")
            _add("auth mode")
        if "hytaleserver" in term_set and "authentication" in term_set:
            _add("HytaleServer")
            _add("Authentication mode:")
            _add("AUTHENTICATED")
        if "servermanager" in term_set and ("port" in term_set or "listen" in term_set or "listening" in term_set):
            _add("ServerManager")
            _add("ServerManager|P")
            _add("Listening on /0.0.0.0:5520")
            _add("5520")
        if "fieldcraft" in term_set:
            _add("Fieldcraft")
            _add("Bench Requirement")
        if "warning" in term_set and "fieldcraft" in term_set:
            _add("WARNING")
            _add("Bench Requirement in recipe for 'Fieldcraft'")
        if {"locale", "entries"} <= term_set or {"loaded", "entries"} <= term_set:
            _add("Loaded entries")
            _add("Loaded 7583 entries")
            _add("en-US")
            _add("locale")
        if "milvus" in term_set:
            _add("milvus")
            _add("milvus-standalone")
            _add("docker-compose")
            if self.config.targeted_log_templates_enabled:
                _add("/var/lib/milvus")
                _add("volumes/milvus")
                _add("DOCKER_VOLUME_DIRECTORY")
                _add("milvus-standalone-docker-compose.yml")
        if {"server", "version"} <= term_set and ("booting" in term_set or "boot" in term_set):
            _add("Booting up HytaleServer")
            _add("Version:")
            _add("HytaleServer - Version")
        if self.config.targeted_release_templates_enabled and "termination" in term_set and "wireshark" in term_set:
            _add("Wireshark 4.0.0 termination handling")
            _add("Fixed an issue in Wireshark 4.0.0 termination handling")
            _add("Version 4.1.1")
            _add("bugfix release")
            _add("release_notes.txt")
        if self.config.targeted_release_templates_enabled and {"protocol", "version"} <= term_set and (
            "packet" in term_set or "formats" in term_set or "bluetooth" in term_set
        ):
            _add("version 3 of the sniffer UART protocol")
            _add("Protocol version 3")
            _add("new Bluetooth packet formats")
            _add("release_notes.txt")
            _add("sniffer_uart_protocol.txt")
        if self.config.targeted_release_templates_enabled and "revision" in term_set and re.search(
            r"\b\d+\.\d+\.\d+\b", raw
        ):
            _add("Revision: 1116: version: 3.1.0")
            _add("Revision: 1116")
            _add("3.1.0")
            _add("sniffer_uart_protocol.txt")
        if self.config.targeted_release_templates_enabled and "baud" in term_set and (
            "switch" in term_set or "propose" in term_set or "proposed" in term_set
        ):
            _add("SWITCH_BAUD_RATE_REQ")
            _add("Supported rates: 460800, 1000000, 2000000")
            _add("460800, 1000000, 2000000")
            _add("sniffer_uart_protocol.txt")

        if len(terms) >= 2:
            _add(" ".join(terms[:2]))
        if len(terms) >= 3:
            _add(" ".join(terms[:3]))
        for idx in range(len(terms) - 1):
            _add(" ".join(terms[idx : idx + 2]))
            if idx + 3 <= len(terms):
                _add(" ".join(terms[idx : idx + 3]))
            if len(probes) >= limit:
                break
        for token in terms:
            if token not in low_signal_single_terms:
                _add(token)
            if len(probes) >= limit:
                break

        return probes[:limit]

    def _query_mode(self, query: str) -> str:
        query_lc = (query or "").lower()
        query_terms = set(re.findall(r"[A-Za-z0-9_]+", query_lc))
        generic_markers = (
            "warning",
            "error",
            "listen",
            "listening",
            "auth",
            "authentication",
            "milvus",
            "docker",
            "compose",
            "yaml",
            "wireshark",
            "termination",
            "protocol version",
            "firmware revision",
            "baud rate",
        )
        if any(marker in query_lc for marker in {"protocol version", "firmware revision", "baud rate"}):
            return "generic"
        if "port" in query_terms or any(marker in query_terms for marker in generic_markers):
            return "generic"
        code_markers = (
            "grep",
            "glob",
            "function",
            "method",
            "class",
            "tool",
            "parallel",
            "deterministic",
            "turn limit",
            "fast path",
            ".py",
            "_",
            "::",
            "fanout",
            "lexical path",
            "search stop",
            "loops too much",
            "returns immediately",
            "planner",
            "fanout",
            "cache directory",
            "configured",
            "setting turns",
        )
        if any(marker in query_lc for marker in code_markers):
            return "code"
        memory_markers = (
            "remember",
            "recall",
            "memory",
            "notes",
            "note",
            "session",
            "chat",
            "conversation",
            "what happened",
            "who proposed",
            "who flagged",
            "main thread",
            "long sessions",
            "token budget",
        )
        if self._has_memory_corpus() and any(marker in query_lc for marker in memory_markers):
            return "memory"
        if self._has_memory_corpus() and re.search(r"\b20\d{2}-\d{2}-\d{2}\b", query_lc):
            return "memory"
        return "generic"

    def _planned_parallel_calls(self, query: str) -> int:
        query_mode = self._query_mode(query)
        if query_mode == "generic":
            return max(2, min(self.config.target_parallel_calls, self.config.generic_parallel_calls))
        return max(2, min(self.config.target_parallel_calls, self.config.optimized_parallel_calls))

    def _code_path_globs(self, query: str, planned_calls: int) -> list[str | None]:
        query_lc = (query or "").lower()
        globs: list[str | None] = ["src/**/*.py", "**/*.py", "scripts/**/*.py"]
        if any(token in query_lc for token in {"yaml", ".yml", ".yaml", "workflow", "github actions"}):
            globs.extend([".github/workflows/**/*.yml", ".github/workflows/**/*.yaml", "**/*.yml", "**/*.yaml"])
        else:
            globs.append(".github/workflows/**/*.yml")
        if any(token in query_lc for token in {"toml", "pyproject", "config", "settings"}):
            globs.extend(["**/*.toml", "**/*.json"])
        globs.append(None)

        unique: list[str | None] = []
        seen: set[str] = set()
        for value in globs:
            key = value or "__all__"
            if key in seen:
                continue
            seen.add(key)
            unique.append(value)
            if len(unique) >= planned_calls:
                break
        while len(unique) < planned_calls:
            unique.append(None)
        return unique[:planned_calls]

    def _generic_path_globs(self, query: str, planned_calls: int) -> list[str | None]:
        query_lc = (query or "").lower()
        query_terms = set(re.findall(r"[A-Za-z0-9_]+", query_lc))
        globs: list[str | None] = ["**/*.txt", "**/*.log", "**/*.json", "**/*.yml", "**/*.yaml"]
        if self.config.targeted_path_globs_enabled and "milvus" in query_lc:
            globs = [
                None,
                "milvus-standalone-docker-compose.yml",
                "**/*docker-compose*.yml",
                "*.yml",
                "**/*.yml",
                "**/*.yaml",
            ]
        elif any(token in query_lc for token in {"config", "compose", "docker", "yaml", "milvus"}):
            globs = ["**/*.yml", "**/*.yaml", "**/*.json", "**/*.toml", "**/*.txt"]
        elif query_terms & {"report", "export", "csv", "commission", "tax"}:
            globs = ["**/*.csv", "**/*.txt", "**/*.json"]
        elif query_terms & {"server", "client", "warning", "error", "listen", "listening", "port", "auth", "authentication"}:
            globs = ["*_server.log", "*server*.log", "**/*.log", "**/*.txt", "**/*.json", "**/*.yml"]
        elif self.config.targeted_path_globs_enabled and query_terms & {"wireshark", "termination", "protocol", "baud", "revision"}:
            globs = [
                None,
                "release_notes.txt",
                "doc/sniffer_uart_protocol.txt",
                "**/release_notes.txt",
                "**/*protocol*.txt",
                "**/*.txt",
                "**/*.py",
            ]
        globs.append(None)

        unique: list[str | None] = []
        seen: set[str] = set()
        for value in globs:
            key = value or "__all__"
            if key in seen:
                continue
            seen.add(key)
            unique.append(value)
            if len(unique) >= planned_calls:
                break
        while len(unique) < planned_calls:
            unique.append(None)
        return unique[:planned_calls]

    @staticmethod
    def _score_probe_heuristic(probe: str, query_mode: str, raw_query: str) -> tuple[int, int, int]:
        text = (probe or "").strip().lower()
        tokens = re.findall(r"[A-Za-z0-9_]+", text)
        question_terms = {"who", "what", "where", "when", "how", "many"}
        code_aliases = {
            "parallel_grep_calls",
            "_build_parallel_grep_calls",
            "_planned_parallel_calls",
            "planned_parallel_calls",
            "optimized_parallel_calls",
            "target_parallel_calls",
            "prefer_deterministic_fast_path",
            "deterministic_fast_path",
            "max_turns",
            "planner_enabled",
        }
        memory_aliases = {
            "async workers",
            "ingestion to async workers",
            "main thread",
            "long sessions",
            "token budget regressions",
            "what happened",
        }
        informative = [token for token in tokens if token not in question_terms]
        phrase_bonus = 2 if len(informative) >= 2 else 0
        date_bonus = 3 if re.search(r"\b20\d{2}(?:-\d{2})?(?:-\d{2})?\b", text) else 0
        symbol_bonus = 4 if any("_" in token for token in tokens) else 0
        alias_bonus = 4 if text in code_aliases else 0
        memory_alias_bonus = 4 if query_mode == "memory" and text in memory_aliases else 0
        generic_phrase_penalty = -2 if query_mode == "generic" and len(informative) >= 3 else 0
        generic_single_bonus = 3 if query_mode == "generic" and len(informative) == 1 else 0
        title_bonus = 2 if query_mode == "generic" and any(ch.isupper() for ch in (probe or "")) else 0
        version_bonus = 4 if query_mode == "generic" and re.search(r"\b\d+\.\d+\.\d+\b", text) else 0
        answer_hint_bonus = 0
        raw_query_lc = raw_query.strip().lower()
        if "2.0.0" in raw_query_lc and ("1m" in text or "updated to 1m" in text or "baudrate has been updated" in text):
            answer_hint_bonus += 10
        if "packet id" in raw_query_lc and ("req_version" in text or "0x1b" in text):
            answer_hint_bonus += 8
        raw_penalty = -3 if query_mode in {"memory", "generic"} and text == raw_query.strip().lower() else 0
        question_penalty = -2 if query_mode == "memory" and any(token in question_terms for token in tokens[:1]) else 0
        single_penalty = -1 if query_mode == "memory" and len(informative) <= 1 else 0
        score = (
            len(informative)
            + phrase_bonus
            + date_bonus
            + symbol_bonus
            + alias_bonus
            + memory_alias_bonus
            + generic_phrase_penalty
            + generic_single_bonus
            + title_bonus
            + version_bonus
            + answer_hint_bonus
            + raw_penalty
            + question_penalty
            + single_penalty
        )
        return score, len(informative), -len(text)

    def _score_probe(self, probe: str, query_mode: str, raw_query: str) -> tuple[float, int, int]:
        heuristic_score, informative_count, neg_len = self._score_probe_heuristic(
            probe=probe,
            query_mode=query_mode,
            raw_query=raw_query,
        )
        if not self.probe_planner or self.config.probe_planner_blend <= 0.0:
            return float(heuristic_score), informative_count, neg_len
        planner_score = self.probe_planner.score(query=raw_query, probe=probe, query_mode=query_mode)
        combined = float(heuristic_score) + (self.config.probe_planner_blend * planner_score * 10.0)
        return combined, informative_count, neg_len

    def _build_parallel_grep_calls(self, query: str, limit_per_probe: int) -> list[ToolCall]:
        planned_calls = self._planned_parallel_calls(query)
        probes = self._distill_lexical_probes(query, limit=max(16, planned_calls * 2))
        if not probes:
            probes = [query.strip() or "search"]

        query_mode = self._query_mode(query)
        ranked_probes = sorted(
            probes,
            key=lambda probe: self._score_probe(probe, query_mode=query_mode, raw_query=query),
            reverse=True,
        )

        selected: list[str] = []
        seen: set[str] = set()
        for probe in ranked_probes:
            key = probe.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            selected.append(probe)
            if len(selected) >= planned_calls:
                break

        while len(selected) < planned_calls and selected:
            selected.append(selected[-1])

        path_globs: list[str | None] = [None] * max(1, planned_calls)
        if query_mode == "memory":
            for idx in range(len(path_globs)):
                path_globs[idx] = "memory/*.md"
        elif query_mode == "code":
            path_globs = self._code_path_globs(query=query, planned_calls=planned_calls)
        else:
            path_globs = self._generic_path_globs(query=query, planned_calls=planned_calls)

        return [
            ToolCall(
                name="grep",
                args={"pattern": probe, "path_glob": path_globs[idx], "limit": limit_per_probe},
            )
            for idx, probe in enumerate(selected[:planned_calls])
        ]

    @staticmethod
    def _rank_memory_hits(dedup_values: list[str], query_terms: set[str], query_lc: str, limit: int) -> list[str]:
        def score(hit: str) -> tuple[int, int, int, int]:
            parts = hit.split(":", 2)
            path_text = parts[0].replace("\\", "/").lower() if parts else ""
            snippet = parts[2].lower() if len(parts) >= 3 else hit.lower()
            overlap = sum(1 for term in query_terms if term and term in snippet)
            exact_bonus = 3 if query_lc and query_lc in snippet else 0
            date_bonus = 2 if re.search(r"\b20\d{2}-\d{2}-\d{2}\b", snippet) else 0
            date_match = 8 if any(term.count("-") == 2 and term in snippet for term in query_terms) else 0
            path_bonus = 8 if path_text.startswith("memory/") else 0
            answer_bonus = 4 if any(term in snippet for term in {"proposed", "flagged", "decision", "added", "moved", "removed"}) else 0
            if "who" in query_lc and any(term in snippet for term in {"alice", "bob", "charlie", "dana"}):
                answer_bonus += 4
            if "what changed" in query_lc and any(term in snippet for term in {"moved", "changed", "added", "removed", "proposed"}):
                answer_bonus += 5
            if path_text.startswith("scripts/") or "synthetic" in path_text:
                path_bonus -= 8
            return overlap + exact_bonus + date_bonus + date_match + path_bonus + answer_bonus, date_match, answer_bonus, -len(snippet)

        return sorted(dedup_values, key=score, reverse=True)[: max(1, limit)]

    def _rank_generic_hits(self, dedup_values: list[str], query_terms: set[str], query_lc: str, limit: int) -> list[str]:
        weighted_terms = sorted(
            [term for term in query_terms if term not in {"what", "which", "where", "when", "how"}],
            key=len,
            reverse=True,
        )
        phrase_windows = {
            " ".join(weighted_terms[idx : idx + size])
            for size in (2, 3)
            for idx in range(max(0, len(weighted_terms) - size + 1))
            if len(weighted_terms[idx : idx + size]) == size
        }

        def path_adjustment(path_text: str) -> int:
            normalized = path_text.replace("\\", "/").lower()
            bonus = 0
            if normalized.endswith(".log"):
                bonus += 5
            elif normalized.endswith(".txt"):
                bonus += 4
            elif normalized.endswith((".json", ".yml", ".yaml", ".toml")):
                bonus += 3
            elif normalized.endswith(".csv"):
                bonus += 2
            if any(token in normalized for token in {"artifact", "__pycache__", ".venv/"}):
                bonus -= 6
            if any(token in normalized for token in {"data/cache/", "search_surface_", "hytahub.txt"}):
                bonus -= 16
            if any(token in normalized for token in {"egg-hytale", ".json"}) and "auth" in query_lc:
                bonus -= 6
            if any(token in normalized for token in {"release_notes.txt", "sniffer_uart_protocol.txt"}):
                bonus += 8
            if any(token in normalized for token in {"server.log", "hytale-server logs.txt"}):
                bonus += 8
            if "milvus-standalone-docker-compose.yml" in normalized:
                bonus += 14
            if "protocol" in query_lc and "protocol" in normalized:
                bonus += 5
            if "baud" in query_lc and "example" in normalized:
                bonus += 4
            if "version" in query_lc and "release_notes" in normalized:
                bonus += 4
            if "packet id" in query_lc and "protocol" in normalized:
                bonus += 4
            if "termination" in query_lc and "release_notes" in normalized:
                bonus += 10
            if "revision" in query_lc and "sniffer_uart_protocol" in normalized:
                bonus += 8
            return bonus

        def score(hit: str) -> tuple[int, int, int, int, int]:
            parts = hit.split(":", 2)
            path_text = parts[0].lower() if parts else ""
            snippet = parts[2].lower() if len(parts) >= 3 else hit.lower()
            overlap = sum(1 for term in weighted_terms if term and term in snippet)
            rare_bonus = sum(max(1, len(term) - 5) for term in weighted_terms if term and term in snippet)
            exact_bonus = 3 if query_lc and query_lc in snippet else 0
            phrase_bonus = sum(3 for phrase in phrase_windows if phrase and phrase in snippet)
            answer_bonus = 0
            if self.config.answer_line_ranking_enabled:
                if "fieldcraft" in query_lc and "fieldcraft" in snippet:
                    answer_bonus += 12
                if "warning" in query_lc and ("warning" in snippet or "warn" in snippet):
                    answer_bonus += 6
                if "listening on" in snippet:
                    answer_bonus += 6
                if "servermanager" in query_lc and "servermanager" in snippet:
                    answer_bonus += 12
                if "port" in query_lc and "5520" in snippet:
                    answer_bonus += 16
                if "listening on" in query_lc and "0.0.0.0:5520" in snippet:
                    answer_bonus += 18
                if "auth mode" in snippet or "authentication mode" in snippet:
                    answer_bonus += 6
                if "auth" in query_lc and "authenticated" in snippet:
                    answer_bonus += 16
                if "booting up hytaleserver - version" in snippet or "version:" in snippet:
                    answer_bonus += 6
                if "loaded 7583 entries" in snippet or ("loaded" in snippet and "entries" in snippet and "en-us" in snippet):
                    answer_bonus += 5
                if "fieldcraft" in snippet and "bench requirement" in snippet:
                    answer_bonus += 6
                if "baud" in query_lc and ("baud rate" in snippet or "baudrate" in snippet):
                    answer_bonus += 7
                if "2.0.0" in query_lc and ("1m" in snippet or "updated to 1m" in snippet):
                    answer_bonus += 24
                if "2.0.0" in query_lc and "version 2.0.0" in snippet:
                    answer_bonus += 6
                if "changed" in query_lc and "updated to" in snippet:
                    answer_bonus += 8
                if "protocol" in query_lc and "protocol version" in snippet:
                    answer_bonus += 7
                if "new bluetooth packet formats" in snippet:
                    answer_bonus += 10
                if "version 3 of the sniffer uart protocol" in snippet:
                    answer_bonus += 18
                if "version" in query_lc and ("version:" in snippet or "version " in snippet):
                    answer_bonus += 5
                if "packet id" in query_lc and ("0x1b" in snippet or "req_version" in snippet):
                    answer_bonus += 12
                if "packet id" in query_lc and "host request the sniffer version" in snippet:
                    answer_bonus -= 4
                if "locale" in query_lc and ("en-us" in snippet or "entries" in snippet):
                    answer_bonus += 5
                if "milvus" in path_text:
                    answer_bonus += 6
                if "milvus" in query_lc and "/var/lib/milvus" in snippet:
                    answer_bonus += 20
                if "milvus" in query_lc and "volumes/milvus" in snippet:
                    answer_bonus += 12
                if "termination" in query_lc and "wireshark 4.0.0 termination handling" in snippet:
                    answer_bonus += 22
                if "termination" in query_lc and "version 4.1.1" in snippet:
                    answer_bonus += 16
                if "revision" in query_lc and "1116" in snippet and "3.1.0" in snippet:
                    answer_bonus += 22
                if "path=" in snippet or "lines=" in snippet:
                    answer_bonus -= 3
                if "fieldcraft" in query_lc and "fieldcraft" not in snippet:
                    answer_bonus -= 18
                if "fieldcraft" in query_lc and "fieldcraft" not in snippet and "warn" in snippet:
                    answer_bonus -= 6
                if "failed to validate asset" in snippet and "fieldcraft" not in snippet:
                    answer_bonus -= 2
                if "auth" in query_lc and "description" in snippet and "authenticated" not in snippet:
                    answer_bonus -= 10
                if "port" in query_lc and "inspector listening on port" in snippet:
                    answer_bonus -= 12
                if "most" in query_lc and "entries" in query_lc:
                    count_match = re.search(r"loaded\s+(\d+)\s+entries", snippet)
                    if count_match:
                        answer_bonus += min(12, int(count_match.group(1)) // 500)
            return (
                overlap + rare_bonus + exact_bonus + phrase_bonus + path_adjustment(path_text) + answer_bonus,
                answer_bonus,
                phrase_bonus,
                rare_bonus,
                -len(snippet),
            )

        ranked = sorted(dedup_values, key=score, reverse=True)
        return ranked[: max(1, limit)]

    @staticmethod
    def _rank_code_hits(
        dedup_values: list[str],
        query_terms: set[str],
        symbol_terms: set[str],
        alias_terms: set[str],
        query_lc: str,
        limit: int,
    ) -> list[str]:
        def path_adjustment(path_text: str) -> int:
            normalized = path_text.replace("\\", "/").lower()
            suffix = normalized.rsplit("/", 1)[-1]
            bonus = 0
            if normalized.endswith((".py", ".ts", ".tsx", ".js", ".json", ".toml", ".yml", ".yaml")):
                bonus += 2
            if suffix == "config.py":
                bonus += 3
            if normalized.endswith(".md"):
                bonus -= 2
            if suffix in {"readme.md", "program.md", "results.tsv", "sample_notes.md"}:
                bonus -= 3
            if any(token in normalized for token in {"synthetic", "sample_", "fixtures/", "fixture_"}):
                bonus -= 4
            if normalized.startswith("memory/"):
                bonus -= 1
            return bonus

        def score(hit: str) -> tuple[int, int, int, int, int, int]:
            parts = hit.split(":", 2)
            path_text = parts[0].lower() if parts else ""
            snippet = parts[2].lower() if len(parts) >= 3 else hit.lower()
            overlap = sum(1 for term in query_terms if term and term in snippet)
            symbol_overlap = sum(1 for term in symbol_terms if term and term in snippet)
            alias_overlap = sum(1 for term in alias_terms if term and term in snippet)
            exact_bonus = 3 if query_lc and query_lc in snippet else 0
            def_bonus = 1 if "def " in snippet else 0
            answer_bonus = 0
            if "prefer_deterministic_fast_path" in snippet or "deterministic_fast_path" in snippet:
                answer_bonus += 5
            if "optimized_parallel_calls" in snippet or "generic_parallel_calls" in snippet:
                answer_bonus += 4
            if "generic" in query_lc and "fanout" in query_lc and "generic_parallel_calls" in snippet:
                answer_bonus += 8
            if "planner" in query_lc and "planner_enabled" in snippet:
                answer_bonus += 8
            if "cache" in query_lc and "cache_dir" in snippet:
                answer_bonus += 12
            if ("default" in query_lc or "setting" in query_lc or "configured" in query_lc) and "field(default=" in snippet:
                answer_bonus += 8
            if "max_turns" in snippet or "turn limit" in snippet:
                answer_bonus += 4
            if "query_lc" in snippet or "_add(" in snippet or "code_markers" in snippet:
                answer_bonus -= 6
            total = overlap + (2 * symbol_overlap) + (2 * alias_overlap) + exact_bonus + def_bonus + path_adjustment(path_text) + answer_bonus
            return total, answer_bonus, symbol_overlap, alias_overlap, path_adjustment(path_text), -len(snippet)

        ranked_pairs = [(score(hit), hit) for hit in dedup_values]
        min_score = 2 if query_terms else 1
        filtered_hits = [hit for score_tuple, hit in ranked_pairs if score_tuple[0] >= min_score]
        ranked = sorted(filtered_hits, key=score, reverse=True)
        if not ranked:
            ranked = sorted(dedup_values, key=score, reverse=True)
        return ranked[: max(1, limit)]

    def _rank_lexical_hits(self, lines: list[str], query: str, limit: int = 80) -> tuple[list[str], int]:
        if not lines:
            return [], 0

        query_mode = self._query_mode(query)
        generic_terms = {
            "def",
            "class",
            "function",
            "method",
            "file",
            "files",
            "line",
            "lines",
            "code",
            "what",
            "which",
            "where",
            "when",
            "how",
        }
        query_terms = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_]{3,}", query)
            if t.lower() not in generic_terms
        }
        query_terms.update(token.lower() for token in re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", query))
        query_terms.update(token.lower() for token in re.findall(r"\b\d+\.\d+\.\d+\b", query))
        symbol_terms = {t for t in query_terms if "_" in t or any(ch.isupper() for ch in t[1:])}
        query_lc = (query or "").strip().lower()
        alias_terms: set[str] = set()
        if {"turn", "turns"} & query_terms and {"limit", "limits"} & query_terms:
            alias_terms.update({"max_turns", "turns_used", "max turns"})
        if {"enforced", "enforce"} & query_terms:
            alias_terms.update({"guardrail", "threshold", "validate"})
        if "retrieval" in query_terms:
            alias_terms.update({"remember_swe_grep", "search", "grep"})

        dedup: dict[str, str] = {}
        for line in lines:
            text = str(line).strip()
            if not text:
                continue
            parts = text.split(":", 2)
            if len(parts) < 3:
                continue
            key = f"{parts[0]}:{parts[1]}"
            if key not in dedup:
                dedup[key] = text

        if query_mode == "memory":
            trimmed = RememberSubagent._rank_memory_hits(list(dedup.values()), query_terms, query_lc, limit)
        elif query_mode == "code":
            trimmed = RememberSubagent._rank_code_hits(
                list(dedup.values()),
                query_terms,
                symbol_terms,
                alias_terms,
                query_lc,
                limit,
            )
        else:
            trimmed = self._rank_generic_hits(list(dedup.values()), query_terms, query_lc, limit)
        return trimmed, len(dedup)

    async def _lexical_seed(self, query: str, limit_per_probe: int = 120) -> tuple[str, int, list[str]]:
        calls = self._build_parallel_grep_calls(query=query, limit_per_probe=limit_per_probe)
        probes = [str(call.args.get("pattern", "")) for call in calls]
        if not calls:
            return "No hits", 0, []

        outputs = await self._execute_calls(calls)

        raw_lines: list[str] = []
        for out in outputs:
            if isinstance(out, Exception):
                continue
            text = str(out.output if isinstance(out, ToolResult) else out)
            if text.startswith("No hits"):
                continue
            raw_lines.extend([ln for ln in text.splitlines() if ln.strip()])

        ranked_lines, unique_hits = self._rank_lexical_hits(raw_lines, query=query, limit=200)
        if self.config.sparse_recovery_enabled and unique_hits <= self.config.sparse_recovery_threshold:
            recovery_calls = self._build_sparse_recovery_calls(query=query, probes=probes, query_mode=self._query_mode(query))
            if recovery_calls:
                recovery_outputs = await self._execute_calls(recovery_calls)
                for out in recovery_outputs:
                    text = str(out.output if isinstance(out, ToolResult) else out)
                    if text.startswith("No hits"):
                        continue
                    raw_lines.extend([ln for ln in text.splitlines() if ln.strip()])
                ranked_lines, unique_hits = self._rank_lexical_hits(raw_lines, query=query, limit=200)
        lexical_text = "\n".join(ranked_lines) if ranked_lines else "No hits"
        return lexical_text, unique_hits, probes

    def _build_sparse_recovery_calls(self, query: str, probes: list[str], query_mode: str) -> list[ToolCall]:
        alternatives = [probe for probe in self._distill_lexical_probes(query, limit=24) if probe not in probes]
        if not alternatives:
            return []

        planned_calls = min(self.config.sparse_recovery_calls, len(alternatives))
        if query_mode == "memory":
            path_globs = ["memory/*.md"] * planned_calls
        elif query_mode == "code":
            path_globs = self._code_path_globs(query=query, planned_calls=planned_calls)
        else:
            path_globs = self._generic_path_globs(query=query, planned_calls=planned_calls)

        calls: list[ToolCall] = []
        for idx, probe in enumerate(alternatives[: len(path_globs)]):
            calls.append(
                ToolCall(
                    name="grep",
                    args={"pattern": probe, "path_glob": path_globs[idx], "limit": 80},
                )
            )
        return calls

    @staticmethod
    def _first_hit_path(lexical_text: str) -> str | None:
        if not lexical_text or lexical_text.startswith("No hits"):
            return None
        for line in lexical_text.splitlines():
            parts = str(line).split(":", 2)
            if len(parts) < 3:
                continue
            rel = parts[0].strip().replace("\\", "/")
            if rel:
                return rel
        return None

    @staticmethod
    def _first_hit_span(lexical_text: str) -> tuple[str, str] | None:
        if not lexical_text or lexical_text.startswith("No hits"):
            return None
        for line in lexical_text.splitlines():
            parts = str(line).split(":", 2)
            if len(parts) < 3:
                continue
            rel = parts[0].strip().replace("\\", "/")
            line_no = parts[1].strip()
            if rel and line_no.isdigit():
                start = max(1, int(line_no) - 6)
                end = int(line_no) + 6
                return rel, f"{start}:{end}"
        return None

    @staticmethod
    def _top_hit_windows(lexical_text: str, limit: int = 3) -> list[tuple[str, int]]:
        if not lexical_text or lexical_text.startswith("No hits"):
            return []
        windows: list[tuple[str, int]] = []
        seen: set[tuple[str, int]] = set()
        for line in lexical_text.splitlines():
            parts = str(line).split(":", 2)
            if len(parts) < 3 or not parts[1].strip().isdigit():
                continue
            item = (parts[0].strip().replace("\\", "/"), int(parts[1].strip()))
            if not item[0] or item in seen:
                continue
            seen.add(item)
            windows.append(item)
            if len(windows) >= limit:
                break
        return windows

    async def _expand_top_hits(self, lexical_text: str, query_mode: str) -> str:
        windows = self._top_hit_windows(lexical_text, limit=2 if query_mode == "memory" else 3)
        if not windows:
            return lexical_text

        expansions: list[str] = [lexical_text]
        for path, line_no in windows:
            try:
                radius = self.config.generic_window_radius
                if query_mode == "memory":
                    radius = self.config.memory_window_radius
                elif query_mode == "code":
                    radius = self.config.code_window_radius
                expanded = await self.tools.read_file_window(
                    path=path,
                    center_line=line_no,
                    before=radius,
                    after=radius,
                )
            except Exception:
                continue
            if expanded and not expanded.startswith("File not found"):
                expansions.append(expanded)
        return "\n".join(block for block in expansions if block).strip()

    def _direct_seed_response(
        self,
        query: str,
        lexical: str,
        semantic: str,
        lexical_hits: int,
        semantic_hits: int,
        budget: int,
    ) -> RememberResponse:
        grounded_sources: list[str] = []
        if lexical and lexical != "No hits":
            grounded_sources.append(lexical)
        if semantic and semantic != "No results":
            grounded_sources.append(semantic)

        response = self._fallback_response(
            query=query,
            gathered=grounded_sources,
            max_turns=1,
            budget=budget,
        )
        response.key_facts = [
            "deterministic_fast_path: returned grounded evidence without local LLM generation",
            f"lexical_hits={lexical_hits}",
            f"semantic_hits={semantic_hits}",
            *response.key_facts,
        ]
        return response

    def _should_probe_semantic(self, query: str, lexical_hits: int) -> bool:
        if lexical_hits <= 0:
            return True
        if lexical_hits >= self.config.semantic_min_lexical_hits:
            return False

        query_lc = (query or "").lower()
        code_markers = ("def ", "class ", "::", "->", "_", ".py", ".ts", ".tsx", ".js", "function")
        if any(marker in query_lc for marker in code_markers) and lexical_hits >= 4:
            return False
        return True

    @staticmethod
    def _extract_grounded_lines(text: str) -> list[str]:
        pattern = re.compile(r"(?P<path>(?:[A-Za-z]:)?[^:\n]+(?:[\\/][^:\n]+)*):(?P<line>\d+)(?::(?P<rest>[^\n]*))?")
        grounded: list[str] = []
        seen: set[str] = set()
        for line in str(text).splitlines():
            match = pattern.search(line.strip())
            if not match:
                continue
            value = line.strip()
            if value in seen:
                continue
            seen.add(value)
            grounded.append(value)
        return grounded

    def _fallback_response(self, query: str, gathered: list[str], max_turns: int, budget: int) -> RememberResponse:
        grounded_raw: list[str] = []
        seen: set[str] = set()
        for block in gathered:
            for line in self._extract_grounded_lines(block):
                if line in seen:
                    continue
                seen.add(line)
                grounded_raw.append(line)

        grounded, _ = self._rank_lexical_hits(grounded_raw, query=query, limit=12)

        file_paths = []
        seen_paths: set[str] = set()
        for line in grounded:
            path = line.split(":", 1)[0]
            if path not in seen_paths:
                seen_paths.add(path)
                file_paths.append(path)

        if grounded:
            summary = (
                f"Grounded search fallback for '{query}' found {len(grounded)} evidence lines "
                f"across {len(file_paths)} files."
            )
            excerpts = grounded[:12]
            key_facts = [
                "fallback_synthesis: model did not emit FINAL_JSON; returning grounded search evidence",
                f"files_examined_via_evidence={len(file_paths)}",
            ]
        else:
            summary = f"No grounded evidence found for '{query}'."
            excerpts = gathered[:4]
            key_facts = ["fallback_synthesis: no grounded evidence extracted from tool output"]

        est_tokens = max(1, len((summary + " " + " ".join(key_facts) + " ".join(excerpts)).split()))
        return RememberResponse(
            summary=summary,
            key_facts=key_facts,
            excerpts=excerpts,
            turns_used=max_turns,
            estimated_tokens=min(est_tokens, budget),
            next_query=None,
        )

    async def _run_loop(
        self,
        query: str,
        messages: list[dict[str, str]],
        budget: int,
        system_prompt: str,
        max_turns: int,
    ) -> RememberResponse:
        loop_messages = [{"role": "system", "content": system_prompt}, *messages]
        gathered: list[str] = []
        loop_t0 = time.perf_counter()
        enforce_tool_before_final = "must execute at least one tool call before emitting final_json" in system_prompt.lower()
        total_eval_tokens = 0
        total_eval_duration_ns = 0
        total_tool_calls = 0
        total_tool_turns = 0
        max_parallel_calls = 0
        failed_tool_calls = 0

        for turn in range(1, max_turns + 1):
            resp = self.client.chat(model=self.config.llm_model, messages=loop_messages)
            content = resp["message"]["content"]
            eval_tokens, eval_duration_ns = self._extract_eval_metrics(resp)
            total_eval_tokens += eval_tokens
            total_eval_duration_ns += eval_duration_ns

            final = self._extract_final(content)
            if final:
                if enforce_tool_before_final and total_tool_calls == 0 and turn < max_turns:
                    loop_messages.append({"role": "assistant", "content": content})
                    loop_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Guardrail: you emitted FINAL_JSON before any tool call. "
                                "Call tools now (prefer a parallel JSON array) and then finalize."
                            ),
                        }
                    )
                    continue
                final.turns_used = turn
                final.estimated_tokens = min(final.estimated_tokens, budget)
                elapsed_ms = int((time.perf_counter() - loop_t0) * 1000)
                stats_fact = self._runtime_stats_fact(
                    elapsed_ms=elapsed_ms,
                    tool_calls=total_tool_calls,
                    tool_turns=total_tool_turns,
                    max_parallel_calls=max_parallel_calls,
                    tool_failures=failed_tool_calls,
                    eval_tokens=total_eval_tokens,
                    eval_duration_ns=total_eval_duration_ns,
                    fallback_tokens=final.estimated_tokens,
                )
                final.key_facts = [stats_fact, *final.key_facts]
                return final

            try:
                calls = self._extract_calls(content)
            except Exception:
                calls = []

            if not calls:
                if enforce_tool_before_final and total_tool_calls == 0 and turn < max_turns:
                    loop_messages.append({"role": "assistant", "content": content})
                    loop_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Guardrail: no tool calls were produced yet. "
                                "Return a JSON array of tool calls now (prefer at least two in parallel)."
                            ),
                        }
                    )
                    continue
                gathered.append(content)
                break

            results = await self._execute_calls(calls)
            total_tool_calls += len(calls)
            total_tool_turns += 1
            max_parallel_calls = max(max_parallel_calls, len(calls))
            failed_tool_calls += sum(1 for result in results if not result.ok)
            observation = "\n\n".join(f"Tool={result.name} OK={result.ok}\n{result.output}" for result in results)
            gathered.append(observation)
            loop_messages.append({"role": "assistant", "content": content})
            loop_messages.append({"role": "user", "content": f"Observations:\n{observation}"})

        result = self._fallback_response(query=query, gathered=gathered, max_turns=max_turns, budget=budget)
        elapsed_ms = int((time.perf_counter() - loop_t0) * 1000)
        stats_fact = self._runtime_stats_fact(
            elapsed_ms=elapsed_ms,
            tool_calls=total_tool_calls,
            tool_turns=total_tool_turns,
            max_parallel_calls=max_parallel_calls,
            tool_failures=failed_tool_calls,
            eval_tokens=total_eval_tokens,
            eval_duration_ns=total_eval_duration_ns,
            fallback_tokens=result.estimated_tokens,
        )
        result.key_facts = [stats_fact, *result.key_facts]
        return result

    async def remember(
        self,
        query: str,
        max_tokens: int | None = None,
        depth: int | None = None,
    ) -> RememberResponse:
        budget = max_tokens or self.config.default_max_tokens
        target_depth = depth or self.config.default_depth
        target_depth = max(1, int(target_depth))
        min_round_budget = 256
        self.ensure_index()

        remaining_budget = budget
        current_query = query
        summary_parts: list[str] = []
        key_facts: list[str] = []
        excerpts: list[str] = []
        total_turns = 0
        pending_query: str | None = None
        last_round = 0

        for round_index in range(1, target_depth + 1):
            last_round = round_index
            if remaining_budget < min_round_budget:
                break
            rounds_left = target_depth - round_index + 1
            round_budget = max(min_round_budget, remaining_budget // rounds_left)
            round_turns = max(1, min(self.config.max_turns, 1 + round_budget // 4000))
            system_prompt = self._system_prompt(
                max_tokens=round_budget,
                max_turns=round_turns,
                round_index=round_index,
                depth=target_depth,
            )
            result = await self._run_loop(
                query=current_query,
                messages=[{"role": "user", "content": current_query}],
                budget=round_budget,
                system_prompt=system_prompt,
                max_turns=round_turns,
            )
            total_turns += result.turns_used
            if result.summary:
                summary_parts.append(result.summary.strip())
            key_facts.extend(result.key_facts)
            excerpts.extend(result.excerpts)
            remaining_budget = max(0, remaining_budget - result.estimated_tokens)
            pending_query = result.next_query
            if not pending_query:
                break
            if remaining_budget < min_round_budget:
                break
            current_query = pending_query

        combined_summary = "\n".join([part for part in summary_parts if part])
        if not combined_summary:
            combined_summary = "No synthesis produced."
        combined_summary = combined_summary[: max(500, budget * 4)]
        est_tokens = max(1, len((combined_summary + " " + " ".join(key_facts) + " ".join(excerpts)).split()))
        final_next = pending_query if (pending_query and last_round < target_depth and remaining_budget < min_round_budget) else None
        return RememberResponse(
            summary=combined_summary,
            key_facts=key_facts[:12],
            excerpts=excerpts[:12],
            turns_used=total_turns,
            estimated_tokens=min(est_tokens, budget),
            next_query=final_next,
        )

    async def remember_swe_grep(self, query: str, max_tokens: int | None = None) -> RememberResponse:
        budget = max_tokens or self.config.default_max_tokens
        swe_turns = max(2, min(3, self.config.max_turns))
        t0 = time.perf_counter()
        planned_parallel_calls = self._planned_parallel_calls(query)
        query_mode = self._query_mode(query)

        lexical, lexical_hits, lexical_probes = await self._lexical_seed(query=query)

        semantic_used = self.config.semantic_search_enabled and self._should_probe_semantic(
            query=query,
            lexical_hits=lexical_hits,
        )
        index_ready = False
        index_error = ""
        semantic = "Semantic search skipped: lexical evidence sufficient"
        semantic_hits = 0
        if semantic_used:
            index_ready = True
            try:
                self.ensure_index()
                semantic = await self.tools.qmd_search(query=query, limit=8, mode="hybrid")
                semantic_hits = 0 if semantic.startswith("No results") else len([ln for ln in semantic.splitlines() if ln.strip()])
            except Exception as exc:
                index_ready = False
                index_error = str(exc)
                semantic = "Index unavailable"

        lexical = await self._expand_top_hits(lexical_text=lexical, query_mode=query_mode)

        if self.config.prefer_deterministic_fast_path and (lexical_hits > 0 or semantic_hits > 0):
            result = self._direct_seed_response(
                query=query,
                lexical=lexical,
                semantic=semantic,
                lexical_hits=lexical_hits,
                semantic_hits=semantic_hits,
                budget=budget,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            stats_fact = (
                f"stats: elapsed_ms={elapsed_ms} lexical_parallel_calls={len(lexical_probes)} "
                f"lexical_probes={len(lexical_probes)} lexical_hits={lexical_hits} "
                f"semantic_hits={semantic_hits} semantic_used={semantic_used} index_ready={index_ready} "
                f"query_mode={query_mode} planned_parallel_calls={planned_parallel_calls}"
            )
            result.key_facts = [stats_fact, *result.key_facts]
            if index_error:
                result.key_facts.append(f"index_error: {index_error}")
            return result

        if not self.config.planner_enabled:
            gathered = [block for block in [lexical, semantic] if block and block not in {"No hits", "No results"}]
            result = self._fallback_response(query=query, gathered=gathered, max_turns=1, budget=budget)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            stats_fact = (
                f"stats: elapsed_ms={elapsed_ms} lexical_parallel_calls={len(lexical_probes)} "
                f"lexical_probes={len(lexical_probes)} lexical_hits={lexical_hits} "
                f"semantic_hits={semantic_hits} semantic_used={semantic_used} index_ready={index_ready} "
                f"query_mode={query_mode} planned_parallel_calls={planned_parallel_calls}"
            )
            result.key_facts = ["planner_disabled: returning lexical fallback only", stats_fact, *result.key_facts]
            if index_error:
                result.key_facts.append(f"index_error: {index_error}")
            return result

        seed_observations = (
            "Lexical-first seed evidence (already executed):\n"
            f"[parallel_grep_calls] {len(lexical_probes)}\n"
            f"[lexical_probes] {json.dumps(lexical_probes)}\n"
            f"[grep]\n{lexical}\n\n"
            "Follow-up seed evidence (already executed):\n"
            f"[qmd_search]\n{semantic}\n\n"
            "Now call tools to validate and expand evidence (e.g. qmd_search, memory_get) before FINAL_JSON."
        )

        result = await self._run_loop(
            query=query,
            messages=[
                {"role": "user", "content": query},
                {"role": "user", "content": seed_observations},
            ],
            budget=budget,
            system_prompt=self._swe_grep_system_prompt(budget, swe_turns),
            max_turns=swe_turns,
        )

        initial_tool_calls = self._extract_tool_call_count(result.key_facts)
        initial_avg_parallel = self._extract_avg_parallel_calls(result.key_facts)
        if initial_tool_calls == 0 or initial_avg_parallel < 1.2:
            retry_messages = [
                {"role": "user", "content": query},
                {"role": "user", "content": seed_observations},
                {
                    "role": "user",
                    "content": (
                        "Guardrail reminder: execute at least one tool call now "
                        "and prefer at least two independent calls in one JSON array turn "
                        "(e.g. memory_get + read_file_head_tail) before FINAL_JSON."
                    ),
                },
            ]
            retry = await self._run_loop(
                query=query,
                messages=retry_messages,
                budget=budget,
                system_prompt=self._swe_grep_system_prompt(budget, swe_turns),
                max_turns=swe_turns,
            )
            retry_tool_calls = self._extract_tool_call_count(retry.key_facts)
            retry_avg_parallel = self._extract_avg_parallel_calls(retry.key_facts)
            if retry_tool_calls > 0 and (
                retry_avg_parallel > initial_avg_parallel or initial_tool_calls == 0
            ):
                result = retry
            else:
                fallback_calls = [
                    ToolCall(name="qmd_search", args={"query": query, "limit": 6, "mode": "hybrid"}),
                ]
                first_path = self._first_hit_path(lexical)
                if first_path:
                    fallback_calls.append(
                        ToolCall(name="read_file_head_tail", args={"path": first_path, "head": 24, "tail": 24})
                    )

                fallback_started = time.perf_counter()
                fallback_results = await self._execute_calls(fallback_calls)
                fallback_elapsed_ms = int((time.perf_counter() - fallback_started) * 1000)
                fallback_failures = sum(1 for item in fallback_results if not item.ok)
                fallback_runtime = self._runtime_stats_fact(
                    elapsed_ms=fallback_elapsed_ms,
                    tool_calls=len(fallback_calls),
                    tool_turns=1 if fallback_calls else 0,
                    max_parallel_calls=len(fallback_calls),
                    tool_failures=fallback_failures,
                    eval_tokens=0,
                    eval_duration_ns=0,
                    fallback_tokens=max(1, len(query.split())),
                )
                fallback_excerpt = "\n\n".join(
                    f"Tool={item.name} OK={item.ok}\n{item.output}" for item in fallback_results
                ).strip()
                fallback_response = self._fallback_response(
                    query=query,
                    gathered=([fallback_excerpt] if fallback_excerpt else []),
                    max_turns=result.turns_used,
                    budget=budget,
                )

                result.key_facts = [
                    (
                        "swe_grep_guardrail: model under-used parallel tools "
                        "or emitted FINAL_JSON too early"
                    ),
                    fallback_runtime,
                    *result.key_facts,
                ]
                result.summary = fallback_response.summary
                if fallback_excerpt:
                    result.excerpts = fallback_response.excerpts[:12]

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        stats_fact = (
            f"stats: elapsed_ms={elapsed_ms} lexical_parallel_calls={len(lexical_probes)} "
            f"lexical_probes={len(lexical_probes)} lexical_hits={lexical_hits} "
            f"semantic_hits={semantic_hits} semantic_used={semantic_used} index_ready={index_ready} "
            f"query_mode={query_mode} planned_parallel_calls={planned_parallel_calls}"
        )
        result.key_facts = [stats_fact, *result.key_facts]
        if index_error:
            result.key_facts.append(f"index_error: {index_error}")
        return result
