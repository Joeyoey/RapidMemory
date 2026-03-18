import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env_path(key: str, default: str) -> Path:
    value = os.environ.get(key)
    return Path(value) if value else Path(default)


def _env_first(*keys: str, default: str) -> str:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default


class RememberConfig(BaseModel):
    memory_root: Path = Field(default=Path("."))
    search_root: Path = Field(default=Path("."))
    index_dir: Path = Field(default=Path("data/index"))
    cache_dir: Path = Field(default=Path("data/cache"))
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    llm_model: str = Field(
        default=_env_first("REMEMBER_INFERENCE_MODEL", "override_inference_model", default="smollm2:135m")
    )
    default_depth: int = Field(default=2, ge=1, le=6)
    openclaw_endpoint: str | None = Field(default=None)
    openclaw_enabled: bool = Field(default=False)
    prefer_deterministic_fast_path: bool = Field(default=True)
    planner_enabled: bool = Field(default=False)
    include_globs: list[str] = Field(
        default_factory=lambda: [
            "**/*.md",
            "**/*.txt",
            "**/*.py",
            "**/*.js",
            "**/*.ts",
            "**/*.tsx",
            "**/*.json",
            "**/*.yml",
            "**/*.yaml",
            "**/*.toml",
        ]
    )
    exclude_globs: list[str] = Field(
        default_factory=lambda: [
            ".git/**",
            ".tmp_autoresearch/**",
            ".venv/**",
            "benchmarks/**",
            "node_modules/**",
            "dist/**",
            "build/**",
            "artifacts/**",
            "data/index/**",
            "**/__pycache__/**",
        ]
    )
    max_turns: int = Field(default=4, ge=1, le=8)
    target_parallel_calls: int = Field(default=8, ge=2, le=8)
    optimized_parallel_calls: int = Field(default=5, ge=2, le=8)
    generic_parallel_calls: int = Field(default=2, ge=2, le=8)
    sparse_recovery_enabled: bool = Field(default=True)
    sparse_recovery_threshold: int = Field(default=3, ge=0, le=20)
    sparse_recovery_calls: int = Field(default=8, ge=1, le=8)
    memory_window_radius: int = Field(default=6, ge=1, le=40)
    code_window_radius: int = Field(default=10, ge=1, le=80)
    generic_window_radius: int = Field(default=8, ge=1, le=80)
    targeted_log_templates_enabled: bool = Field(default=False)
    targeted_release_templates_enabled: bool = Field(default=True)
    targeted_path_globs_enabled: bool = Field(default=True)
    answer_line_ranking_enabled: bool = Field(default=True)
    probe_planner_path: Path | None = Field(default=None)
    probe_planner_blend: float = Field(default=0.0, ge=0.0, le=4.0)
    default_max_tokens: int = Field(default=15000, ge=1024, le=20000)
    semantic_search_enabled: bool = Field(default=False)
    semantic_min_lexical_hits: int = Field(default=12, ge=0, le=500)
    semantic_top_k: int = Field(default=6, ge=1, le=50)
    bm25_top_k: int = Field(default=8, ge=1, le=50)
    chunk_size_chars: int = Field(default=1600, ge=200)
    chunk_overlap_chars: int = Field(default=200, ge=0)

    def with_root(self, project_root: Path) -> "RememberConfig":
        return self.model_copy(
            update={
                "memory_root": (project_root / self.memory_root).resolve(),
                "search_root": (project_root / self.search_root).resolve(),
                "index_dir": (project_root / self.index_dir).resolve(),
                "cache_dir": (project_root / self.cache_dir).resolve(),
                "probe_planner_path": (
                    (project_root / self.probe_planner_path).resolve() if self.probe_planner_path else None
                ),
            }
        )
