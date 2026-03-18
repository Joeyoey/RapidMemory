from typing import Any, Literal
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    name: Literal[
        "qmd_search",
        "memory_get",
        "grep",
        "glob",
        "read_file_head_tail",
        "read_file_window",
        "semantic_batch_search",
        "summarize_chunk",
    ]
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    name: str
    ok: bool = True
    output: str


class RememberResponse(BaseModel):
    summary: str
    key_facts: list[str]
    excerpts: list[str]
    turns_used: int
    estimated_tokens: int
    next_query: str | None = None
