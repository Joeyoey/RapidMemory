from __future__ import annotations

import asyncio
from pathlib import Path

from .config import RememberConfig
from .subagent import RememberSubagent


def remember(
    query: str,
    directory: str | Path = ".",
    token_limit: int | None = None,
    depth: int | None = None,
    project_root: str | Path = ".",
    max_tokens: int | None = None,
) -> dict:
    """Main-agent friendly entrypoint.

    Example:
        result = remember("notes about project alpha", directory=".", token_limit=12000, depth=2)
    """
    resolved_limit = token_limit if token_limit is not None else (max_tokens or 15000)
    root = Path(project_root).resolve()
    scope = Path(directory)
    cfg = RememberConfig(
        memory_root=scope,
        search_root=scope,
        default_max_tokens=resolved_limit,
    )
    agent = RememberSubagent(cfg, project_root=root)
    response = asyncio.run(agent.remember(query=query, max_tokens=resolved_limit, depth=depth))
    return response.model_dump()
