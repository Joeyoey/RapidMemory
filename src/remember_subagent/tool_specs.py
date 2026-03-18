TOOL_SCHEMAS = {
    "tools": [
        {
            "name": "qmd_search",
            "description": "Hybrid BM25 + vector search across indexed repository chunks.",
            "parameters": {
                "query": {"type": "string", "required": True},
                "limit": {"type": "int", "default": 20},
                "mode": {"type": "string", "default": "hybrid"},
            },
        },
        {
            "name": "memory_get",
            "description": "Read a line range from a file (path + line range).",
            "parameters": {
                "path": {"type": "string", "required": True},
                "line_range": {"type": "string", "required": True},
            },
        },
        {
            "name": "grep",
            "description": "Fast regex-style lexical search across configured repository files; returns file:line with matches.",
            "parameters": {
                "pattern": {"type": "string", "required": True},
                "path_glob": {"type": "string", "default": "memory/**/*.md"},
                "limit": {"type": "int", "default": 200},
            },
        },
        {
            "name": "glob",
            "description": "List files matching a glob pattern for discovery.",
            "parameters": {
                "path_glob": {"type": "string", "default": "memory/**"},
                "limit": {"type": "int", "default": 200},
            },
        },
        {
            "name": "read_file_head_tail",
            "description": "Read the head and tail of a file for quick context.",
            "parameters": {
                "path": {"type": "string", "required": True},
                "head": {"type": "int", "default": 40},
                "tail": {"type": "int", "default": 40},
            },
        },
        {
            "name": "read_file_window",
            "description": "Read a focused line window around a known hit line for fast expansion.",
            "parameters": {
                "path": {"type": "string", "required": True},
                "center_line": {"type": "int", "required": True},
                "before": {"type": "int", "default": 8},
                "after": {"type": "int", "default": 8},
            },
        },
        {
            "name": "semantic_batch_search",
            "description": "Vector search across multiple query variants in one call.",
            "parameters": {
                "queries": {"type": "list", "required": True},
                "top_k": {"type": "int", "default": 5},
            },
        },
        {
            "name": "summarize_chunk",
            "description": "Compress text focused on the query intent.",
            "parameters": {
                "text": {"type": "string", "required": True},
                "focus": {"type": "string", "required": True},
            },
        },
    ]
}
