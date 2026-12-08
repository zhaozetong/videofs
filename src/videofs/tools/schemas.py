"""OpenAI function schemas for the mainline VideoFS tool surface."""

from __future__ import annotations


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search workspace text files for keyword(s) (literal, case-insensitive). "
                "Use '|' to OR multiple keywords, e.g. 'spoon|fork|knife'. "
                "Returns up to 10 matching files with context lines around each match. "
                "Use `path` to scope search to a directory or file. "
                "Use `offset` to paginate when more files match than shown."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": (
                            "Search keyword(s). Use '|' for OR, e.g. "
                            "'dance|dancing|dancer'. Case-insensitive."
                        ),
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "Search scope (default: all .txt files). Examples: 'caption/', "
                            "'subtitle/', 'caption/12m00s-13m00s.txt'. Must be ONE path — do "
                            "NOT pass pipe-separated lists like 'caption/|subtitle/'. To search "
                            "both directories, call grep twice."
                        ),
                    },
                    "offset": {
                        "type": "integer",
                        "description": (
                            "Skip first N matching files (default: 0). Use to paginate when "
                            "results show more files."
                        ),
                    },
                },
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browse_frames",
            "description": (
                "Browse a time range of the video. Samples ~32 frames and sends to a VLM "
                "for text description. Good for scene overview, identifying actions/events, "
                "and reading on-screen text that captions may have missed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_time": {
                        "type": "string",
                        "description": "Start time, e.g. '05m30s' or '330'",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "End time, e.g. '06m30s' or '390'",
                    },
                    "query": {
                        "type": "string",
                        "description": "What to look for or describe",
                    },
                },
                "required": ["start_time", "end_time", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_frames",
            "description": (
                "Closely inspect a specific moment in the video. Samples 5 high-resolution "
                "frames around the timestamp (±2s), analyzes them with a vision model, and "
                "returns a detailed text description. Use when you need fine visual details: "
                "reading text/numbers on screen, identifying colors, counting objects, spatial layout."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timestamp": {
                        "type": "string",
                        "description": "Time to inspect, e.g. '05m30s' or '330'",
                    },
                    "query": {
                        "type": "string",
                        "description": (
                            "What to look for (e.g. 'read the scoreboard', 'count people on "
                            "stage'). Helps focus the analysis."
                        ),
                    },
                },
                "required": ["timestamp"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a workspace file with line numbers. Returns up to 30 lines per call by "
                "default. Use start_line/end_line to read a specific range."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "File path to read (relative to workspace). Example: "
                            "'caption/12m00s-13m00s.txt'"
                        ),
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Start line number (1-indexed, inclusive). Default: 1",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": (
                            "End line number (1-indexed, inclusive). Default: start_line + 29"
                        ),
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_files",
            "description": (
                "Read up to 5 workspace files at once. Returns full content of each file, "
                "concatenated. Use when you need to read multiple consecutive files (e.g. "
                "several subtitle or caption files covering a time range)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of file paths (max 5). Example: "
                            "['subtitle/05m00s-06m00s.txt', 'subtitle/06m00s-07m00s.txt']"
                        ),
                    }
                },
                "required": ["paths"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": (
                "Append to your scratchpad at `_cache/scratchpad.md`. The scratchpad is kept "
                "verbatim across context compression, so it functions as long-term memory for "
                "the investigation — unlike other tool results which may be summarized as the "
                "conversation grows. mode='append' (default) adds to the end; mode='overwrite' "
                "replaces the file. Returns the full scratchpad after writing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": (
                            "The note to record, or the complete replacement content (when "
                            "mode='overwrite'). Include timestamps and specific details."
                        ),
                    },
                    "mode": {
                        "type": "string",
                        "description": (
                            "Write mode: 'append' (default) adds to the end; 'overwrite' "
                            "replaces the entire scratchpad."
                        ),
                    },
                },
                "required": ["content"],
            },
        },
    },
]

TOOL_NAMES = frozenset(item["function"]["name"] for item in TOOL_DEFINITIONS)
