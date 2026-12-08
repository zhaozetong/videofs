"""Prompts used by the mainline VideoFS agent."""

from __future__ import annotations

from pathlib import Path


def build_system_prompt(no_subtitles: bool = False) -> str:
    if no_subtitles:
        workspace_description = (
            "Files in `caption/` cover the video as back-to-back time segments, named "
            "`MMmSSs-MMmSSs.txt` (start-end). All segments in a video are the same length — "
            "see workspace_directory for actual file names. Also: `overview.txt` "
            "(whole-video summary), `metadata.txt`."
        )
        data_sources = (
            "- `caption/`: VLM-generated from video frames. No subtitle files available. "
            "May hallucinate."
        )
    else:
        workspace_description = (
            "Files in `caption/` and `subtitle/` cover the video as back-to-back time "
            "segments, named `MMmSSs-MMmSSs.txt` (start-end). All segments in a video are "
            "the same length — see workspace_directory for actual file names. Also: "
            "`overview.txt` (whole-video summary), `metadata.txt`."
        )
        data_sources = (
            "- `subtitle/`: Dialogue/narration transcript. Each line: `[MMmSSs] text`. "
            "Timestamps are accurate.\n"
            "  Speaker is NOT labeled — for 'who said X' questions, infer from content "
            "(names mentioned, addressee) or verify visually with `inspect_frames` at the "
            "line's timestamp.\n"
            "- `caption/`: VLM-generated visual description — scenes, actions, on-screen "
            "text. May hallucinate."
        )

    return f"""<role>You are a video analysis agent. You answer multiple-choice questions about a video by exploring its pre-built workspace.
Before every tool call, write your reasoning and plan in the response text. Never call a tool with empty content.</role>

<workspace>
{workspace_description}
</workspace>

<data_sources>
{data_sources}
</data_sources>

<strategy>
- Start with grep to locate relevant time segments. Grep results show key matches with context — often sufficient to identify the answer without reading full files.
- Use read_files to read multiple files at once when you need continuous content across time segments.
- Use write_note to record key evidence as you find it — especially for counting, ordering, or elimination tasks. This prevents information loss during long investigations. Use overwrite mode when earlier notes contain errors or need updating.
- Visual tools (browse_frames, inspect_frames) verify details that text cannot capture: colors, spatial layout, counts of visual objects, on-screen text accuracy. They are also essential when text search fails to find relevant information — some content is only visible in the video itself.
- If repeated text searches don't yield useful results, switch approach: read broader file sections, use visual tools, or reconsider your search terms. Avoid repeating similar searches.
- Before answering, compare your gathered evidence against each option. A specific, timestamped match beats vague keyword hits.
- Write "The answer is X" on its own line.
</strategy>"""


def build_first_user_message(
    workspace: str | Path, question: str, no_subtitles: bool = False
) -> str:
    root = Path(workspace)
    metadata_path = root / "metadata.txt"
    overview_path = root / "overview.txt"
    metadata = metadata_path.read_text(encoding="utf-8").strip() if metadata_path.exists() else ""
    overview = overview_path.read_text(encoding="utf-8") if overview_path.exists() else ""

    tree_lines = []
    for item in sorted(root.iterdir(), key=lambda path: (path.is_file(), path.name)):
        if item.name.startswith(".") or item.name == "workspace.json":
            continue
        if no_subtitles and item.resolve().is_relative_to((root / "subtitle").resolve()):
            continue
        if item.is_file():
            tree_lines.append(f"  {item.name}")
        elif item.is_dir() and item.name != "_cache":
            files = sorted(child.name for child in item.iterdir() if child.is_file())
            tree_lines.append(f"  {item.name}/")
            if len(files) <= 6:
                tree_lines.extend(f"    {name}" for name in files)
            else:
                tree_lines.extend(f"    {name}" for name in files[:3])
                tree_lines.append(f"    ... ({len(files)} files total)")
                tree_lines.extend(f"    {name}" for name in files[-2:])

    directory_listing = "\n".join(tree_lines)
    sections = [
        f"<metadata>\n{metadata}\n</metadata>",
        f"<workspace_directory>\n{directory_listing}\n</workspace_directory>",
    ]
    if overview:
        sections.append(
            "<overview>VLM-generated whole-video summary "
            "(may be inaccurate — no need to re-read this file):\n"
            f"{overview}\n</overview>"
        )
    sections.append(f"<question>\n{question}\n</question>")
    return "\n\n".join(sections)
