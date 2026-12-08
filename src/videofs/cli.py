"""Command-line interface for building, answering, and evaluating."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from .agent import VideoFSAgent
from .builder import WorkspaceBuilder
from .clients import OpenAICompatibleClient
from .config import AgentConfig, ApiConfig, BuildConfig
from .evaluation.common import EvaluationRunner, atomic_write_json
from .evaluation.lvbench import load_lvbench
from .evaluation.videomme_v2 import (
    append_official_scores,
    load_videomme_v2,
    read_video_id_file,
)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="videofs")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_build_parser(subparsers)
    _add_answer_parser(subparsers)
    _add_evaluation_parser(subparsers, "eval-videomme-v2")
    _add_evaluation_parser(subparsers, "eval-lvbench")
    args = parser.parse_args(argv)
    if args.command == "build":
        _run_build(args)
    elif args.command == "answer":
        _run_answer(args)
    elif args.command == "eval-videomme-v2":
        _run_evaluation(args, dataset="videomme_v2")
    elif args.command == "eval-lvbench":
        _run_evaluation(args, dataset="lvbench")


def _add_api_arguments(parser: argparse.ArgumentParser, prefix: str = "") -> None:
    option_prefix = f"{prefix}-" if prefix else ""
    destination_prefix = f"{prefix}_" if prefix else ""
    environment_prefix = f"VIDEOFS_{prefix.upper()}_" if prefix else "VIDEOFS_"
    model_default = os.environ.get(f"{environment_prefix}MODEL")
    api_base_default = os.environ.get(f"{environment_prefix}API_BASE")
    key_environment_default = f"{environment_prefix}API_KEY"
    protocol_default = os.environ.get(
        f"{environment_prefix}API_PROTOCOL", "chat_completions"
    )
    parser.add_argument(
        f"--{option_prefix}model",
        dest=f"{destination_prefix}model",
        default=model_default,
        required=model_default is None,
    )
    parser.add_argument(
        f"--{option_prefix}api-base",
        dest=f"{destination_prefix}api_base",
        default=api_base_default,
        required=api_base_default is None,
    )
    parser.add_argument(
        f"--{option_prefix}api-key-env",
        dest=f"{destination_prefix}api_key_env",
        default=key_environment_default,
    )
    parser.add_argument(
        f"--{option_prefix}protocol",
        dest=f"{destination_prefix}protocol",
        choices=["chat_completions", "responses"],
        default=protocol_default,
    )
    parser.add_argument(
        f"--{option_prefix}non-reasoning",
        dest=f"{destination_prefix}non_reasoning",
        action="store_true",
    )
    parser.add_argument(
        f"--{option_prefix}reasoning-effort",
        dest=f"{destination_prefix}reasoning_effort",
        default="medium",
    )


def _add_build_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("build", help="Build a text workspace from one video")
    parser.add_argument("video")
    parser.add_argument("--workspace-root", required=True)
    parser.add_argument("--video-id")
    parser.add_argument("--title")
    parser.add_argument("--subtitles")
    parser.add_argument("--segment-seconds", type=int, default=60)
    parser.add_argument("--frames-per-segment", type=int, default=40)
    parser.add_argument("--overview-frames", type=int, default=40)
    parser.add_argument("--caption-workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    _add_api_arguments(parser, prefix="caption")


def _add_answer_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("answer", help="Answer one question from a workspace")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--output")
    parser.add_argument("--no-subtitles", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=15)
    _add_api_arguments(parser)


def _add_evaluation_parser(
    subparsers: argparse._SubParsersAction, command: str
) -> None:
    parser = subparsers.add_parser(command)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--workspace-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--video-ids-file")
    parser.add_argument("--no-subtitles", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=15)
    _add_api_arguments(parser)


def _api_config(args: argparse.Namespace, prefix: str = "") -> ApiConfig:
    field_prefix = f"{prefix}_" if prefix else ""
    key_variable = getattr(args, f"{field_prefix}api_key_env")
    api_key = os.environ.get(key_variable, "")
    api_base = getattr(args, f"{field_prefix}api_base")
    if not api_key and not api_base.startswith(("http://127.0.0.1", "http://localhost")):
        raise RuntimeError(f"environment variable {key_variable} is not set")
    return ApiConfig(
        model=getattr(args, f"{field_prefix}model"),
        base_url=api_base,
        api_key=api_key or "EMPTY",
        protocol=getattr(args, f"{field_prefix}protocol"),
        reasoning_model=not getattr(args, f"{field_prefix}non_reasoning"),
        reasoning_effort=getattr(args, f"{field_prefix}reasoning_effort"),
    )


def _run_build(args: argparse.Namespace) -> None:
    client = OpenAICompatibleClient(_api_config(args, prefix="caption"))
    builder = WorkspaceBuilder(
        client,
        BuildConfig(
            segment_seconds=args.segment_seconds,
            frames_per_segment=args.frames_per_segment,
            overview_frames=args.overview_frames,
            caption_workers=args.caption_workers,
            overwrite=args.overwrite,
        ),
    )
    output = builder.build(
        video_path=args.video,
        workspace_root=args.workspace_root,
        video_id=args.video_id,
        title=args.title,
        subtitle_path=args.subtitles,
    )
    print(output)


def _run_answer(args: argparse.Namespace) -> None:
    client = OpenAICompatibleClient(_api_config(args))
    agent = VideoFSAgent(
        workspace=args.workspace,
        video_path=args.video,
        client=client,
        config=AgentConfig(max_iterations=args.max_iterations),
        no_subtitles=args.no_subtitles,
    )
    trace = agent.run(args.question)
    if args.output:
        atomic_write_json(Path(args.output), trace)
    print(json.dumps(trace, ensure_ascii=False, indent=2))


def _run_evaluation(args: argparse.Namespace, dataset: str) -> None:
    selected_ids = read_video_id_file(args.video_ids_file) if args.video_ids_file else None
    if dataset == "videomme_v2":
        rows = load_videomme_v2(args.parquet, selected_ids)
    else:
        rows = load_lvbench(args.parquet, selected_ids)
    runner = EvaluationRunner(
        api_config=_api_config(args),
        agent_config=AgentConfig(max_iterations=args.max_iterations),
        workspace_dir=args.workspace_dir,
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        no_subtitles=args.no_subtitles,
        concurrency=args.concurrency,
    )
    summary = runner.run(rows)
    if dataset == "videomme_v2":
        summary = append_official_scores(runner, rows, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
