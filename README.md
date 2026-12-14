<div align="center">
<h1> VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces (AAAI 2027) </h1>

<a href="https://arxiv.org/abs/2612.12509"><img src="https://img.shields.io/badge/arXiv-2612.12509-red"></a>
<a href="https://github.com/zhaozetong/videofs"><img src="https://img.shields.io/badge/Github-Project page-blue" alt="Project Page"></a>


**Zetong Zhao**<sup>1</sup>, **Pengyu Wang**<sup>1</sup>, **Benfeng Xu**<sup>3</sup>, **Shaohan Wang**<sup>1</sup>, **Zheren Fu**<sup>1,*</sup>, **Licheng Zhang**<sup>2</sup>

<sup>1</sup> University of Science and Technology of China &nbsp;&nbsp;  
<sup>2</sup> Institute of Automation  
<sup>3</sup> Metastone Technology

</div>





## Abstract

VideoFS turns a long video into a question-independent plain-text workspace and
lets a multimodal language-model agent investigate that workspace with ordinary
file operations. The agent searches and reads timestamped captions first, then
checks source frames only when the text is insufficient.

This repository contains only the mainline method. It does not include retrieval
ablations, shell access, SAM, experimental workspace layouts, or historical
provider adapters.

<p align="center">
  <a href="docs/figures/motivation.png">
    <img src="docs/figures/motivation.png" width="500" alt="Figure 1. Motivation">
  </a>
  <br>
  <strong>Figure 1. Motivation</strong>
</p>

## Method

<p align="center">
  <a href="docs/figures/framework.png">
    <img src="docs/figures/framework.png" width="100%" alt="Figure 2. VideoFS Framework">
  </a>
  <br>
  <strong>Figure 2. VideoFS Framework</strong>
</p>

The offline stage samples each one-minute segment uniformly, generates a visual
caption, and writes the result into a searchable directory:

```text
workspace/<video-id>/
├── metadata.txt
├── overview.txt
├── workspace.json
├── caption/
│   ├── 00m00s-01m00s.txt
│   └── ...
├── subtitle/                  # optional
└── _cache/                    # per-question notes and compressed tool results
```

The online agent has exactly six tools:

- `grep`
- `read_file`
- `read_files`
- `browse_frames`
- `inspect_frames`
- `write_note`

No tool or model fallback is enabled implicitly. The reasoning model, caption
model, endpoint protocol, and API-key environment variable are explicit command
arguments.

## Installation

Python 3.10 or newer is required. Run the commands below from this repository.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Evaluation adapters require PyArrow:

```bash
pip install -e '.[evaluation]'
```

Copy `.env.example` to `.env` and fill only the endpoints you use. Never commit
`.env`.

## Build a workspace

The paper configuration uses 60-second segments, 40 frames per segment, and 40
frames for the whole-video overview:

```bash
videofs build /path/to/video.mp4 \
  --workspace-root /path/to/workspaces \
  --video-id example \
  --caption-model qwen3-vl-8b-instruct \
  --caption-api-base http://127.0.0.1:8000/v1 \
  --caption-api-key-env VIDEOFS_CAPTION_API_KEY \
  --caption-non-reasoning
```

Pass `--subtitles /path/to/file.srt` or a word-level JSONL file to materialize
the optional `subtitle/` directory.

## Answer one question

```bash
videofs answer \
  --workspace /path/to/workspaces/example \
  --video /path/to/video.mp4 \
  --question 'What happens after the person enters the room? A. ... B. ...' \
  --model gpt-5-mini \
  --api-base https://api.example.com/v1 \
  --api-key-env VIDEOFS_API_KEY \
  --output trace.json \
  --no-subtitles
```

For an OpenAI Responses-compatible endpoint, add `--protocol responses`.

## Evaluate

#### Video-MME v2:

```bash
videofs eval-videomme-v2 \
  --parquet /path/to/test.parquet \
  --video-dir /path/to/video_data \
  --workspace-dir /path/to/workspaces \
  --output-dir /path/to/results \
  --video-ids-file docs/splits/videomme_v2_long.txt \
  --model gpt-5-mini \
  --api-base https://api.example.com/v1 \
  --api-key-env VIDEOFS_API_KEY \
  --no-subtitles \
  --concurrency 4
```

#### LVBench:

```bash
videofs eval-lvbench \
  --parquet /path/to/train-00000-of-00001.parquet \
  --video-dir /path/to/videos \
  --workspace-dir /path/to/workspaces \
  --output-dir /path/to/lvbench-results \
  --model gpt-5-mini \
  --api-base https://api.example.com/v1 \
  --api-key-env VIDEOFS_API_KEY \
  --no-subtitles \
  --concurrency 4
```

Concurrency counts videos; questions within each video run sequentially.
Build a workspace for each video before evaluation. The evaluator does not
build missing workspaces.

The runner saves one JSON file per question. Restarting the same command skips
all existing records, including failed records. To retry a failed request,
move its JSON file outside the output directory first, then rerun the command.
Keep the moved record to preserve its error and usage history.

See [evaluation details](docs/evaluation.md) for data layout, settings, and
measurement definitions.

Each record contains:

- parsed and raw answers;
- the complete model/tool trajectory, including failed attempts;
- wall-clock online inference latency measured with a monotonic clock;
- prompt and completion tokens, including visual subcalls;
- tool counts, frames viewed, and visual time intervals;
- the exact system prompt and initial workspace context.

`summary.json` reports accuracy over the requested question set, missing and
invalid predictions, average online latency, token usage, and frame usage.
Video-MME v2 summaries also include its official grouped nonlinear metric.

## Source layout

```text
src/videofs/
├── agent.py                  # main tool-calling loop and trace recording
├── builder.py                # video-to-workspace materialization
├── clients.py                # Chat Completions and Responses protocols
├── prompts.py                # mainline XML prompts
├── tools/                    # text, visual, and note tools
└── evaluation/               # Video-MME v2 and LVBench adapters
```

The original experiment repository remains separate and is not required by this
package.

## Citation

If you find VideoFS useful for your research, please cite:

```bibtex
@article{zhao2026videofs,
  title={VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces},
  author={Zhao, Zetong and Wang, Pengyu and Xu, Benfeng and Wang, Shaohan and Fu, Zheren and Zhang, Licheng},
  journal={arXiv preprint arXiv:2612.12509},
  year={2026}
}
```

## License

VideoFS is released under the [MIT License](LICENSE).
