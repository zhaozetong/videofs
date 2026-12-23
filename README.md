<div align="center">
<h1> VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces (AAAI 2027 Oral) </h1>

<a href="https://arxiv.org/abs/2612.12509"><img src="https://img.shields.io/badge/arXiv-2612.12509-red"></a>
<a href="https://github.com/zhaozetong/videofs"><img src="https://img.shields.io/badge/Github-Project page-blue" alt="Project Page"></a>


**Zetong Zhao**<sup>1</sup>, **Pengyu Wang**<sup>1</sup>, **Benfeng Xu**<sup>3</sup>, **Shaohan Wang**<sup>1</sup>, **Zheren Fu**<sup>1,*</sup>, **Licheng Zhang**<sup>2</sup>

<sup>1</sup> University of Science and Technology of China &nbsp;&nbsp;  
<sup>2</sup> Institute of Automation  
<sup>3</sup> Metastone Technology

</div>





## Abstract

Answering a question about a long video can require connecting events minutes
apart or reading a number that appears for just a second. **VideoFS** organizes
the entire timeline into a searchable workspace of timestamped text files.
A multimodal agent searches these files to locate relevant moments, then
follows timestamps back to the original frames to verify visual details.

<p align="center">
  <a href="docs/figures/motivation.png">
    <img src="docs/figures/motivation.png" width="500" alt="Figure 1. Motivation">
  </a>
  <br>
  <strong>Figure 1. Motivation</strong>
</p>

## Method

VideoFS operates in two stages. **Offline**, it builds one workspace per
video that the agent reuses across questions. **Online**, the agent searches
the captions and follows timestamps to verify details in the original frames
when needed.

<p align="center">
  <a href="docs/figures/framework.png">
    <img src="docs/figures/framework.png" width="100%" alt="Figure 2. VideoFS Framework">
  </a>
  <br>
  <strong>Figure 2. VideoFS Framework</strong>
</p>

### (1) Offline workspace construction

VideoFS samples frames uniformly across the video to create `overview.txt`,
then generates a caption for each one-minute segment. Each caption filename
identifies a time range, and timestamps within the file mark specific moments.

```text
workspace/<video-id>/
├── metadata.txt
├── overview.txt               # whole-video summary
├── workspace.json
├── caption/
│   ├── 00m00s-01m00s.txt
│   ├── ...
│   └── 17m00s-18m00s.txt
├── subtitle/                  # optional
└── _cache/                    # per-question cache
```

### (2) Online evidence search

The agent can combine file operations and visual tools across multiple rounds.

| Tool | Purpose |
| --- | --- |
| `grep` | Find matching lines in captions and subtitles. |
| `read_file` | Read a file or a range of lines. |
| `read_files` | Read up to five files together to follow an event across segments. |
| `browse_frames` | Scan a time range to locate an event. |
| `inspect_frames` | Examine high-resolution frames around a timestamp for fine details. |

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

Copy `.env.example` to `.env` and set the API keys for your endpoints.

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

Build a workspace for each video before evaluation. With `--concurrency 4`,
the runner processes four videos in parallel and answers each video's questions
in sequence.

Each question produces a JSON file with the answer, agent trace, and resource
usage. `summary.json` reports accuracy, latency, token usage, and frame counts.
Video-MME v2 also includes the official Group Score.

See the [evaluation guide](docs/evaluation.md) for data layout, resuming runs,
and metric definitions.

## Source layout

```text
src/videofs/
├── agent.py                  # main tool-calling loop and trace recording
├── builder.py                # video-to-workspace materialization
├── clients.py                # Chat Completions and Responses protocols
├── prompts.py                # agent prompts
├── tools/                    # workspace and video tools
└── evaluation/               # Video-MME v2 and LVBench adapters
```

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
