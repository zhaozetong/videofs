# Evaluation

Use the evaluation commands in the [README](../README.md).

## Data

Download videos and annotations from the dataset authors. Name videos
`<video_id>.mp4` and build a workspace for each video before evaluation.

| Dataset | Video list | Videos | Questions |
|---|---|---:|---:|
| Video-MME v2 Long | `docs/splits/videomme_v2_long.txt` | 152 | 608 |
| LVBench | All videos in the annotation file | 103 | 1549 |

The Video-MME v2 Long list contains video IDs. Videos and annotations are not included.
Commands use paths relative to the repository root.

## Run and resume

Set the model, API endpoint, and API-key environment variable in the command.
Concurrency counts videos; questions within each video run sequentially.
Both evaluators default to 15 agent iterations per question.

Rerun the same command to resume. Existing result files are skipped, including
failed ones. To retry a failed question, move its result file outside the output
directory first.

## Output

Each question has a JSON file with its answer, model and tool calls, time, and
token usage. `summary.json` reports accuracy and average usage. Video-MME v2
also reports group score.

Accuracy uses all requested questions. Time is measured per question, including
retries. Token usage includes the agent and visual model calls returned by the API.
