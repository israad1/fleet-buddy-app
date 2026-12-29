# Fleet Buddy

Upload a CSV of robot run logs and ask questions about it in plain English. The model never sees the
rows. It answers by calling small pandas tools on the server. Every turn is traced, so you can see where
the time and money went, and an evaluation run checks the answers against known ones.

Python, FastAPI, pandas, the OpenAI Responses API, and plain HTML/CSS/JS. Everything is in memory.

## Run it

```bash
python -m venv .venv                 # Python 3.11 or newer
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...            # your key; never commit it
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and upload `robot_runs.csv`. The file is not in this repo; it comes from the
[assignment link](https://drive.google.com/file/d/1pLBGFjjUQOgusCJbXRtnaa0C7njCJ3Qn/view?usp=sharing).

- **Chat**: ask a question, then click the trace ID under the reply.
- **Traces & analytics**: totals, the trace table, the waterfall (click a bar for its details), two charts.
- **Evaluations**: runs `evals.json` on the uploaded file.

Optional environment variables: `OPENAI_MODEL` (default `gpt-6.1-terra`), `OPENAI_JUDGE_MODEL` (default: the
same model) and `EVAL_WORKERS` (default 4; use 1 if your key has a low rate limit). Prices are in `config.py`.

## Test it

```bash
python -m pytest -q                    # no key, network or official CSV needed
python scripts/verify_evals.py         # recompute the eval answers; needs robot_runs.csv in the repo root
python scripts/calibrate_judge.py      # grade the grader; needs the key, costs about $0.01
```

## How a question is answered

1. `POST /datasets` parses the CSV and stores a DataFrame and a **profile** (columns, dates, robots, blanks).
2. `POST /datasets/{id}/chat` receives the whole conversation. `run_chat` sends it with instructions that
   contain the profile, but no rows.
3. The model asks for a tool. The server runs it, returns the result, and calls the model again, until the
   model replies in text.
4. The finished trace is stored. `/traces`, `/analytics` and the page all read that one record.

| Endpoint | Purpose |
|---|---|
| `POST /datasets` | Upload a CSV (form field `file`). Returns `dataset_id` and `profile` |
| `POST /datasets/{id}/chat` | `{"messages": [...]}` in; `reply`, `trace_id`, `outcome` out |
| `POST /datasets/{id}/evals` | A list of `{messages, expected}` in; pass rate and per-case results out |
| `GET /evals` | The bundled `evals.json` |
| `GET /traces`, `GET /traces/{id}` | Summaries, newest first, or one full trace |
| `GET /analytics` | Totals across all traces |

```bash
curl -F file=@robot_runs.csv http://127.0.0.1:8000/datasets

curl http://127.0.0.1:8000/datasets/DATASET_ID/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"How many times did MR-03 fault, and when?"}]}'

curl http://127.0.0.1:8000/datasets/DATASET_ID/evals -H 'Content-Type: application/json' -d @evals.json
```

Errors: 400 for a CSV with the wrong shape or values, 422 for a malformed request, 404 for an unknown ID. A turn
that fails (for example OpenAI is down) returns **502 with the same body as a success**: a readable `reply`, the
`trace_id`, and `outcome: "failed"`. A capped turn returns 200 with `outcome: "capped"`.

## Decisions

### Tools
Three general tools instead of one per question, so questions and files we have not seen still work.

| Tool | Answers |
|---|---|
| `aggregate_runs` | "How much, how long, which most?" Sum, mean, min, max, count or litres per km, with filters and groups |
| `state_episodes` | "How many times, and when?" Joins consecutive rows of one state into episodes |
| `query_rows` | "What was the value at 13:00?" The rows themselves, sorted and paged |

- **Limits.** A result lists at most 50 rows, groups or episodes and says when it was cut. Totals are computed over
  all matching rows first, so the cut never changes a number.
- **Bad calls.** Invalid JSON, wrong arguments, an unknown tool or an exception becomes `{"error": ...}`. The model
  reads it and can try again.
- **Dates.** UTC. `start` is included and `end` is not, so one day is that date to the next.
- **Blank cells** can appear in any column. They are skipped and counted, never read as 0. If every value is blank,
  the answer is `null`. Non-blank malformed values are rejected at upload, with the column and row.
- **Durations.** One row covers 5 minutes, as the brief defines it, so time in a state is rows × 5. If a file's rows are
  not 5 minutes apart, the profile carries a warning.
- **Faults.** MR-03 has 7 fault rows but 3 faults. An episode ends when the state changes or there is a gap in the log.
- **Litres per km** is total litres ÷ total km, never an average of per-row ratios.
- **Duplicates** (same robot and time) are kept, because they may be real, with a warning in the profile.
- **Extra columns** are ignored and listed in the profile. Their names are not sent to the model.

### The loop
At most 8 model calls. If the 8th still asks for a tool, the turn ends as `capped` and the trace names what was not
run. The SDK's hidden retries are off, because they would look like one slow call. Rate limits (429) are retried up
to twice, as a visible `wait` step, and each retry uses up one of the 8 calls. Requests use `store=False`; the server
keeps no conversation.

### The trace
One trace per turn: the question and messages, the reply, the outcome, totals, and a **flat, ordered list of steps**.
Each step has a kind (`model`, `tool` or `wait`), start, duration, status and error. Model steps add tokens, price and
output. Tool steps add the call ID, arguments and result.

I chose this shape because it is exactly what a waterfall needs, and one record answers "what happened and why was it
slow?". Steps run one after another, so `duration = sum of steps + overhead`, and the overhead is shown rather than
hidden. Each turn owns its own `Trace` object. Only finished traces are shared, behind a lock, so parallel chats cannot mix.

- **Cost** = (input tokens × input price + output tokens × output price) ÷ 1,000,000, using
  [OpenAI's prices](https://developers.openai.com/api/docs/pricing) checked on 2026-12-28. This is an estimate: cached
  input is really cheaper, and cache writes cost slightly more. Reasoning tokens are already inside the output count. With no
  price or no usage, the cost is reported as unknown, not zero.
- **p95 latency** is nearest-rank: the smallest latency that at least 95% of turns do not exceed.

### Scoring, and why I trust it
Correct replies vary ("210.49 L", "about 210.5 litres", "205 minutes"), so a separate model call grades each one
against the expected answer, with strict rules and a structured pass/fail plus reason. I trust it because:

- The expected answers were computed from the CSV by a script that shares no code with the app.
- The judge was tested on 16 labelled replies, many wrong in one detail. It agreed on 16 of 16.
- A failed turn, a capped turn or a judge error can never pass.

Scoring calls get their own linked trace. They count in model calls, tokens and cost, but not as turns or in latency.
The judge is still a model and can be wrong, so every result shows the reply, the reason and both traces.

## Results on 2026-12-28

| Check | Result |
|---|---|
| Offline tests, also from a clean copy with a new environment and no key | 105 passed |
| Expected answers vs. the independent script | 14 of 14 match (CSV SHA-256 `c62e96d6…e941763d9`) |
| Live evaluations with `gpt-6.1-terra`, one run | 14 of 14 passed |
| Live judge calibration | 16 of 16 |
| Live chats on a second CSV (new robots and dates, blanks, an instruction hidden in a field name) | 3 of 3 correct |

One run is a small sample, and model output can vary between runs.

## Limits and next steps

- Restarting the server clears everything, nothing is evicted, and it must run as one process.
- Durations assume 5-minute rows. Duplicate rows are counted twice.
- A time filter cuts episodes at its edges, so a fault that crosses midnight appears in both days.

Next I would save datasets and traces to SQLite so they survive a restart, and add harder eval cases run several times
each, to measure how stable the answers are.
