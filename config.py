"""Settings in one place: model, prices, limits and the expected CSV shape."""
import os

MODEL = os.environ.get("OPENAI_MODEL", "gpt-6.1-terra")
JUDGE_MODEL = os.environ.get("OPENAI_JUDGE_MODEL", MODEL)

# USD per 1 million tokens: (input, output). Standard tier.
# Source: https://developers.openai.com/api/docs/pricing, checked 2026-12-28.
# A model missing from this table still works, but its cost is reported as unknown.
PRICES = {
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.1-sol": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-4.1-mini": (0.40, 1.60),
}

MAX_MODEL_CALLS = 8          # per chat turn, including attempts that fail
MAX_TOOL_ROWS = 50           # rows, groups or episodes in one tool result
OPENAI_TIMEOUT_S = 60        # per model call
RATE_LIMIT_RETRIES = 2       # per turn; every retry uses up one of the model calls
RATE_LIMIT_WAIT_S = 20       # used when a 429 has no retry-after header
EVAL_WORKERS = int(os.environ.get("EVAL_WORKERS", "4"))   # eval cases run in parallel
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

INTERVAL_MINUTES = 5         # what one log row covers, by definition of the CSV format
NUMERIC_COLUMNS = ["battery_pct", "nitrogen_applied_l", "distance_m"]
COLUMNS = ["ts", "robot_id", "field", "state", *NUMERIC_COLUMNS]
STATES = ["applying", "driving", "charging", "idle", "fault"]
