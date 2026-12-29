"""Hand-written tracing: one Trace per chat turn, holding an ordered list of timed steps.

A Trace is a local object created inside run_chat, never a global, so parallel turns
cannot mix steps. Only finished traces are shared, in one dictionary behind a lock.
"""
import copy
import math
import threading
import time
import uuid
from datetime import datetime, timezone

import config

_traces: dict[str, dict] = {}      # trace_id -> finished trace
_lock = threading.Lock()


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Price one model call, or None when we have no price for the model."""
    if model not in config.PRICES:
        return None
    input_price, output_price = config.PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


class Trace:
    def __init__(self, dataset_id: str, source: str, messages: list[dict], related_trace_id: str | None = None):
        self.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        self.dataset_id = dataset_id
        self.source = source                              # "chat", "eval" or "eval_score"
        self.messages = messages
        self.related_trace_id = related_trace_id          # eval_score only: the turn that was graded
        self.steps: list[dict] = []
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")   # label and sorting only
        self._clock_start = time.perf_counter()           # all durations use this monotonic clock

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._clock_start) * 1000

    def start_step(self, kind: str, name: str, **details) -> dict:
        """kind is "model", "tool" or "wait". details are stored on the step as they are."""
        step = {"step_id": len(self.steps) + 1, "kind": kind, "name": name, "start_ms": self._now_ms(),
                "duration_ms": None, "status": "running", "error": None, **details}
        self.steps.append(step)
        return step

    def end_step(self, step: dict, error: str | None = None, **details) -> None:
        step["duration_ms"] = self._now_ms() - step["start_ms"]
        step["status"] = "error" if error else "ok"
        step["error"] = error
        step.update(details)

    def finish(self, outcome: str, reply: str, error: str | None = None) -> dict:
        """Close the turn, store a snapshot and return it. outcome: answered, failed or capped."""
        for step in self.steps:
            if step["status"] == "running":               # an unexpected exception skipped end_step
                self.end_step(step, error=error or "The step did not finish.")
        duration_ms = self._now_ms()
        trace = {
            "trace_id": self.trace_id, "dataset_id": self.dataset_id, "source": self.source,
            "related_trace_id": self.related_trace_id, "started_at": self.started_at,
            "question": self.messages[-1]["content"], "messages": self.messages,
            "outcome": outcome, "reply": reply, "error": error, "duration_ms": duration_ms,
            "overhead_ms": duration_ms - sum(step["duration_ms"] for step in self.steps),
            "totals": step_totals(self.steps), "slowest": slowest_step(self.steps, duration_ms), "steps": self.steps,
        }
        trace = copy.deepcopy(trace)                      # later changes elsewhere cannot alter the record
        with _lock:
            _traces[self.trace_id] = trace
        return trace


def step_totals(steps: list[dict]) -> dict:
    """Add up the steps. A model call that failed has no usage: counted as unknown, not as zero."""
    model_steps = [step for step in steps if step["kind"] == "model"]
    usages = [step["usage"] for step in model_steps if step.get("usage")]
    costs = [step["cost_usd"] for step in model_steps if step.get("cost_usd") is not None]
    return {
        "model_calls": len(model_steps),
        "tool_calls": sum(step["kind"] == "tool" for step in steps),
        "input_tokens": sum(usage["input_tokens"] for usage in usages),
        "output_tokens": sum(usage["output_tokens"] for usage in usages),
        "cost_usd": sum(costs),
        "calls_without_usage": len(model_steps) - len(usages),
        "calls_without_cost": len(model_steps) - len(costs),
    }


def slowest_step(steps: list[dict], duration_ms: float) -> str | None:
    """One line for the top of the waterfall, e.g. '68% of the time was model call 2'."""
    if not steps or not duration_ms:
        return None
    step = max(steps, key=lambda s: s["duration_ms"])
    return f"{round(100 * step['duration_ms'] / duration_ms)}% of the time was {step['name']}"


# ---------- reading stored traces ----------

def get_trace(trace_id: str) -> dict | None:
    with _lock:
        return _traces.get(trace_id)


def all_traces() -> list[dict]:
    with _lock:
        return list(_traces.values())


SUMMARY_KEYS = ["trace_id", "dataset_id", "source", "related_trace_id", "question", "outcome", "started_at",
                "duration_ms"]


def list_summaries() -> list[dict]:
    """Every trace without its steps, newest first."""
    newest_first = sorted(all_traces(), key=lambda trace: trace["started_at"], reverse=True)
    return [{key: trace[key] for key in SUMMARY_KEYS} | trace["totals"] for trace in newest_first]


def nearest_rank_p95(values: list[float]) -> float | None:
    """The smallest value that at least 95% of the values are less than or equal to."""
    if not values:
        return None
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def analytics() -> dict:
    """Totals worked out from the stored traces on every request, so they cannot drift.

    eval_score traces (the judge) are real spend, so they count in calls, tokens and cost.
    They are not chat turns, so they do not count in turns, latency or the failure share.
    """
    traces = all_traces()
    turns = [trace for trace in traces if trace["source"] != "eval_score"]
    latencies = [turn["duration_ms"] for turn in turns]
    failed = sum(turn["outcome"] == "failed" for turn in turns)
    capped = sum(turn["outcome"] == "capped" for turn in turns)
    by_tool: dict[str, int] = {}
    for trace in traces:
        for step in trace["steps"]:
            if step["kind"] == "tool":
                by_tool[step["name"]] = by_tool.get(step["name"], 0) + 1

    def total(key: str, group: list[dict]):
        return sum(trace["totals"][key] for trace in group)

    scoring = [trace for trace in traces if trace["source"] == "eval_score"]
    return {
        "turns": len(turns),
        "chat_turns": sum(turn["source"] == "chat" for turn in turns),
        "eval_turns": sum(turn["source"] == "eval" for turn in turns),
        "scoring_calls": total("model_calls", scoring),
        "model_calls": total("model_calls", traces),
        "tool_calls": total("tool_calls", traces),
        "tool_calls_by_name": dict(sorted(by_tool.items())),
        "input_tokens": total("input_tokens", traces),
        "output_tokens": total("output_tokens", traces),
        "cost_usd": total("cost_usd", traces),
        "scoring_cost_usd": total("cost_usd", scoring),
        "calls_without_usage": total("calls_without_usage", traces),
        "calls_without_cost": total("calls_without_cost", traces),
        "average_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_latency_ms": nearest_rank_p95(latencies),
        "failed_turns": failed,
        "capped_turns": capped,
        "failed_or_capped_share": (failed + capped) / len(turns) if turns else None,
    }
