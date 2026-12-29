"""Read-only tools the model can call. Plain pandas over one Dataset: no OpenAI code here.

Rules shared by every tool:
- Times are UTC. start is inclusive and end is exclusive.
- Blank cells are unknown: skipped and counted, never treated as 0.
- One row covers config.INTERVAL_MINUTES, so a duration is rows x interval.
- A result lists at most config.MAX_TOOL_ROWS items and says when it was truncated.
"""
import json
import re

import pandas as pd

import config
from datasets import Dataset, iso


class ToolError(ValueError):
    """Bad arguments. The message goes back to the model so it can correct the call."""


# ---------- shared helpers ----------

def parse_time(value: str | None, name: str) -> pd.Timestamp | None:
    if value is None:
        return None
    if isinstance(value, str) and re.match(r"\d{4}-\d{2}-\d{2}", value):
        try:
            time = pd.Timestamp(value)
            return time.tz_localize("UTC") if time.tzinfo is None else time.tz_convert("UTC")
        except ValueError:
            pass
    raise ToolError(f"{name}={value!r} is not an ISO 8601 date or datetime such as 2026-01-31.")


def check_list(values: list[str] | None, name: str, allowed: list[str] | None = None) -> None:
    if values is None:
        return
    if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
        raise ToolError(f"{name} must be null or a non-empty list of strings.")
    unknown = [v for v in values if allowed is not None and v not in allowed]
    if unknown:
        raise ToolError(f"{name} has unknown value(s) {unknown}. Allowed: {allowed}.")


def check_limit(limit: int | None) -> int:
    """The row cap: whatever the model asks for, it never gets more than MAX_TOOL_ROWS."""
    if limit is None:
        return config.MAX_TOOL_ROWS
    if type(limit) is not int or limit < 1:
        raise ToolError("limit must be null or a whole number of at least 1.")
    return min(limit, config.MAX_TOOL_ROWS)


def filter_rows(dataset: Dataset, robot_ids=None, states=None, fields=None,
                start=None, end=None) -> tuple[pd.DataFrame, list[str]]:
    """Apply the filters. Return (matching rows, warnings the model should know about)."""
    check_list(robot_ids, "robot_ids")
    check_list(fields, "fields")
    check_list(states, "states", config.STATES)
    start_time, end_time = parse_time(start, "start"), parse_time(end, "end")
    if start_time is not None and end_time is not None and start_time >= end_time:
        raise ToolError("start must be before end. end is exclusive: one day is that date to the next date.")

    rows, warnings = dataset.df, []
    for column, wanted, known in [("robot_id", robot_ids, dataset.profile["robot_ids"]),
                                  ("field", fields, dataset.profile["fields"]),
                                  ("state", states, None)]:
        if wanted is None:
            continue
        unknown = [value for value in wanted if known is not None and value not in known]
        if unknown:
            warnings.append(f"{unknown} not found in column {column}. This dataset has: "
                            f"{known[:config.MAX_TOOL_ROWS]}.")
        blank = int(rows[column].isna().sum())
        if blank:
            warnings.append(f"{blank} row(s) with a blank {column} cannot match this filter.")
        rows = rows[rows[column].isin(wanted)]

    if start_time is not None or end_time is not None:
        blank = int(rows["ts"].isna().sum())
        if blank:
            warnings.append(f"{blank} row(s) with a blank ts are left out of this time filter.")
        first, last = dataset.df["ts"].min(), dataset.df["ts"].max()
        covered_end = last + pd.Timedelta(minutes=config.INTERVAL_MINUTES)
        if (start_time is not None and not first <= start_time < covered_end) or (
                end_time is not None and not first < end_time <= covered_end):
            warnings.append(f"The requested time range is partly or fully outside the data, "
                            f"which covers {iso(first)} to {iso(covered_end)}.")
    if start_time is not None:
        rows = rows[rows["ts"] >= start_time]
    if end_time is not None:
        rows = rows[rows["ts"] < end_time]
    if rows.empty:
        warnings.append("No rows match these filters.")
    return rows, warnings


def json_value(value):
    """pandas value -> JSON value: missing becomes None, timestamps become ISO text."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return iso(value)
    return round(float(value), 6) if isinstance(value, float) else value


def format_minutes(minutes: float) -> str:
    hours, rest = divmod(round(minutes), 60)
    return f"{hours} h {rest} min" if hours else f"{rest} min"


# ---------- tool 1: query_rows ----------

def query_rows(dataset: Dataset, robot_ids=None, states=None, fields=None, start=None, end=None,
               columns=None, sort_by=None, descending=None, limit=None, offset=None) -> dict:
    """Return the matching rows themselves, one page at a time."""
    check_list(columns, "columns", config.COLUMNS)
    if sort_by is not None and sort_by not in config.COLUMNS:
        raise ToolError(f"Unknown sort_by {sort_by!r}. Allowed: {config.COLUMNS}.")
    if offset is not None and (type(offset) is not int or offset < 0):
        raise ToolError("offset must be null or a whole number of at least 0.")
    limit, offset = check_limit(limit), offset or 0

    rows, warnings = filter_rows(dataset, robot_ids, states, fields, start, end)
    # A stable sort keeps the stored time order for equal values. Blanks go last.
    rows = rows.sort_values(sort_by or "ts", ascending=not descending, kind="stable")
    page = rows.iloc[offset:offset + limit][columns or config.COLUMNS]
    next_offset = offset + len(page)
    truncated = next_offset < len(rows)
    return {
        "matched_rows": len(rows),
        "returned_rows": len(page),
        "truncated": truncated,
        "next_offset": next_offset if truncated else None,
        "missing_values": {name: int(rows[name].isna().sum()) for name in page.columns},
        "rows": [{name: json_value(value) for name, value in row.items()} for row in page.to_dict("records")],
        "warnings": warnings,
    }


# ---------- tool 2: aggregate_runs ----------

OPERATIONS = ["sum", "mean", "min", "max", "count", "litres_per_km"]
GROUP_COLUMNS = ["robot_id", "field", "state", "date"]


def summarize(rows: pd.DataFrame, operation: str, metric: str | None) -> dict:
    """One aggregate over all the given rows, with the counts needed to judge it."""
    logged_minutes = len(rows) * config.INTERVAL_MINUTES
    summary = {"matched_rows": len(rows), "logged_minutes": logged_minutes,
               "logged_duration": format_minutes(logged_minutes)}

    if operation == "litres_per_km":
        litres = rows["nitrogen_applied_l"].sum(min_count=1)     # min_count=1: all blank -> missing, not 0
        km = rows["distance_m"].sum(min_count=1) / 1000
        ratio = litres / km if pd.notna(km) and km > 0 else None
        return {"value": json_value(ratio), "total_litres": json_value(litres), "total_km": json_value(km),
                "missing_litres": int(rows["nitrogen_applied_l"].isna().sum()),
                "missing_distance": int(rows["distance_m"].isna().sum()), **summary}
    if metric is None:                                           # count without a metric counts rows
        return {"value": len(rows), **summary}

    values = rows[metric]
    known = int(values.count())                                  # count() skips blanks
    if operation == "count":
        value = known
    elif operation == "sum":
        value = values.sum(min_count=1)
    else:
        value = values.agg(operation)                            # mean, min, max also skip blanks
    return {"value": json_value(value), "known_values": known, "missing_values": len(rows) - known, **summary}


def aggregate_runs(dataset: Dataset, operation, metric=None, group_by=None, robot_ids=None, states=None,
                   fields=None, start=None, end=None, descending=None, limit=None) -> dict:
    """Aggregate over ALL matching rows, then cap how many groups are listed."""
    if operation not in OPERATIONS:
        raise ToolError(f"Unknown operation {operation!r}. Allowed: {OPERATIONS}.")
    if metric is not None and metric not in config.NUMERIC_COLUMNS:
        raise ToolError(f"Unknown metric {metric!r}. Allowed: {config.NUMERIC_COLUMNS}.")
    if metric is None and operation in ("sum", "mean", "min", "max"):
        raise ToolError(f"operation '{operation}' needs a metric: one of {config.NUMERIC_COLUMNS}.")
    check_list(group_by, "group_by", GROUP_COLUMNS)
    limit = check_limit(limit)

    rows, warnings = filter_rows(dataset, robot_ids, states, fields, start, end)
    result = {"operation": operation, "metric": metric, "overall": summarize(rows, operation, metric)}
    if group_by:
        rows = rows.assign(date=rows["ts"].dt.strftime("%Y-%m-%d"))
        groups = []
        for keys, group in rows.groupby(group_by, dropna=False):  # dropna=False keeps blank keys visible
            names = {name: json_value(key) for name, key in zip(group_by, keys)}
            groups.append({**names, **summarize(group, operation, metric)})

        sign = 1 if descending is False else -1                  # largest first unless asked otherwise
        groups.sort(key=lambda g: (g["value"] is None, sign * (g["value"] or 0),
                                   [str(g[name]) for name in group_by]))    # ties: by group name
        result.update(total_groups=len(groups), truncated=len(groups) > limit, groups=groups[:limit])
        if "robot_id" in group_by:
            known_robots = dataset.profile["robot_ids"]
            seen = set(rows["robot_id"].dropna())
            absent = [r for r in known_robots if r not in seen and (robot_ids is None or r in robot_ids)]
            result["robots_with_no_matching_rows"] = absent[:config.MAX_TOOL_ROWS]
    used = ["nitrogen_applied_l", "distance_m"] if operation == "litres_per_km" else [metric] if metric else []
    for name in used:
        blank = int(rows[name].isna().sum())
        if blank:
            warnings.append(f"{blank} matching row(s) have a blank {name}: skipped, so the true value may differ.")
    result["warnings"] = warnings
    return result


# ---------- tool 3: state_episodes ----------

def state_episodes(dataset: Dataset, state, robot_ids=None, start=None, end=None,
                   newest_first=None, limit=None) -> dict:
    """Join consecutive rows in one state into episodes, so 3 fault rows in a row are 1 fault."""
    check_list([state], "state", config.STATES)
    limit = check_limit(limit)
    # Do not filter by state yet: rows in other states are what separates two episodes.
    rows, warnings = filter_rows(dataset, robot_ids, None, None, start, end)
    unusable = rows["robot_id"].isna() | rows["ts"].isna()
    if unusable.any():
        warnings.append(f"{int(unusable.sum())} row(s) with a blank robot_id or ts cannot be placed in an episode.")
    rows = rows[~unusable].sort_values(["robot_id", "ts"], kind="stable")
    if rows["state"].isna().any():
        warnings.append(f"{int(rows['state'].isna().sum())} row(s) with a blank state were treated as "
                        "ending an episode.")
    if start is not None or end is not None:
        warnings.append("Only rows inside the time range were used: an episode crossing its edge is cut there.")

    interval = pd.Timedelta(minutes=config.INTERVAL_MINUTES)
    previous = rows.shift()                                      # the row before, for comparison
    starts_new_episode = ((rows["robot_id"] != previous["robot_id"]) | (rows["state"] != previous["state"])
                          | (rows["ts"] - previous["ts"] > interval))
    rows = rows.assign(episode=starts_new_episode.cumsum())      # rows of one episode share a number

    episodes = []
    for _, group in rows[rows["state"] == state].groupby("episode"):
        first, last = group.iloc[0], group.iloc[-1]
        minutes = (last["ts"] + interval - first["ts"]).total_seconds() / 60
        episodes.append({"robot_id": first["robot_id"], "start": iso(first["ts"]), "end": iso(last["ts"] + interval),
                         "duration_minutes": minutes, "duration": format_minutes(minutes), "rows": len(group)})
    episodes.sort(key=lambda e: (e["start"], e["robot_id"]), reverse=bool(newest_first))
    total_minutes = sum(e["duration_minutes"] for e in episodes)
    return {"state": state, "total_episodes": len(episodes), "total_rows": sum(e["rows"] for e in episodes),
            "total_minutes": total_minutes, "total_duration": format_minutes(total_minutes),
            "truncated": len(episodes) > limit, "episodes": episodes[:limit], "warnings": warnings}


# ---------- dispatch ----------

TOOLS = {"query_rows": query_rows, "aggregate_runs": aggregate_runs, "state_episodes": state_episodes}


def run_tool(dataset: Dataset, name: str, arguments_json: str) -> dict:
    """Run one tool call from the model. Never raises: every problem becomes {"error": ...}."""
    if name not in TOOLS:
        return {"error": f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}."}
    try:
        arguments = json.loads(arguments_json)
        if not isinstance(arguments, dict):
            raise ToolError("Arguments must be a JSON object.")
        result = TOOLS[name](dataset, **arguments)
        json.dumps(result, allow_nan=False)      # the model and the trace both need valid JSON
        return result
    except json.JSONDecodeError as error:
        return {"error": f"Arguments are not valid JSON: {error}"}
    except ToolError as error:
        return {"error": str(error)}
    except Exception as error:                   # includes TypeError for unexpected argument names
        return {"error": f"{name} failed: {type(error).__name__}: {error}"}


# ---------- JSON schemas sent to the model (strict mode: every key required, optional = nullable) ----------

def optional(kind: str, description: str, **extra) -> dict:
    return {"type": [kind, "null"], "description": description, **extra}


def function_schema(name: str, description: str, properties: dict) -> dict:
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}


ROBOTS = {"robot_ids": optional("array", "Robots to include. null = all.", items={"type": "string"})}
TIMES = {
    "start": optional("string", "Start in UTC, inclusive, e.g. 2026-01-31 or 2026-01-31T13:00:00Z. null = no limit."),
    "end": optional("string", "End in UTC, EXCLUSIVE. For one whole day use the next date. null = no limit."),
}
FILTERS = {
    **ROBOTS,
    "states": optional("array", "States to include. null = all.", items={"type": "string", "enum": config.STATES}),
    "fields": optional("array", "Fields to include. null = all.", items={"type": "string"}),
    **TIMES,
}
LIMIT = {"limit": optional("integer", f"How many to list, at most {config.MAX_TOOL_ROWS}. null = {config.MAX_TOOL_ROWS}.")}

SCHEMAS = [
    function_schema(
        "aggregate_runs",
        "Compute a total, average, minimum, maximum or count over ALL matching rows, optionally per group. "
        "Every result also has logged_duration, the time those rows cover. For time spent in a state use "
        "operation=count, metric=null, states=[that state] and read logged_duration. litres_per_km is total "
        "litres / total km (metric=null). Compare several robots in one call with group_by=['robot_id'].",
        {"operation": {"type": "string", "enum": OPERATIONS},
         "metric": optional("string", "Column to aggregate. null for litres_per_km and for counting rows.",
                            enum=[*config.NUMERIC_COLUMNS, None]),
         "group_by": optional("array", "Group columns; date is the UTC day. null = one overall value.",
                              items={"type": "string", "enum": GROUP_COLUMNS}),
         **FILTERS,
         "descending": optional("boolean", "Order groups by value. null or true = largest first."),
         **LIMIT}),
    function_schema(
        "state_episodes",
        "List continuous episodes of one state with start, end and duration. Use this for how many times and "
        "when something happened, such as faults: several consecutive rows are ONE episode.",
        {"state": {"type": "string", "enum": config.STATES}, **ROBOTS, **TIMES,
         "newest_first": optional("boolean", "true = latest episode first. null = oldest first."), **LIMIT}),
    function_schema(
        "query_rows",
        "Read individual log rows, for a value at a specific time or the row with the highest or lowest value. "
        "Do not add rows up yourself: use aggregate_runs for totals.",
        {**FILTERS,
         "columns": optional("array", "Columns to return. null = all.",
                             items={"type": "string", "enum": config.COLUMNS}),
         "sort_by": optional("string", "Column to sort by. null = ts.", enum=[*config.COLUMNS, None]),
         "descending": optional("boolean", "true = largest or latest first. null = false."),
         **LIMIT, "offset": optional("integer", "Rows to skip, for the next page. null = 0.")}),
]
