"""Every expected number here can be checked by hand against FLEET_CSV in conftest.py."""
import json

import pytest

import config
import tools
from conftest import make_dataset
from tools import ToolError, aggregate_runs, query_rows, run_tool, state_episodes

DAY_1 = {"start": "2026-03-01", "end": "2026-03-02"}


# ---------- filters ----------

def test_end_is_exclusive_and_start_is_inclusive(fleet):
    rows = query_rows(fleet, start="2026-03-01T00:05:00Z", end="2026-03-01T00:10:00Z")["rows"]
    assert {row["ts"] for row in rows} == {"2026-03-01T00:05:00Z"}
    assert query_rows(fleet, **DAY_1)["matched_rows"] == 8     # midnight on 2 March is not included


def test_no_match_is_an_informative_empty_result(fleet):
    result = query_rows(fleet, start="2030-01-01")
    assert result["matched_rows"] == 0 and result["rows"] == []
    assert any("outside the data" in warning for warning in result["warnings"])

    result = aggregate_runs(fleet, "sum", "nitrogen_applied_l", robot_ids=["R99"])
    assert result["overall"]["value"] is None                  # unknown, not 0
    assert "R99" in result["warnings"][0] and "R1" in result["warnings"][0]


def test_rows_with_a_blank_ts_are_left_out_of_time_filters():
    dataset = make_dataset("2026-03-01T00:00:00Z,R1,N,idle,50,1,0\n,R1,N,idle,50,2,0\n")
    result = aggregate_runs(dataset, "sum", "nitrogen_applied_l", start="2026-03-01")
    assert result["overall"]["value"] == 1
    assert "1 row(s) with a blank ts" in result["warnings"][0]


@pytest.mark.parametrize("arguments, message", [
    ({"start": "today"}, "ISO 8601"),
    ({"start": 20260301}, "ISO 8601"),
    ({"start": "2026-03-02", "end": "2026-03-01"}, "before end"),
    ({"robot_ids": []}, "non-empty"),
    ({"robot_ids": "R1"}, "non-empty list"),
    ({"states": ["sleeping"]}, "Allowed"),
    ({"columns": ["password"]}, "Allowed"),
    ({"sort_by": "password"}, "Allowed"),
    ({"limit": 0}, "limit"),
    ({"offset": -1}, "offset"),
])
def test_bad_arguments_raise_tool_error(fleet, arguments, message):
    with pytest.raises(ToolError, match=message):
        query_rows(fleet, **arguments)


# ---------- query_rows ----------

def test_rows_are_capped_at_50_and_can_be_paged():
    body = "".join(f"2026-03-01T{i // 60:02d}:{i % 60:02d}:00Z,R1,N,idle,50,1,0\n" for i in range(60))
    dataset = make_dataset(body)
    first = query_rows(dataset, limit=1000)
    assert (first["returned_rows"], first["matched_rows"], first["truncated"]) == (50, 60, True)
    second = query_rows(dataset, offset=first["next_offset"])
    assert (second["returned_rows"], second["truncated"], second["next_offset"]) == (10, False, None)
    # Aggregates use all 60 rows, not the 50 that fit in a page.
    assert aggregate_runs(dataset, "sum", "nitrogen_applied_l")["overall"]["value"] == 60


def test_sorting_is_stable_and_blanks_go_last(fleet):
    result = query_rows(fleet, columns=["robot_id", "battery_pct"], sort_by="battery_pct", descending=True)
    assert result["rows"][0] == {"robot_id": "R1", "battery_pct": 95}
    assert result["rows"][-1]["battery_pct"] is None
    assert result["missing_values"] == {"robot_id": 0, "battery_pct": 1}


# ---------- aggregate_runs ----------

def test_sum_per_robot_with_missing_values_disclosed(fleet):
    result = aggregate_runs(fleet, "sum", "nitrogen_applied_l", ["robot_id"], **DAY_1)
    assert [(g["robot_id"], g["value"]) for g in result["groups"]] == [("R1", 30), ("R2", 5)]
    assert (result["groups"][0]["known_values"], result["groups"][0]["missing_values"]) == (3, 1)
    assert "blank nitrogen_applied_l" in result["warnings"][-1]


@pytest.mark.parametrize("operation, expected", [("mean", 88.333333), ("min", 80), ("max", 95), ("count", 3)])
def test_other_operations_skip_blanks(fleet, operation, expected):
    result = aggregate_runs(fleet, operation, "battery_pct", robot_ids=["R1"], **DAY_1)
    assert result["overall"]["value"] == expected
    assert result["overall"]["matched_rows"] == 4              # row count and value count differ


def test_all_blank_values_give_null_not_zero(fleet):
    result = aggregate_runs(fleet, "sum", "distance_m", start="2026-03-02")
    assert result["overall"]["value"] is None and result["overall"]["matched_rows"] == 1


def test_time_in_a_state_is_rows_times_interval(fleet):
    result = aggregate_runs(fleet, "count", robot_ids=["R1"], states=["charging"], **DAY_1)
    assert result["overall"]["logged_minutes"] == 10
    assert tools.format_minutes(205) == "3 h 25 min"


def test_litres_per_km_divides_totals(fleet):
    result = aggregate_runs(fleet, "litres_per_km", group_by=["robot_id"], **DAY_1)
    assert [(g["robot_id"], g["value"]) for g in result["groups"]] == [("R1", 10), ("R2", 10)]  # tie: by name
    parked = aggregate_runs(fleet, "litres_per_km", states=["charging"])
    assert parked["overall"]["value"] is None                  # 0 km: no division by zero


def test_robots_without_matching_rows_are_listed(fleet):
    result = aggregate_runs(fleet, "count", group_by=["robot_id"], states=["fault"])
    assert result["robots_with_no_matching_rows"] == ["R1"]


def test_group_by_date_and_ascending_order(fleet):
    result = aggregate_runs(fleet, "sum", "nitrogen_applied_l", ["date"], descending=False)
    assert [(g["date"], g["value"]) for g in result["groups"]] == [("2026-03-01", 35), ("2026-03-02", 40)]


def test_groups_are_capped_after_sorting():
    body = "".join(f"2026-03-01T00:00:00Z,R{i:02d},N,idle,50,{i},0\n" for i in range(60))
    result = aggregate_runs(make_dataset(body), "sum", "nitrogen_applied_l", ["robot_id"])
    assert (len(result["groups"]), result["total_groups"], result["truncated"]) == (50, 60, True)
    assert result["groups"][0]["robot_id"] == "R59"            # the largest survives the cut
    assert result["overall"]["value"] == sum(range(60))


def test_blank_group_key_is_visible():
    dataset = make_dataset("2026-03-01T00:00:00Z,,N,idle,50,1,0\n2026-03-01T00:00:00Z,R1,N,idle,50,2,0\n")
    groups = aggregate_runs(dataset, "sum", "nitrogen_applied_l", ["robot_id"])["groups"]
    assert [(g["robot_id"], g["value"]) for g in groups] == [("R1", 2), (None, 1)]


@pytest.mark.parametrize("arguments", [
    {"operation": "median"}, {"operation": "sum"}, {"operation": "sum", "metric": "robot_id"},
    {"operation": "count", "group_by": ["ts"]},
])
def test_aggregate_rejects_bad_arguments(fleet, arguments):
    with pytest.raises(ToolError):
        aggregate_runs(fleet, **arguments)


# ---------- state_episodes ----------

def test_consecutive_fault_rows_are_one_episode_and_gaps_split(fleet):
    result = state_episodes(fleet, "fault")
    assert (result["total_rows"], result["total_episodes"], result["total_minutes"]) == (3, 2, 15)
    assert result["episodes"][0] == {
        "robot_id": "R2", "start": "2026-03-01T00:05:00Z", "end": "2026-03-01T00:15:00Z",
        "duration_minutes": 10, "duration": "10 min", "rows": 2}
    assert state_episodes(fleet, "fault", newest_first=True)["episodes"][0]["start"] == "2026-03-01T01:00:00Z"


def test_a_state_change_or_another_robot_ends_an_episode():
    dataset = make_dataset("2026-03-01T00:00:00Z,R1,N,fault,50,0,0\n2026-03-01T00:05:00Z,R1,N,,50,0,0\n"
                           "2026-03-01T00:10:00Z,R1,N,fault,50,0,0\n2026-03-01T00:15:00Z,R2,N,fault,50,0,0\n")
    result = state_episodes(dataset, "fault")
    assert result["total_episodes"] == 3
    assert "blank state" in result["warnings"][0]


def test_episodes_are_capped():
    states = ["fault", "idle"] * 60
    body = "".join(f"2026-03-01T{i * 5 // 60:02d}:{i * 5 % 60:02d}:00Z,R1,N,{s},50,0,0\n" for i, s in enumerate(states))
    result = state_episodes(make_dataset(body), "fault")
    assert (result["total_episodes"], len(result["episodes"]), result["truncated"]) == (60, 50, True)


# ---------- dispatch and schemas ----------

@pytest.mark.parametrize("name, arguments, message", [
    ("drop_table", "{}", "Unknown tool"),
    ("query_rows", "{not json", "not valid JSON"),
    ("query_rows", "", "not valid JSON"),
    ("query_rows", "[1]", "JSON object"),
    ("query_rows", '{"dataset_id": "ds_other"}', "unexpected keyword"),
    ("query_rows", '{"limit": NaN}', "limit"),
    ("aggregate_runs", "{}", "missing 1 required"),
])
def test_run_tool_turns_every_problem_into_an_error_result(fleet, name, arguments, message):
    assert message in run_tool(fleet, name, arguments)["error"]


def test_results_are_valid_json(fleet):
    json.dumps(run_tool(fleet, "query_rows", "{}"), allow_nan=False)


def test_schemas_match_the_python_functions():
    import inspect
    for schema in tools.SCHEMAS:
        parameters = schema["parameters"]
        python_names = list(inspect.signature(tools.TOOLS[schema["name"]]).parameters)[1:]   # skip dataset
        assert set(parameters["properties"]) == set(python_names)
        assert parameters["required"] == list(parameters["properties"])
        assert schema["strict"] and parameters["additionalProperties"] is False
    assert config.MAX_TOOL_ROWS == 50
