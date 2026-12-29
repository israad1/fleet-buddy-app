import json

import pytest

from conftest import FLEET_CSV, HEADER, make_dataset
from datasets import DatasetError, parse_csv

GOOD_ROW = "2026-03-01T00:00:00Z,R1,North,idle,50,0,0\n"


def test_profile_describes_the_file(fleet):
    profile = fleet.profile
    assert profile["row_count"] == 9
    assert profile["robot_ids"] == ["R1", "R2"]
    assert profile["time_range"] == {"start": "2026-03-01T00:00:00Z", "end": "2026-03-02T00:00:00Z"}
    assert [column["name"] for column in profile["columns"]] == HEADER.strip().split(",")
    assert profile["columns"][0]["type"] == "datetime (UTC)"
    assert profile["missing_values"]["battery_pct"] == 1
    assert profile["missing_values"]["distance_m"] == 1
    json.dumps(profile, allow_nan=False)


@pytest.mark.parametrize("raw, message", [
    (b"", "empty"),
    (b"\x89PNG\xff\xfe", "not UTF-8"),
    (HEADER.encode(), "no data rows"),
    (b"ts,robot_id,field,state,battery_pct,nitrogen_applied_l\n1,2,3,4,5,6\n", "Missing required column.*distance_m"),
    ((HEADER.strip() + ",ts\n" + GOOD_ROW.strip() + ",x\n").encode(), "Duplicate column.*ts"),
    ((HEADER + GOOD_ROW.strip() + ",extra\n").encode(), "more values than the header"),
])
def test_wrong_shape_is_rejected(raw, message):
    with pytest.raises(DatasetError, match=message):
        parse_csv(raw)


@pytest.mark.parametrize("row, column", [
    ("yesterday,R1,North,idle,50,0,0", "ts"),
    ("now,R1,North,idle,50,0,0", "ts"),
    ("2026-03-01T00:05:00Z,R1,North,sleeping,50,0,0", "state"),
    ("2026-03-01T00:05:00Z,R1,North,idle,full,0,0", "battery_pct"),
    ("2026-03-01T00:05:00Z,R1,North,idle,101,0,0", "battery_pct"),
    ("2026-03-01T00:05:00Z,R1,North,idle,50,-1,0", "nitrogen_applied_l"),
    ("2026-03-01T00:05:00Z,R1,North,idle,50,0,inf", "distance_m"),
])
def test_bad_value_error_names_column_and_row(row, column):
    with pytest.raises(DatasetError, match=f"Column '{column}', data row 2"):
        parse_csv((HEADER + GOOD_ROW + row + "\n").encode())


def test_blank_cells_are_kept_as_missing_in_every_column():
    dataset = make_dataset(GOOD_ROW + ",,,,,,\n" + ",R2,North,idle,50,0,0\n")
    assert dataset.profile["row_count"] == 3
    assert dataset.profile["missing_values"]["ts"] == 2
    assert dataset.profile["missing_values"]["battery_pct"] == 1
    assert dataset.df["battery_pct"].isna().sum() == 1    # not turned into 0


def test_timestamps_with_an_offset_become_utc():
    dataset = make_dataset("2026-03-01T02:00:00+02:00,R1,North,idle,50,0,0\n")
    assert dataset.profile["time_range"]["start"] == "2026-03-01T00:00:00Z"


def test_extra_columns_are_ignored_and_reported():
    dataset = make_dataset(GOOD_ROW.strip() + ",hello\n", header=HEADER.strip() + ",note\n")
    assert dataset.profile["ignored_columns"] == ["note"]
    assert "note" not in dataset.df.columns


def test_duplicate_rows_and_odd_intervals_are_kept_with_a_warning():
    dataset = make_dataset(GOOD_ROW * 2)
    assert dataset.profile["row_count"] == 2
    assert "1 row(s) repeat" in dataset.profile["warnings"][0]

    ten_minutes = make_dataset(GOOD_ROW + GOOD_ROW.replace("00:00:00Z", "00:10:00Z"))
    assert "typically 10 minutes apart" in ten_minutes.profile["warnings"][0]


def test_parsing_does_not_depend_on_row_order():
    header, *rows = FLEET_CSV.strip().split("\n")
    shuffled = "\n".join([header, *reversed(rows)])
    df, _ = parse_csv(shuffled.encode())
    assert df["ts"].is_monotonic_increasing
