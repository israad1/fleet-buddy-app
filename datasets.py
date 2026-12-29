"""Turn an uploaded CSV into a clean DataFrame plus a profile, and keep it in memory."""
import csv
import io
import threading
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config


class DatasetError(ValueError):
    """The upload is not the expected shape. The message is shown to the user."""


@dataclass(frozen=True)
class Dataset:
    id: str
    df: pd.DataFrame    # sorted by ts then robot_id; never changed after upload
    profile: dict


_datasets: dict[str, Dataset] = {}
_lock = threading.Lock()


def iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def reject_if_any(bad: pd.Series, column: str, original: pd.Series, problem: str) -> None:
    """Raise DatasetError naming the column, the first bad value and its data row."""
    if bad.any():
        row = int(np.flatnonzero(bad.to_numpy())[0])
        raise DatasetError(f"Column '{column}', data row {row + 1}: '{original.iloc[row]}' {problem} "
                           f"({int(bad.sum())} such value(s) in this column).")


def read_text_table(raw: bytes) -> pd.DataFrame:
    """Read the CSV with every cell as text, so a blank cell and a bad value stay different."""
    if not raw.strip():
        raise DatasetError("The file is empty.")
    try:
        text = raw.decode("utf-8-sig").lstrip("\r\n")
        header = [name.strip() for name in next(csv.reader(io.StringIO(text)))]
        table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_values=[""])
    except UnicodeDecodeError:
        raise DatasetError("The file is not a CSV: it is not UTF-8 text.")
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise DatasetError(f"The file is not a valid CSV: {error}")

    duplicated = sorted({name for name in header if header.count(name) > 1})
    if duplicated:
        raise DatasetError(f"Duplicate column name(s): {', '.join(duplicated)}.")
    missing = [name for name in config.COLUMNS if name not in header]
    if missing:
        raise DatasetError(f"Missing required column(s): {', '.join(missing)}. "
                           f"Required: {', '.join(config.COLUMNS)}.")
    if len(table) == 0:
        raise DatasetError("The CSV has a header but no data rows.")
    if not isinstance(table.index, pd.RangeIndex):    # pandas moved extra cells into the index
        raise DatasetError("The data rows have more values than the header has columns.")
    table.columns = header
    return table


def parse_csv(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Return (clean rows, names of ignored extra columns). Raise DatasetError on bad values.

    Blank cells are allowed anywhere and stay missing. Non-blank malformed cells are rejected.
    """
    table = read_text_table(raw)
    ignored = [name for name in table.columns if name not in config.COLUMNS]
    text = table[config.COLUMNS].apply(lambda column: column.str.strip().replace("", np.nan))
    df = text.copy()

    df["ts"] = pd.to_datetime(text["ts"], utc=True, errors="coerce", format="ISO8601")
    looks_iso = text["ts"].str.match(r"\d{4}-\d{2}-\d{2}", na=False)    # rejects "now", "20260614"
    reject_if_any(text["ts"].notna() & (df["ts"].isna() | ~looks_iso), "ts", text["ts"],
                  "is not an ISO 8601 timestamp")

    df["state"] = text["state"].str.lower()
    reject_if_any(df["state"].notna() & ~df["state"].isin(config.STATES), "state", text["state"],
                  f"is not a known state. Allowed: {', '.join(config.STATES)}")

    for name in config.NUMERIC_COLUMNS:
        df[name] = pd.to_numeric(text[name], errors="coerce").astype(float)
        reject_if_any(text[name].notna() & ~np.isfinite(df[name]), name, text[name], "is not a number")
        reject_if_any(df[name] < 0, name, text[name], "is negative")
    reject_if_any(df["battery_pct"] > 100, "battery_pct", text["battery_pct"], "is above 100")

    for name in ("ts", "robot_id"):
        if df[name].isna().all():
            raise DatasetError(f"Column '{name}' is blank in every row.")
    return df.sort_values(["ts", "robot_id"], kind="stable").reset_index(drop=True), ignored


def build_profile(df: pd.DataFrame, ignored: list[str], filename: str) -> dict:
    """Facts about the file. The model sees this (minus the filename), never the rows."""
    warnings = []
    duplicates = int(df.dropna(subset=["ts", "robot_id"]).duplicated(["robot_id", "ts"]).sum())
    if duplicates:
        warnings.append(f"{duplicates} row(s) repeat the robot_id and ts of another row. They are kept, "
                        "so sums and durations count them.")
    gap = df.groupby("robot_id")["ts"].diff().median()    # typical time between a robot's rows
    if pd.notna(gap) and gap != pd.Timedelta(minutes=config.INTERVAL_MINUTES):
        warnings.append(f"Rows are typically {gap.total_seconds() / 60:g} minutes apart, but durations assume "
                        f"{config.INTERVAL_MINUTES} minutes per row, so durations may be wrong.")

    types = {"ts": "datetime (UTC)", **{name: "number" for name in config.NUMERIC_COLUMNS}}
    return {
        "filename": filename,
        "columns": [{"name": name, "type": types.get(name, "text")} for name in config.COLUMNS],
        "ignored_columns": ignored,
        "row_count": len(df),
        "time_range": {"start": iso(df["ts"].min()), "end": iso(df["ts"].max())},
        "robot_ids": sorted(df["robot_id"].dropna().unique().tolist()),
        "fields": sorted(df["field"].dropna().unique().tolist()),
        "states": sorted(df["state"].dropna().unique().tolist()),
        "missing_values": {name: int(df[name].isna().sum()) for name in config.COLUMNS},
        "interval_minutes": config.INTERVAL_MINUTES,
        "warnings": warnings,
    }


def add_dataset(raw: bytes, filename: str = "") -> Dataset:
    df, ignored = parse_csv(raw)
    dataset = Dataset(f"ds_{uuid.uuid4().hex[:12]}", df, build_profile(df, ignored, filename))
    with _lock:
        _datasets[dataset.id] = dataset
    return dataset


def get_dataset(dataset_id: str) -> Dataset | None:
    with _lock:
        return _datasets.get(dataset_id)
