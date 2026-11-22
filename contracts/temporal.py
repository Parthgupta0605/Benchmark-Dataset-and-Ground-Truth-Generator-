"""Explicit calendar bounds and UTC, second-precision timestamp grids."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal


def parse_date(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError("date must use YYYY-MM-DD")
    return date.fromisoformat(value)


def parse_timestamp(value):
    if not isinstance(value, str) or re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(Z|[+-][0-9]{2}:[0-9]{2})", value
    ) is None:
        raise ValueError("timestamp requires seconds and an explicit UTC offset or Z")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def format_timestamp(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def temporal_grid(dtype, parameters):
    parser = parse_date if dtype == "date" else parse_timestamp
    start, end = parser(parameters["start"]), parser(parameters["end"])
    step = 1 if dtype == "date" else parameters["step_seconds"]
    if type(step) is not int or step < 1:
        raise ValueError("timestamp step_seconds must be a positive integer")
    if end < start:
        raise ValueError("temporal start must not exceed end")
    span = (end - start).days if dtype == "date" else (end - start) // timedelta(seconds=1)
    return start, step, span // step + 1


def temporal_sample(dtype, parameters, rng):
    start, step, capacity = temporal_grid(dtype, parameters)
    offset = rng.randrange(capacity) * step
    value = start + (timedelta(days=offset) if dtype == "date" else timedelta(seconds=offset))
    return value.isoformat() if dtype == "date" else format_timestamp(value)


def conditional_date_window(parent_date, parameters):
    """Intersect absolute bounds and optional parent-relative lag bounds, before sampling."""
    parent = parse_date(parent_date).toordinal()
    start, end = parse_date(parameters["start"]).toordinal(), parse_date(parameters["end"]).toordinal()
    minimum, maximum = parameters.get("min_days", 0), parameters.get("max_days")
    if type(minimum) is not int or minimum < 0 or (maximum is not None and (type(maximum) is not int or maximum < minimum)):
        raise ValueError("Conditional date lag bounds require 0 <= min_days <= optional max_days")
    lower, upper = max(start, parent + minimum), min(end, parent + maximum) if maximum is not None else end
    if lower > upper:
        raise ValueError(f"Infeasible conditional date: parent_date={parent_date}, absolute_window=[{parameters['start']},{parameters['end']}], min_days={minimum}, max_days={maximum}; empty intersection")
    return lower, upper


def bound_value(dtype, value):
    if dtype == "date":
        return parse_date(value)
    if dtype == "datetime":
        return parse_timestamp(value)
    return Decimal(str(value))
