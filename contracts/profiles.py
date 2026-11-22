"""Validate explicit generation profiles and check samples against declared laws.

These checks establish agreement with a proposed law, not its real-world truth.
Values of distribution parameters remain in the canonical contract, once only.
"""
from __future__ import annotations

import math
import re
import statistics
from decimal import Decimal

from .models import Issue
from .temporal import parse_date, parse_timestamp, temporal_grid


def profile_parameters(definition):
    profile = definition.generation
    return {name: definition.parameters[target].value
            for name, target in profile.distribution.parameter_bindings.items()
            if target in definition.parameters} if profile else {}


def profile_issues(definition):
    result = []
    def error(message):
        result.append(Issue("generation_profile", f"{definition.id}: {message}"))
    profile = definition.generation
    if profile is None:
        error("a complete generation profile is required; ask the LLM to supply missing information")
        return result
    family = profile.distribution.family.value
    if not isinstance(family, str) or not family.strip() or family in ("unknown", "unspecified"):
        error("distribution/algorithm family must be specified or marked unresolved")
    if not isinstance(profile.domain_rationale.value, str) or not profile.domain_rationale.value.strip():
        error("domain-specific rationale is required; model confidence is not evidence")
    for name in ("pattern", "nulls", "duplicates", "cardinality"):
        if not isinstance(getattr(profile, name).value, dict) or not getattr(profile, name).value:
            error(f"{name} requires an explicit structured policy")
    if not isinstance(profile.dependencies.value, list):
        error("dependencies must be an explicit list (empty for independent base attributes)")
    rate = profile.nulls.value.get("rate") if isinstance(profile.nulls.value, dict) else None
    if type(rate) not in (int, float) or not math.isfinite(rate) or not 0 <= rate <= 1:
        error("null rate must be a finite probability")
    if not isinstance(profile.nulls.value, dict) or profile.nulls.value.get("mechanism") != "entity_seeded":
        error("unsupported null mechanism; an executable conditional/joint null method is required")
    nullable = definition.constraints.get("nullable")
    if nullable and nullable.value is False and rate != 0:
        error("null policy contradicts explicit non-nullability")
    duplicates = profile.duplicates.value if isinstance(profile.duplicates.value, dict) else {}
    if duplicates.get("policy") not in ("unique_per_entity", "natural_repeats"):
        error("duplicates.policy must describe uniqueness or natural distribution repeats")
    unique = definition.constraints.get("unique")
    if unique and unique.value is True and duplicates.get("policy") != "unique_per_entity":
        error("duplicate policy contradicts uniqueness")
    cardinality = profile.cardinality.value if isinstance(profile.cardinality.value, dict) else {}
    capacity = cardinality.get("capacity")
    if "capacity" not in cardinality or not cardinality.get("basis"):
        error("cardinality requires capacity (or null when runtime-dependent) and its basis")
    if capacity is not None and (type(capacity) is not int or capacity < 1):
        error("finite capacity must be a positive integer")
    pattern = profile.pattern.value if isinstance(profile.pattern.value, dict) else {}
    if not isinstance(pattern.get("kind"), str) or not pattern.get("kind"):
        error("pattern.kind is required")
    if "regex" in pattern:
        try:
            if not isinstance(pattern["regex"], str) or len(pattern["regex"]) > 256:
                raise ValueError("regex must be a bounded string")
            re.compile(pattern["regex"])
        except (re.error, ValueError):
            error("invalid value pattern")
    for name in ("length", "scale"):
        if name in pattern and (type(pattern[name]) is not int or pattern[name] < 0):
            error(f"pattern.{name} must be a nonnegative integer")
    if definition.dtype == "date" and pattern.get("format") != "YYYY-MM-DD":
        error("date pattern.format must be YYYY-MM-DD")
    if definition.dtype == "datetime" and (pattern.get("timezone") != "UTC" or pattern.get("precision") != "second"):
        error("timestamp pattern requires timezone UTC and precision second")
    for target in profile.distribution.parameter_bindings.values():
        if target not in definition.parameters:
            error(f"distribution references absent method parameter {target}")
    values = profile_parameters(definition)
    expected = {
        "sample_integer": ("discrete_uniform", {"min": "min", "max": "max"}),
        "sample_decimal": ("uniform", {"min": "min", "max": "max"}),
        "sample_normal": ("truncated_normal" if "min" in definition.parameters or "max" in definition.parameters else "normal",
                          {"mean": "mean", "stddev": "stddev"}),
        "sample_lognormal": ("truncated_lognormal" if "min" in definition.parameters or "max" in definition.parameters else "lognormal",
                             {"mu": "mu", "sigma": "sigma"}),
        "sample_categorical": ("categorical", {"values": "values", "weights": "weights"}),
        "entity_identifier": ("deterministic", {}),
        "sample_boolean": ("bernoulli", {"probability_true": "probability_true"}),
        "sample_date": ("uniform_date", {"start": "start", "end": "end"}),
        "sample_datetime": ("uniform_datetime", {"start": "start", "end": "end", "step_seconds": "step_seconds"}),
        "sample_conditional_date": ("conditional", {"start": "start", "end": "end"}),
        "lookup_mapping": ("conditional", {"mapping": "mapping"}),
    }
    method_id = definition.method.id if definition.method else None
    if method_id in expected:
        expected_family, bindings = expected[method_id]
        if method_id in ("sample_normal", "sample_lognormal"):
            bindings.update({name: name for name in ("min", "max") if name in definition.parameters})
        if family != expected_family or any(profile.distribution.parameter_bindings.get(k) != v for k, v in bindings.items()):
            error("distribution declaration disagrees with its executable method")
        if method_id == "lookup_mapping":
            mapping = values.get("mapping")
            if not isinstance(mapping, dict) or not mapping or any(not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()):
                error("lookup_mapping requires nonempty string pairs")
        if method_id == "sample_conditional_date":
            params = {k: p.value for k, p in definition.parameters.items()}
            try:
                temporal_grid("date", params)
                low, high = params.get("min_days", 0), params.get("max_days")
                if type(low) is not int or low < 0 or (high is not None and (type(high) is not int or high < low)):
                    raise ValueError("invalid conditional lag interval")
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                error("invalid conditional date window: " + str(exc))
        if method_id == "sample_boolean":
            probability = values.get("probability_true")
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                error("probability_true must be a finite probability")
            elif capacity is not None and capacity != (2 if 0 < probability < 1 else 1):
                error("boolean capacity must count outcomes with positive probability")
        if method_id in ("sample_date", "sample_datetime"):
            try:
                _, _, grid_capacity = temporal_grid("date" if method_id == "sample_date" else "datetime", values)
                if capacity != grid_capacity:
                    error("temporal capacity must equal the explicit sampling grid size")
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                error(f"invalid temporal parameters: {exc}")
        if method_id in ("sample_normal", "sample_lognormal"):
            spread = values.get("stddev" if method_id == "sample_normal" else "sigma")
            if type(spread) not in (int, float) or not math.isfinite(spread) or spread <= 0:
                error("normal/lognormal spread must be positive and finite")
            location = values.get("mean" if method_id == "sample_normal" else "mu")
            if type(location) not in (int, float) or not math.isfinite(location):
                error("normal/lognormal location must be finite")
            for name in ("min", "max"):
                if name in values and (type(values[name]) not in (int, float) or not math.isfinite(values[name])):
                    error("distribution bounds must be finite numbers")
            if method_id == "sample_lognormal" and any(type(values.get(name)) in (int, float) and values[name] <= 0 for name in ("min", "max")):
                error("lognormal bounds must be positive")
            if all(type(values.get(name)) in (int, float) for name in ("min", "max")) and values["min"] >= values["max"]:
                error("normal/lognormal bounds require nonempty support")
        if method_id == "sample_categorical":
            options, weights = values.get("values"), values.get("weights")
            if (not isinstance(options, list) or not options or len({repr(v) for v in options}) != len(options)
                or not isinstance(weights, list) or len(options) != len(weights)
                or any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights)
                or not any(w > 0 for w in weights)):
                error("categorical values need distinct entries and matching nonnegative weights with positive total")
            elif capacity is not None and capacity != sum(w > 0 for w in weights):
                error("finite capacity must count categories with nonzero probability")
    if definition.joint_group and family != "joint":
        error("joint attributes must identify their joint generation law")
    return result


def check_value_pattern(value, definition):
    profile = definition.generation
    if value is None or profile is None:
        return
    pattern = profile.pattern.value
    if "regex" in pattern and (not isinstance(value, str) or re.fullmatch(pattern["regex"], value) is None):
        raise ValueError("sample violates declared value pattern")
    if "length" in pattern and len(str(value)) != pattern["length"]:
        raise ValueError("sample violates declared value length")
    if "scale" in pattern and definition.dtype == "decimal":
        if Decimal(str(value)).as_tuple().exponent < -pattern["scale"]:
            raise ValueError("sample exceeds declared decimal precision")


def distribution_sample_report(definition, values):
    """Conservative sample diagnostics, not a formal test of domain realism."""
    profile = definition.generation
    if profile is None:
        return {"passed": False, "reason": "missing generation profile"}
    family, params = profile.distribution.family.value, profile_parameters(definition)
    clean = [v for v in values if v is not None]
    result = {"family": family, "n": len(values), "nonnull": len(clean),
              "real_world_assurance": "not_established", "check": "heuristic sample agreement"}
    if profile.duplicates.value.get("policy") == "unique_per_entity" and definition.method and definition.method.id in ("sample_integer", "sample_decimal", "sample_date", "sample_datetime"):
        return {**result, "passed": None, "reason": "finite sampling without replacement; support and uniqueness checked separately"}
    if len(values) < 200 or not clean:
        return {**result, "passed": False, "reason": "at least 200 observations and a nonnull sample are required"}
    tolerance = max(0.03, 4 / math.sqrt(len(values)))
    null_error = abs((len(values) - len(clean)) / len(values) - profile.nulls.value["rate"])
    if family == "bernoulli":
        observed = sum(v is True for v in clean) / len(clean)
        return {**result, "expected_probability_true": params["probability_true"], "observed_probability_true": observed,
                "passed": all(type(v) is bool for v in clean) and abs(observed - params["probability_true"]) <= tolerance and null_error <= tolerance}
    if family in ("uniform_date", "uniform_datetime"):
        try:
            dtype = "date" if family == "uniform_date" else "datetime"
            parser = parse_date if dtype == "date" else parse_timestamp
            start, step, capacity = temporal_grid(dtype, params)
            offsets = [(parser(v) - start).days if dtype == "date" else int((parser(v) - start).total_seconds()) for v in clean]
            support = all(0 <= v <= (capacity - 1) * step and v % step == 0 for v in offsets)
            ranks = sorted(v // step for v in offsets)
            error = max(abs((ranks[int(p * (len(ranks) - 1))] + 1) / capacity - p) for p in (0.1, 0.25, 0.5, 0.75, 0.9))
            return {**result, "capacity": capacity, "max_quantile_cdf_error": error,
                    "passed": support and error <= tolerance + 1 / capacity and null_error <= tolerance}
        except (ValueError, TypeError, KeyError, OverflowError):
            return {**result, "passed": False, "reason": "invalid temporal sample or grid"}
    if family == "categorical":
        total = sum(params["weights"])
        expected = {value: weight / total for value, weight in zip(params["values"], params["weights"])}
        observed = {value: clean.count(value) / len(clean) for value in expected}
        passed = all(v in expected for v in clean) and max(abs(observed[v] - expected[v]) for v in expected) <= tolerance
        return {**result, "expected_probabilities": expected, "observed_probabilities": observed,
                "passed": passed and null_error <= tolerance}
    if family not in ("normal", "truncated_normal", "lognormal", "truncated_lognormal", "uniform", "discrete_uniform"):
        return {**result, "passed": None, "reason": "custom/joint law requires its registered domain checks"}
    numbers = sorted(float(v) for v in clean)
    def cdf(value):
        if family in ("uniform", "discrete_uniform"):
            lower, upper = params["min"], params["max"]
            return min(1, max(0, (math.floor(value) - lower + 1) / (upper - lower + 1))) if family == "discrete_uniform" else (value - lower) / (upper - lower)
        logarithmic = "lognormal" in family
        normal = statistics.NormalDist(params["mu"] if logarithmic else params["mean"], params["sigma"] if logarithmic else params["stddev"])
        probability = normal.cdf(math.log(value) if logarithmic else value)
        if family.startswith("truncated"):
            lower = definition.parameters.get("min")
            upper = definition.parameters.get("max")
            low = normal.cdf(math.log(lower.value) if logarithmic else lower.value) if lower else 0
            high = normal.cdf(math.log(upper.value) if logarithmic else upper.value) if upper else 1
            probability = (probability - low) / (high - low)
        return probability
    # Check quantile positions; rounding/discrete ties need an allowance.
    deviations = [abs(cdf(numbers[int(p * (len(numbers) - 1))]) - p) for p in (0.1, 0.25, 0.5, 0.75, 0.9)]
    if family == "discrete_uniform":
        tolerance += 1 / (params["max"] - params["min"] + 1)
    in_support = all(("min" not in definition.parameters or x >= definition.parameters["min"].value)
                     and ("max" not in definition.parameters or x <= definition.parameters["max"].value) for x in numbers)
    return {**result, "mean": statistics.mean(numbers), "stddev": statistics.pstdev(numbers),
            "max_quantile_cdf_error": max(deviations), "tolerance": tolerance,
            "passed": max(deviations) <= tolerance and null_error <= tolerance and in_support}
