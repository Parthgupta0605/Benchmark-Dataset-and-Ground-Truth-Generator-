"""Provider-independent, extensible catalog of accepted generation methods."""
from dataclasses import asdict
from copy import deepcopy

from .models import PROTOTYPE_TYPES

CATALOG_VERSION = "1"
TYPE_POLICY = {
    "supported_types": list(PROTOTYPE_TYPES),
    "unsupported_types": ["number", "json"],
    "unsupported_action": "needs_resolution; preserve the source type, do not coerce",
    "date": {"format": "YYYY-MM-DD", "granularity": "day"},
    "datetime": {"meaning": "timestamp", "format": "YYYY-MM-DDTHH:MM:SSZ",
                 "timezone": "UTC", "precision": "second", "naive_timestamps": "reject"},
}

# Hints supplement executable parameter schemas. They are not domain defaults.
BUILTIN_HINTS = {
    "compose_tokens": {"family": "algorithmic", "parameter_bindings": {"components": "components", "template": "template"}, "limitation": "Model-supplied token combinations; no factual-name claim"},
    "formatted_identifier": {"family": "algorithmic", "parameter_bindings": {k: k for k in ("alphabet", "width", "prefix", "suffix", "start")}, "limitation": "Bounded explicit identifier namespace; no domain-specific defaults"},
    "entity_identifier": {"family": "deterministic", "parameter_bindings": {}, "unique": "distinct integer entity keys"},
    "synthetic_name": {"family": "algorithmic", "parameter_bindings": {"prefix": "prefix"}, "limitation": "synthetic labels; no factual names"},
    "expand_seed_string": {"family": "algorithmic", "parameter_bindings": {"examples": "examples"}, "limitation": "artificial open-vocabulary strings; example-token composition with stable suffix, not factual names or categories"},
    "sample_integer": {"family": "discrete_uniform", "parameter_bindings": {"min": "min", "max": "max"}},
    "sample_decimal": {"family": "uniform", "parameter_bindings": {"min": "min", "max": "max"}},
    "sample_normal": {"families": ["normal", "truncated_normal"], "parameter_bindings": {"mean": "mean", "stddev": "stddev"}, "bounds": "bind min/max when supplied; truncate before rounding"},
    "sample_lognormal": {"families": ["lognormal", "truncated_lognormal"], "parameter_bindings": {"mu": "mu", "sigma": "sigma"}, "bounds": "bind min/max when supplied; mu/sigma are in log space"},
    "sample_categorical": {"family": "categorical", "parameter_bindings": {"values": "values", "weights": "weights"}, "limitation": "string categories; explicit nonnegative weights"},
    "sample_boolean": {"family": "bernoulli", "parameter_bindings": {"probability_true": "probability_true"}},
    "lookup_mapping": {"family": "conditional", "parameter_bindings": {"mapping": "mapping"}, "limitation": "total string mapping; unknown/null inputs fail"},
    "sample_conditional_date": {"family": "conditional", "parameter_bindings": {"start": "start", "end": "end"}, "limitation": "absolute/parent-lag window intersection; empty intervals fail"},
    "sample_date": {"family": "uniform_date", "parameter_bindings": {"start": "start", "end": "end"}, "pattern": {"kind": "iso_date", **TYPE_POLICY["date"]}, "bounds": "inclusive daily grid"},
    "sample_datetime": {"family": "uniform_datetime", "parameter_bindings": {"start": "start", "end": "end", "step_seconds": "step_seconds"}, "pattern": {"kind": "iso_datetime", **TYPE_POLICY["datetime"]}, "bounds": "start + k * step_seconds <= end; explicit offset bounds normalized to UTC"},
}


def generator_catalog(registry):
    generators, pending = [], []
    for registered in registry.data.methods:
        spec = registered.spec
        if any(dtype not in PROTOTYPE_TYPES for dtype in list(spec.inputs.values()) + list(spec.outputs.values())):
            continue
        if registered.state != "accepted":
            pending.append({"id": spec.id, "version": spec.version, "state": registered.state,
                            "purpose": spec.purpose, "outputs": spec.outputs})
            continue
        entry = asdict(spec)
        entry.pop("implementation")  # accepted source remains in the registry, not repeated in prompts
        entry.update(state="accepted", implementation_hash=registered.implementation_hash)
        if spec.id in BUILTIN_HINTS:
            entry["profile_hints"] = BUILTIN_HINTS[spec.id]
        generators.append(entry)
    catalog = {"version": CATALOG_VERSION, "type_policy": TYPE_POLICY, "extensible": True,
            "new_generator_policy": "reuse suitable accepted methods; propose source/spec for a missing capability; mechanical acceptance required before execution",
            "interface": "generate(context, parameters, entity_keys) -> list of typed output records",
            "generators": generators, "pending_generators": pending}
    if registry.data.vocabularies:
        from .vocabularies import capacity
        catalog["shared_resources"] = [{"id": r.id, "version": r.version, "kind": r.kind,
            "fields": r.fields, "capacity": capacity(r), "dependencies": r.dependencies,
            "evidence": asdict(r.evidence), "generator": asdict(r.generator) if r.generator else None} for r in registry.data.vocabularies]
    return deepcopy(catalog)
