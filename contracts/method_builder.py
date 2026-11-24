"""Bounded mechanical checks for reusable methods and tiny identity samples.

The restricted worker is defense in depth, not a security sandbox. Adversarial
source requires OS containment. The worker refuses platforms without POSIX limits.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import statistics
import tempfile
from decimal import Decimal

from .models import PROTOTYPE_TYPES, ContractRef, MethodSpec, to_json
from .registry import Registry
from .profiles import check_value_pattern
from .temporal import bound_value, format_timestamp, parse_date, parse_timestamp, temporal_sample, temporal_grid
from .value_rules import check_support, constraint_errors, decimal_grid

ALLOWED_IMPORTS = {"math", "decimal", "random", "hashlib", "datetime", "re", "string", "fractions"}
BANNED_NAMES = {"eval", "exec", "compile", "open", "getattr", "setattr", "delattr", "globals", "locals", "vars", "input", "breakpoint"}
UNSEEDED_SOURCES = {"now", "today", "utcnow", "SystemRandom"}
WORKER = r'''
import builtins, json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (256*1024*1024, 256*1024*1024))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024*1024, 1024*1024))
except (ImportError, OSError, ValueError):
    print(json.dumps({"error": "OS resource limits unavailable"}))
    sys.exit(2)
request = json.load(sys.stdin)
allowed = set(request["imports"])
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name not in allowed or level:
        raise ImportError("undeclared import")
    return builtins.__import__(name, globals, locals, fromlist, level)
names = "str int float bool len range enumerate zip list dict set tuple min max sum abs round sorted isinstance ValueError TypeError Exception".split()
safe = {name: getattr(builtins, name) for name in names}
safe["__import__"] = safe_import
namespace = {"__builtins__": safe}
try:
    exec(compile(request["source"], "<registered-method>", "exec"), namespace)
    result = namespace["generate"](request["context"], request["parameters"], request["keys"])
    encoded = json.dumps({"records": result}, default=str, allow_nan=False)
    if len(encoded.encode()) > 1000000:
        raise ValueError("sample output limit exceeded")
    print(encoded)
except Exception as exc:
    print(json.dumps({"error": type(exc).__name__}))
    sys.exit(1)
'''


def preflight(spec: MethodSpec):
    if not spec.implementation:
        raise ValueError("method has no implementation")
    if set(spec.imports) - ALLOWED_IMPORTS:
        raise ValueError("declared libraries need an explicitly supported worker environment")
    tree = ast.parse(spec.implementation)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "generate"]
    if len(functions) != 1 or [a.arg for a in functions[0].args.args] != ["context", "parameters", "entity_keys"]:
        raise ValueError("expected generate(context, parameters, entity_keys)")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name.startswith("_") or name in BANNED_NAMES or name in UNSEEDED_SOURCES:
                raise ValueError("unsupported reflective or external operation")
        if isinstance(node, ast.Call) and not node.args and not node.keywords and (
                isinstance(node.func, ast.Attribute) and node.func.attr in ("Random", "seed")):
            raise ValueError("Random constructors/reseeding require an explicit deterministic seed")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if any(n not in spec.imports or n not in ALLOWED_IMPORTS for n in names):
                raise ValueError("undeclared or unsupported import")
            if isinstance(node, ast.ImportFrom) and (node.level or any(a.name.startswith("_") or a.name == "*" for a in node.names)):
                raise ValueError("private, wildcard or relative imports are unsupported")
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.With, ast.AsyncWith)):
            raise ValueError("unsupported method construct")


def _generated_sample(spec, parameters, keys, context):
    preflight(spec)
    # Clean environment; no credentials inherited by generated code.
    environment = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH") if k in os.environ}
    with tempfile.TemporaryDirectory(prefix="lakegen-method-") as directory:
        completed = subprocess.run([sys.executable, "-I", "-S", "-c", WORKER],
            input=json.dumps({"source": spec.implementation, "imports": spec.imports,
                              "parameters": parameters, "keys": keys, "context": context}),
            text=True, capture_output=True, cwd=directory, env=environment, timeout=5)
    if completed.returncode or len(completed.stdout.encode()) > 1_000_000:
        raise ValueError("controlled method execution failed or exceeded limits")
    result = json.loads(completed.stdout)
    if "error" in result:
        raise ValueError(result["error"])
    return result["records"]


def _builtin_sample(spec, parameters, keys, context):
    records = []
    for index, key in enumerate(keys):
        digest = hashlib.sha256(to_json([context.get("seed", 0), key, context.get("contract_id"), spec.id, spec.version]).encode()).hexdigest()
        rng = random.Random(int(digest, 16))
        if spec.id == "sample_integer":
            value = rng.randint(parameters["min"], parameters["max"])
        elif spec.id == "sample_decimal":
            low, high, factor = decimal_grid(parameters)
            value = str(Decimal(rng.randint(low, high)) / factor)
        elif spec.id in ("sample_normal", "sample_lognormal"):
            logarithmic = spec.id == "sample_lognormal"
            mean = parameters["mu"] if logarithmic else parameters["mean"]
            spread = parameters["sigma"] if logarithmic else parameters["stddev"]
            if not math.isfinite(mean) or not math.isfinite(spread) or spread <= 0:
                raise ValueError("invalid normal/lognormal parameters")
            normal = statistics.NormalDist(mean, spread)
            lower, upper = parameters.get("min"), parameters.get("max")
            if lower is not None and upper is not None and lower >= upper:
                raise ValueError("empty distribution support")
            if logarithmic and ((lower is not None and lower <= 0) or (upper is not None and upper <= 0)):
                raise ValueError("lognormal bounds must be positive")
            low = normal.cdf(math.log(lower) if logarithmic else lower) if lower is not None else 0
            high = normal.cdf(math.log(upper) if logarithmic else upper) if upper is not None else 1
            if high <= low:
                raise ValueError("truncation interval has no numerically representable probability")
            probability = low + (high - low) * rng.random()
            probability = min(math.nextafter(1.0, 0.0), max(math.nextafter(0.0, 1.0), probability))
            sampled = normal.inv_cdf(probability)
            if logarithmic:
                sampled = math.exp(sampled)
            value = str(Decimal(str(sampled)).quantize(Decimal(1).scaleb(-parameters["scale"])))
            if (lower is not None and Decimal(value) < Decimal(str(lower))) or (upper is not None and Decimal(value) > Decimal(str(upper))):
                raise ValueError("rounding precision is incompatible with distribution bounds")
        elif spec.id == "sample_categorical":
            choices, weights = parameters["values"], parameters["weights"]
            if len(choices) != len(weights) or not choices or len(set(choices)) != len(choices) or any(w < 0 or not math.isfinite(w) for w in weights) or sum(weights) <= 0:
                raise ValueError("invalid categorical weights")
            value = rng.choices(choices, weights=weights, k=1)[0]
        elif spec.id == "sample_boolean":
            probability = parameters["probability_true"]
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("probability_true must be a finite probability")
            value = rng.random() < probability
        elif spec.id in ("sample_date", "sample_datetime"):
            value = temporal_sample(spec.outputs["value"], parameters, rng)
        elif spec.id == "sample_conditional_date":
            from datetime import date
            from .temporal import conditional_date_window
            lower, upper = conditional_date_window(context["inputs"][index]["parent_date"], parameters)
            value = date.fromordinal(rng.randint(lower, upper)).isoformat()
        elif spec.id == "lookup_mapping":
            source = context["inputs"][index]["source"]
            if not isinstance(source, str) or source not in parameters["mapping"]:
                raise ValueError("Unmapped lookup_mapping input: " + repr(source))
            value = parameters["mapping"][source]
        elif spec.id == "entity_identifier":
            if type(key) is not int:
                raise ValueError("entity_identifier requires integer entity keys")
            value = key
        elif spec.id == "synthetic_name":
            value = parameters["prefix"] + " " + digest[:16]
        elif spec.id == "compose_tokens":
            from string import Formatter
            template, components = parameters["template"], parameters["components"]
            fields = [name for _, name, format_spec, conversion in Formatter().parse(template) if name is not None]
            if (not fields or any(not name.isidentifier() for name in fields) or set(fields) != set(components) or len(fields) != len(set(fields)) or
                    any(spec or conv for _, _, spec, conv in Formatter().parse(template))):
                raise ValueError("Composition template must name every component once without format/conversion operations")
            if any(not values or len(set(values)) != len(values) for values in components.values()):
                raise ValueError("Composition components need nonempty distinct tokens")
            ordinal = key - 1 if type(key) is int and key > 0 else int(digest, 16)
            selected = {}
            for name in fields:
                values = components[name]
                selected[name] = values[ordinal % len(values)]
                ordinal //= len(values)
            value = template.format_map(selected)
        elif spec.id == "formatted_identifier":
            alphabet, width = parameters["alphabet"], parameters["width"]
            if len(set(alphabet)) != len(alphabet) or type(key) is not int or key < 1:
                raise ValueError("Identifier alphabet must be distinct and entity coordinates must be positive integers")
            if context.get("entity_key_mode") == "determinant_tuple":
                # A determinant hash identifies an assignment, not a requested
                # ordinal. Choose within the declared namespace reproducibly.
                available = len(alphabet) ** width - parameters["start"]
                if available <= 0:
                    raise ValueError("Identifier namespace exhausted")
                ordinal = parameters["start"] + int(digest, 16) % available
            else:
                ordinal = key - 1 + parameters["start"]
            if ordinal >= len(alphabet) ** width:
                raise ValueError("Identifier namespace exhausted")
            digits = []
            for _ in range(width):
                digits.append(alphabet[ordinal % len(alphabet)])
                ordinal //= len(alphabet)
            value = parameters["prefix"] + "".join(reversed(digits)) + parameters["suffix"]
        elif spec.id == "expand_seed_string":
            examples = [text.split() for text in parameters["examples"]]
            if not examples or any(not words for words in examples):
                raise ValueError("Open vocabulary expansion needs nonempty string examples")
            width = len(rng.choice(examples))
            words = [rng.choice([row[i] for row in examples if len(row) > i]) for i in range(width)]
            value = " ".join(words) + " " + digest[:16]
        elif spec.id == "render_case":
            value = getattr(context["inputs"][index]["value"], parameters["case"])()
        elif spec.id.startswith("copy_") and spec.inputs == spec.outputs == {"value": spec.id.removeprefix("copy_")}:
            value = context["inputs"][index]["value"]
        else:
            raise ValueError("builtin implementation unavailable")
        records.append({"value": value})
    return records


def typed(value, dtype):
    if dtype not in PROTOTYPE_TYPES:
        return False
    if dtype == "integer":
        return type(value) is int
    if dtype == "decimal":
        try:
            return type(value) in (str, int, float, Decimal) and Decimal(str(value)).is_finite()
        except Exception:
            return False
    if dtype == "boolean":
        return type(value) is bool
    if dtype in ("date", "datetime"):
        try:
            return parse_date(value).isoformat() == value if dtype == "date" else format_timestamp(parse_timestamp(value)) == value
        except (TypeError, ValueError, OverflowError):
            return False
    return isinstance(value, str)


def mechanically_validate(spec: MethodSpec, parameters: dict, context: dict | None = None,
                          checks: dict | None = None, *, entity_keys=None) -> dict:
    """Checks are local validators keyed by condition name; model text is not proof."""
    from .validator import parameter_errors
    context = context or {"seed": 17}
    checks = checks or {}
    try:
        if spec.reproducibility != "entity_key_seed_method_version" or not spec.id.strip() or not spec.version.strip():
            raise ValueError("method requires a versioned deterministic interface")
        if not spec.outputs or any(dtype not in PROTOTYPE_TYPES for dtype in list(spec.inputs.values()) + list(spec.outputs.values())):
            raise ValueError("generator inputs and outputs must use prototype data types")
        errors = parameter_errors(parameters, spec.parameter_schema)
        if errors:
            raise ValueError("; ".join(errors))
        if spec.resources:
            raise ValueError("method requires verified resource resolution before execution")
        if any(c not in checks for c in spec.validation_conditions):
            raise ValueError("validation condition needs a local validator")
        keys = [101, 202, 101] if entity_keys is None else entity_keys
        if not isinstance(keys, list) or len(keys) != 3 or keys[0] != keys[2] or keys[0] == keys[1]:
            raise ValueError("Review keys need two distinct entities and a repeated first entity")
        fixtures = context.get("inputs")
        if spec.inputs and fixtures is None:
            raise ValueError("Input-dependent method acceptance requires typed context.inputs fixtures for keys [101,202,101]")
        if fixtures is not None:
            if len(fixtures) != 3 or fixtures[0] != fixtures[2] or any(set(r) != set(spec.inputs) or
                any(not typed(r[k], dtype) for k, dtype in spec.inputs.items()) for r in fixtures):
                raise ValueError("Input fixtures must be typed, aligned to [101,202,101], and repeat the first entity")
        def call(row_keys, indices):
            aligned = dict(context)
            if fixtures is not None:
                aligned["inputs"] = [fixtures[i] for i in indices]
            return runner(spec, parameters, row_keys, aligned)
        runner = _generated_sample if spec.implementation else _builtin_sample
        first = call(keys, [0, 1, 2])
        repeat = call(keys, [0, 1, 2])
        permuted = call([keys[1], keys[0]], [1, 0])
        chunked = call(keys[:1], [0]) + call(keys[1:], [1, 2])
        if not isinstance(first, list) or len(first) != len(keys):
            raise ValueError("wrong sample record count")
        if first != repeat or first[0] != first[2] or permuted != [first[1], first[0]] or first != chunked:
            raise ValueError("entity values depend on call order or are nondeterministic")
        for record in first:
            if not isinstance(record, dict) or set(record) != set(spec.outputs):
                raise ValueError("output fields do not match method spec")
            if any(not typed(record[name], dtype) for name, dtype in spec.outputs.items()):
                raise ValueError("output types do not match method spec")
        for condition in spec.validation_conditions:
            if not checks[condition](first, parameters, context):
                raise ValueError(f"condition failed: {condition}")
        return {"passed": True, "sample_records": len(first), "checks": ["types", "determinism", "entity_identity", "order_independence"] + spec.validation_conditions,
                "implementation_hash": hashlib.sha256((spec.implementation or spec.id).encode()).hexdigest(),
                "semantic_assurance": "not_established", "interface_version": "1",
                "tested_parameters": parameters, "tested_context": context}
    except (ValueError, TypeError, KeyError, SyntaxError, subprocess.TimeoutExpired, json.JSONDecodeError, OverflowError) as exc:
        return {"passed": False, "error": str(exc), "semantic_assurance": "not_established"}


def accept_method(registry: Registry, spec: MethodSpec, parameters: dict, checks=None, *, context=None) -> dict:
    registry.add_method(spec)
    report = mechanically_validate(spec, parameters, context=context, checks=checks)
    if report["passed"]:
        registry.add_method(spec, "accepted", report)
        registry.runtime_checks.update(checks or {})
    else:
        registered = registry.method(ContractRef(spec.id, spec.version))
        if registered.state != "accepted":
            registered.mechanical_report = report
    registry.save()
    return report


def check_conditions(registry, spec, records, parameters, context):
    if spec.implementation is None:
        return  # Repository builtin invariants are enforced by hard value rules.
    for name in spec.validation_conditions:
        checker = registry.runtime_checks.get(name)
        if checker is None:
            raise ValueError("Required trusted runtime validator is unavailable: " + name)
        if not checker(records, parameters, context):
            raise ValueError("Runtime method validation condition failed: " + name)


def sample_attribute(registry: Registry, ref: ContractRef, entity_keys: list, seed=0) -> list:
    definition = registry.get(ref)
    if definition is None or definition.method is None:
        raise ValueError("sample requires an accepted base contract")
    if definition.dtype not in PROTOTYPE_TYPES:
        raise ValueError("contract data type is outside the prototype")
    if definition.generation is None:
        raise ValueError("sample requires a complete generation profile; upgrade the legacy contract")
    method = registry.method(definition.method)
    if method is None or method.state != "accepted":
        raise ValueError("method is not accepted")
    params = {k: p.value for k, p in definition.parameters.items()}
    context = {"seed": seed, "contract_id": definition.joint_group or definition.id}
    runner = _generated_sample if method.spec.implementation else _builtin_sample
    unique = definition.generation.duplicates.value["policy"] == "unique_per_entity" or (definition.constraints.get("unique") and definition.constraints["unique"].value)
    if unique and method.spec.id in ("sample_integer", "sample_decimal", "sample_date", "sample_datetime"):
        values = _unique_uniform(method.spec, params, entity_keys, context)
    else:
        if method.spec.id.startswith("sample_resource_") and not method.spec.implementation:
            from .vocabularies import sample_resource
            records = sample_resource(registry, params, entity_keys, context)
        else:
            records = runner(method.spec, params, entity_keys, context)
        check_conditions(registry, method.spec, records, params, context)
        values = [r[definition.output_field] for r in records]
    rate = definition.generation.nulls.value["rate"]
    if rate:
        for i, key in enumerate(entity_keys):
            token = to_json([seed, context["contract_id"], "null", key])
            probability = int(hashlib.sha256(token.encode()).hexdigest(), 16) / (2 ** 256)
            if probability < rate:
                values[i] = None
    validate_values(definition, entity_keys, values)
    return values


def _unique_uniform(spec, parameters, keys, context):
    """Seeded finite-grid permutation: constructive uniqueness, bounded memory."""
    if spec.id == "sample_integer":
        low, high = parameters["min"], parameters["max"]
        capacity = high - low + 1
    elif spec.id == "sample_decimal":
        low, high, factor = decimal_grid(parameters)
        capacity = high - low + 1
    else:
        start, step, capacity = temporal_grid(spec.outputs["value"], parameters)
    if capacity < 1:
        raise ValueError("Empty uniqueness domain")
    values = []
    for key in keys:
        owner = key.get("owner_iri") if isinstance(key, dict) else None
        ordinal = key.get("entity_key") if isinstance(key, dict) else key
        if type(ordinal) is not int or not 1 <= ordinal <= capacity:
            raise ValueError("Finite uniqueness requires entity ordinals in [1,capacity]")
        rng = random.Random(int(hashlib.sha256(to_json([context, spec.id, spec.version, "unique_permutation", owner]).encode()).hexdigest(), 16))
        multiplier = rng.randrange(1, capacity + 1)
        while math.gcd(multiplier, capacity) != 1:
            multiplier = multiplier % capacity + 1
        index = (multiplier * (ordinal - 1) + rng.randrange(capacity)) % capacity
        if spec.id == "sample_integer":
            value = low + index
        elif spec.id == "sample_decimal":
            value = str(Decimal(low + index) / factor)
        else:
            from datetime import timedelta
            value = start + (timedelta(days=index * step) if spec.id == "sample_date" else timedelta(seconds=index * step))
            value = value.isoformat() if spec.id == "sample_date" else format_timestamp(value)
        values.append(value)
    return values


def validate_values(definition, entity_keys, values):
    """Apply the same contract checks to sampled, looked-up and derived values."""
    if len(entity_keys) != len(values):
        raise ValueError("wrong sample record count")
    errors = constraint_errors(definition)
    if errors:
        raise ValueError("; ".join(errors))
    for value in values:
        if value is not None and not typed(value, definition.dtype):
            raise ValueError("sample violates contract output type")
        check_value_pattern(value, definition)
        check_support(definition, value)
        for name, constraint in definition.constraints.items():
            if name == "min_length" and value is not None and len(value) < constraint.value:
                raise ValueError("sample violates min_length")
            if name == "max_length" and value is not None and len(value) > constraint.value:
                raise ValueError("sample violates max_length")
            if name == "regex" and value is not None:
                import re
                if re.fullmatch(constraint.value, value) is None:
                    raise ValueError("sample violates regex constraint")
            if name == "nullable" and constraint.value is False and value is None:
                raise ValueError("sample violates nullability")
            if name == "enum" and value is not None and value not in constraint.value:
                raise ValueError("sample violates finite vocabulary")
            if name in ("min", "max") and value is not None:
                numeric, bound = bound_value(definition.dtype, value), bound_value(definition.dtype, constraint.value)
                if (name == "min" and numeric < bound) or (name == "max" and numeric > bound):
                    raise ValueError("sample violates bounds")
    unique = definition.constraints.get("unique")
    if (unique and unique.value is True) or definition.generation.duplicates.value["policy"] == "unique_per_entity":
        by_value = {}
        for key, value in zip(entity_keys, values):
            if value is None:
                continue
            token = to_json(value)
            if token in by_value and by_value[token] != key:
                raise ValueError("sample violates uniqueness across distinct entities")
            by_value[token] = key


def sample_operation(registry, operation, row_keys, readers, columns, seed, definitions):
    """Resolve operation inputs and use canonical determinant values when declared."""
    params = {name: p.value for name, p in operation.parameters.items()}
    determinant_keyed = operation.kind == "determinant_sample"
    sampling_keys = row_keys
    if determinant_keyed:
        from .join_observations import value_token
        row_keys = [tuple(value_token(read(c, operation.input_paths.get(c)), columns[c].dtype)
                          for c in operation.inputs) for read in readers]
        if any(None in key for key in row_keys):
            raise ValueError("Null determinant in vocabulary dependency: " + operation.id)
        sampling_keys = list(dict.fromkeys(row_keys))
        context = {"seed": seed, "contract_id": operation.id}
        if params.get("key_fields"):
            from .vocabularies import sample_determinant_resource
            generated = sample_determinant_resource(registry, params, sampling_keys, context)
        else:
            generated = sample_records(registry, operation.method, params, sampling_keys, context)
        by_key = dict(zip(sampling_keys, generated))
        records = [by_key[key] for key in row_keys]
    else:
        inputs = [{role: read(c, operation.input_paths.get(c)) for c, role in operation.input_fields.items()}
                  for read in readers]
        records = sample_records(registry, operation.method, params, row_keys,
                                 {"seed": seed, "contract_id": operation.id, "inputs": inputs})
    for column, field in operation.output_fields.items():
        definition = definitions[column]
        rate = definition.generation.nulls.value["rate"]
        if not rate:
            continue
        namespace = ([params["resource_id"], params["resource_version"], params["group"]]
                     if determinant_keyed else definition.joint_group or definition.id)
        missing = set()
        for key in sampling_keys:
            token = to_json([seed, namespace, "null", key])
            if int(hashlib.sha256(token.encode()).hexdigest(), 16) / 2**256 < rate:
                missing.add(to_json(key))
        records = [{**record, field: None} if to_json(key) in missing else record
                   for key, record in zip(row_keys, records)]
    return records


def sample_records(registry, ref, parameters, entity_keys, context):
    """Execute an accepted operation method with aligned per-entity input records."""
    from .validator import parameter_errors
    method = registry.method(ref)
    if method is None or method.state != "accepted":
        raise ValueError("operation method is not accepted")
    if method.spec.resources:
        raise ValueError("Operation resources require a verified runtime resolver")
    nullable_copy = (not method.spec.implementation and method.spec.id.startswith("copy_")
                     and method.spec.inputs == method.spec.outputs == {"value": method.spec.id.removeprefix("copy_")})
    if method.spec.inputs:
        inputs = context.get("inputs")
        if not isinstance(inputs, list) or len(inputs) != len(entity_keys) or any(set(r) != set(method.spec.inputs) or
            any(not ((nullable_copy and r[k] is None) or typed(r[k], dtype))
                for k, dtype in method.spec.inputs.items()) for r in inputs):
            raise ValueError("Operation needs typed, nonnull input records aligned with entity_keys")
    errors = parameter_errors(parameters, method.spec.parameter_schema)
    if errors:
        raise ValueError("; ".join(errors))
    runner = _generated_sample if method.spec.implementation else _builtin_sample
    if method.spec.id.startswith("sample_resource_") and not method.spec.implementation:
        from .vocabularies import sample_resource
        records = sample_resource(registry, parameters, entity_keys, context)
    else:
        records = runner(method.spec, parameters, entity_keys, context)
    if not isinstance(records, list) or len(records) != len(entity_keys):
        raise ValueError("operation returned an invalid record count")
    if any(not isinstance(r, dict) or set(r) != set(method.spec.outputs) or
           any(not ((nullable_copy and r[k] is None) or typed(r[k], dtype))
               for k, dtype in method.spec.outputs.items()) for r in records):
        raise ValueError("operation outputs violate method types")
    check_conditions(registry, method.spec, records, parameters, context)
    return records


def sample_binding(registry, binding, row_keys, relationship_maps, seed=0):
    """Tiny lookup example only; relationships are evaluator-private mappings."""
    entity_keys = list(row_keys)
    for property_iri in binding.entity_path:
        mapping = relationship_maps.get(property_iri)
        if mapping is None or any(key not in mapping for key in entity_keys):
            raise ValueError("missing entity relationship mapping")
        entity_keys = [mapping[key] for key in entity_keys]
    definition = registry.get(binding.contract)
    if definition and definition.identity.context.get("scope") == "shared_property":
        if not binding.entity_owner_iri:
            raise ValueError("shared attribute sampling requires an entity owner")
        entity_keys = [{"owner_iri": binding.entity_owner_iri, "entity_key": key} for key in entity_keys]
    return sample_attribute(registry, binding.contract, entity_keys, seed)
