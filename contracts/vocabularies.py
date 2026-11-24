"""Immutable local vocabularies and entity-stable structured/compositional sampling."""
import hashlib
import math
import random
import string

from .models import MethodSpec, PROTOTYPE_TYPES, to_json
from .shared_models import Vocabulary


def validate_vocabulary(resource, registry=None):
    from .method_builder import typed
    if not resource.id.strip() or not resource.version.strip() or not resource.fields:
        raise ValueError("Vocabulary needs an ID, version and typed fields")
    if any(t not in PROTOTYPE_TYPES for t in resource.fields.values()):
        raise ValueError("Unsupported vocabulary field type")
    if resource.evidence.origin == "llm_proposed" and not resource.evidence.rationale.strip():
        raise ValueError("Synthetic vocabulary needs a rationale")
    if resource.kind == "records":
        if resource.generator is not None:
            raise ValueError("Record vocabulary cannot contain a generator recipe")
        if resource.components or resource.template is not None or resource.suffix_capacity != 1:
            raise ValueError("Record vocabulary cannot contain composition settings")
        if not resource.records or len(resource.records) > 10000:
            raise ValueError("Vocabulary " + resource.id + ": missing executable content; records needs 1..10000 seed tuples, or select kind='generator' with a method recipe (no enumerated vocabulary required)")
        for record in resource.records:
            if set(record) != set(resource.fields) or any(not typed(record[f], t) for f, t in resource.fields.items()):
                raise ValueError("Vocabulary records disagree with the typed fields")
        if len({to_json(r) for r in resource.records}) != len(resource.records):
            raise ValueError("Duplicate vocabulary records")
        for output, inputs in resource.dependencies.items():
            if output not in resource.fields or not inputs or not set(inputs) <= set(resource.fields):
                raise ValueError("Invalid vocabulary functional dependency")
        from .vocabulary_generators import check_dependencies
        check_dependencies(resource, resource.records)
    elif resource.kind == "composition":
        if resource.generator is not None:
            raise ValueError("Composition vocabulary cannot contain a generator recipe")
        if resource.records or resource.dependencies or list(resource.fields.values()) != ["string"]:
            raise ValueError("Composition needs one string output, without record dependencies")
        if not resource.components or any(not k.isidentifier() or not v or any(not isinstance(x, str) or not x for x in v)
                or len(set(v)) != len(v) for k, v in resource.components.items()):
            raise ValueError("Composition needs distinct nonempty string components")
        if sum(len(v) for v in resource.components.values()) > 10000:
            raise ValueError("Composition seed budget exceeded")
        if not isinstance(resource.template, str) or len(resource.template) > 512:
            raise ValueError("Composition needs a bounded template")
        fields = []
        for _, name, spec, conversion in string.Formatter().parse(resource.template):
            if name is not None:
                if name not in resource.components or spec or conversion:
                    raise ValueError("Template only permits plain component placeholders")
                fields.append(name)
        if set(fields) != set(resource.components) or len(fields) != len(set(fields)):
            raise ValueError("Template must use every component exactly once")
        if type(resource.suffix_capacity) is not int or not 1 <= resource.suffix_capacity <= 10**9:
            raise ValueError("Invalid composition suffix capacity")
    elif resource.kind == "generator":
        if resource.records or resource.components or resource.template is not None or resource.suffix_capacity != 1:
            raise ValueError("Generator resource cannot mix seed-record/composition settings")
        from .vocabulary_generators import validate_generator
        validate_generator(resource, registry)
    elif resource.kind == "semantic":
        raise ValueError("Vocabulary " + resource.id + ": semantic intent must be prepared by the planner before registration")
    else:
        raise ValueError("Unknown vocabulary kind")


def capacity(resource):
    if resource.kind == "generator":
        return resource.generator.capacity
    return len(resource.records) if resource.kind == "records" else math.prod(len(v) for v in resource.components.values()) * resource.suffix_capacity


def distinct_field_count(resource, records, field, weights=()):
    from .vocabulary_generators import _normalized
    return len({to_json(_normalized(row[field], resource.fields[field]))
                for i, row in enumerate(records) if not weights or weights[i] > 0})


def record_at(resource, index, registry=None):
    if not 0 <= index < capacity(resource):
        raise ValueError("Vocabulary index exceeds capacity")
    if resource.kind == "records":
        return resource.records[index]
    if resource.kind == "generator":
        return records_at(resource, [index], registry)[0]
    suffix = index % resource.suffix_capacity
    index //= resource.suffix_capacity
    parts = {}
    for name, values in sorted(resource.components.items()):
        parts[name] = values[index % len(values)]
        index //= len(values)
    value = resource.template.format(**parts)
    if resource.suffix_capacity > 1:
        value += " " + str(suffix + 1)
    return {next(iter(resource.fields)): value}


def records_at(resource, indices, registry=None):
    if any(type(i) is not int or not 0 <= i < capacity(resource) for i in indices):
        raise ValueError("Vocabulary index exceeds capacity")
    if resource.kind != "generator":
        return [record_at(resource, i) for i in indices]
    if registry is None:
        raise ValueError("Generator-backed resource needs its accepted method registry")
    if resource.generator.materialize:
        return [dict(finite_records(resource, registry)[i]) for i in indices]
    from .vocabulary_generators import generate_records
    return generate_records(resource, indices, registry)


def finite_records(resource, registry):
    if resource.kind == "records":
        return resource.records
    if resource.kind != "generator" or not resource.generator.materialize:
        return None
    from .vocabulary_generators import generate_records
    key = to_json(resource)
    if key not in registry.vocabulary_cache:
        bank = []
        for start in range(0, capacity(resource), 128):
            bank.extend(generate_records(resource, list(range(start, min(start + 128, capacity(resource)))), registry))
        from .vocabulary_generators import check_dependencies
        check_dependencies(resource, bank)
        registry.vocabulary_cache[key] = bank
    return registry.vocabulary_cache[key]


def referenced_generator_methods(registry, definitions):
    """Transitive method provenance without executing a recipe or building a bank."""
    refs = []
    for definition in definitions:
        if definition.method and definition.method.id.startswith("sample_resource_"):
            params = definition.parameters
            resource = registry.vocabulary(params["resource_id"].value, params["resource_version"].value)
            if resource and resource.kind == "generator":
                refs.extend(step.method for step in resource.generator.steps)
    return refs


def sample_indices(registry, parameters, keys, context, *, support=None, cover=False, unique=False, unique_keys=None):
    resource = registry.vocabulary(parameters["resource_id"], parameters["resource_version"])
    if resource is None:
        raise ValueError("Unknown vocabulary ID/version")
    field = parameters["field"]
    if field not in resource.fields:
        raise ValueError("Unknown vocabulary field")
    n = capacity(resource)
    weights = parameters.get("weights", [])
    if weights and ((resource.kind != "records" and not (resource.kind == "generator" and resource.generator.materialize)) or len(weights) != n or
            any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights) or not sum(weights) > 0):
        raise ValueError("Vocabulary weights need one nonnegative finite entry per record")
    if support is not None and (not support or len(set(support)) != len(support) or any(type(i) is not int or not 0 <= i < n for i in support)):
        raise ValueError("Invalid resource support")
    namespace = [context.get("seed", 0), "vocabulary", resource.id, resource.version,
        parameters["group"], context.get("entity_owner")]
    if unique:
        coordinates = keys if unique_keys is None else unique_keys
        if len(coordinates) != len(keys):
            raise ValueError("Unique resource coordinates must align with entity keys")
        # Ordinal coordinates have a construction without a population-sized
        # allocation map. Opaque logical keys retain the ordinary checked path.
        eligible = support
        if weights:
            cache = context.get("unique_support_cache", {})
            token = to_json(namespace + ["unique"])
            if token not in cache:
                rng = random.Random(int(hashlib.sha256(token.encode()).hexdigest(), 16))
                cache[token] = sorted((i for i, w in enumerate(weights) if w > 0),
                    key=lambda i: -math.log(max(rng.random(), 2**-53)) / weights[i]) if support is None else support
            eligible = cache[token]
        count = len(eligible) if eligible is not None else n
        if any(type(key) is not int or not 1 <= key <= count for key in coordinates):
            raise ValueError("Unique resource selection needs positive integer coordinates within available support")
        rng = random.Random(int(hashlib.sha256(to_json(namespace + ["unique-permutation"]).encode()).hexdigest(), 16))
        multiplier = rng.randrange(1, count + 1)
        while math.gcd(multiplier, count) != 1:
            multiplier = multiplier % count + 1
        offset = rng.randrange(count)
        positions = [((key - 1) if eligible is not None else (multiplier * (key - 1) + offset) % count) for key in coordinates]
        return [eligible[i] if eligible is not None else i for i in positions]
    output = []
    for key in keys:
        digest = hashlib.sha256(to_json(namespace + [key]).encode()).hexdigest()
        rng = random.Random(int(digest, 16))
        if cover and type(key) is int and 1 <= key <= len(support):
            index = support[key - 1]
        elif support is not None:
            local_weights = [weights[i] for i in support] if weights else None
            index = rng.choices(support, weights=local_weights, k=1)[0]
        elif weights:
            index = rng.choices(range(n), weights=weights, k=1)[0]
        else:
            index = rng.randrange(n)
        output.append(index)
    return output


def sample_resource(registry, parameters, keys, context, *, support=None, cover=False):
    resource = registry.vocabulary(parameters["resource_id"], parameters["resource_version"])
    indices = sample_indices(registry, parameters, keys, context, support=support, cover=cover)
    return [{"value": row[parameters["field"]]} for row in records_at(resource, indices, registry)]


def determinant_mapping(registry, resource, field, determinants):
    from .vocabulary_generators import dependency_mapping

    cache_key = ("determinant", resource.id, resource.version, field, tuple(determinants))
    if cache_key not in registry.vocabulary_cache:
        bank = resource.records if resource.kind == "records" else (resource.examples or finite_records(resource, registry) or [])
        registry.vocabulary_cache[cache_key] = dependency_mapping(resource, bank, field, determinants)
    return registry.vocabulary_cache[cache_key]


def sample_determinant_resource(registry, parameters, keys, context):
    resource = registry.vocabulary(parameters["resource_id"], parameters["resource_version"])
    field, determinants = parameters["field"], parameters["key_fields"]
    mapping = determinant_mapping(registry, resource, field, determinants)
    missing = [key for key in keys if key not in mapping]
    if missing and mapping and (resource.domain != "open" or resource.examples_complete):
        raise ValueError(f"Vocabulary {resource.id}.{field}: missing key {missing[0]} for closed determinant fields {determinants}")
    new = dict(zip(missing, sample_resource(registry, parameters, missing, context))) if missing else {}
    return [{"value": mapping[key]} if key in mapping else new[key] for key in keys]


def method_specs():
    props = {"resource_id": {"type": "string"}, "resource_version": {"type": "string"},
        "field": {"type": "string"}, "group": {"type": "string"},
        "weights": {"type": "array", "items": {"type": "number", "minimum": 0}}}
    schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    lookup_props = {**props, "key_fields": {"type": "array", "items": {"type": "string"}, "minItems": 1}}
    lookup_schema = {**schema, "properties": lookup_props, "required": list(lookup_props)}
    methods = [MethodSpec("sample_resource_" + t, version, purpose, {"value": t}, parameter_schema)
        for t in PROTOTYPE_TYPES for version, purpose, parameter_schema in (
            ("1", "Sample a versioned shared resource; fields with the same group and entity reuse one record", schema),
            ("2", "Read a tuple mapping for a determinant key and seed unseen keys in open resources", lookup_schema),
        )]
    methods.extend(MethodSpec("copy_" + t, "1", "Copy a declared canonical value", {"value": t},
        {"type": "object", "properties": {}, "additionalProperties": False}, inputs={"value": t})
        for t in PROTOTYPE_TYPES)
    methods.append(MethodSpec("render_case", "1", "Deterministic string case rendering; equality is recovered by declared case normalization",
        {"value": "string"}, {"type": "object", "properties": {"case": {"enum": ["upper", "lower", "title"]}},
        "required": ["case"], "additionalProperties": False}, inputs={"value": "string"}))
    return methods
