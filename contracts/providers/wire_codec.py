"""Lossless generic request packing and equivalent JSON Schema factoring.

No domain decisions, target changes, output edits or context-guard relaxation.
"""
from collections import Counter
from copy import deepcopy
from itertools import count
import json
import re

COLS, ROWS = "__wire_columns__", "__wire_rows__"
POOL, META = "__wire_strings__", "__wire_codec__"
NOTE = """Lossless wire codec: lists of objects with identical field sets may be
represented as {__wire_columns__: [field names], __wire_rows__: [[values...], ...]}.
Each row reconstructs one object by pairing values with column names. Strings
such as ~s0 are references into the top-level __wire_strings__ dictionary; expand
them wherever used. The expansion is exact and has been round-trip checked.
Read the expanded logical payload described by the original planning prompt.
Return FULL ORIGINAL target handles, canonical IDs and evidence IDs, never wire
references. No evidence or requirement is omitted. Output schema $defs/$ref
factoring is semantically equivalent to the original schema; output JSON has
the original format, not the input transport format."""


def unpack_payload(payload):
    """Expand the public input codec for inspection and exact round-trip tests."""
    pool = payload.get(POOL, {})
    def unpack(value):
        if isinstance(value, str):
            return pool.get(value, value)
        if isinstance(value, list):
            return [unpack(item) for item in value]
        if isinstance(value, dict):
            if set(value) == {COLS, ROWS}:
                keys = value[COLS]
                if any(len(row) != len(keys) for row in value[ROWS]):
                    raise ValueError("Malformed wire object row")
                return [{key: unpack(item) for key, item in zip(keys, row)} for row in value[ROWS]]
            return {key: unpack(item) for key, item in value.items()}
        return value
    return unpack({key: value for key, value in payload.items() if key not in (POOL, META)})


def pack_payload(payload):
    # Keep every supplied column handle directly readable/copyable. Pooling is
    # an input representation, never permission to return aliases as targets.
    protected = set(payload.get("attribute_handles", []))
    protected.update(a["attribute_ref"] for a in payload.get("attributes", []) if isinstance(a, dict) and a.get("attribute_ref"))
    def pack(value):
        if isinstance(value, dict):
            if {COLS, ROWS, POOL, META} & set(value):
                raise ValueError("Reserved wire keys in source payload; use evidence transport off for this input")
            return {k: pack(v) for k, v in value.items()}
        if isinstance(value, list):
            if len(value) >= 3 and all(isinstance(v, dict) for v in value):
                keys = sorted(value[0])
                if keys and all(set(v) == set(keys) for v in value):
                    return {COLS: keys, ROWS: [[pack(v[k]) for k in keys] for v in value]}
            return [pack(v) for v in value]
        return value
    tables = pack(payload)
    counts = Counter()
    def collect(value):
        if isinstance(value, str):
            counts[value] += 1
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, dict):
            for k, v in value.items():
                if k != COLS:
                    collect(v)
    collect(tables)
    prefix = "~s"
    while any(re.fullmatch(re.escape(prefix) + r"\d+", text) for text in counts):
        prefix = "~" + prefix
    selected = []
    for value, count in sorted(counts.items()):
        length = len(json.dumps(value, ensure_ascii=False).encode())
        if value not in protected and count >= 2 and length >= 24 and (count - 1) * length - count * 10 > 24:
            selected.append(value)
    lookup = {value: prefix + str(i) for i, value in enumerate(selected)}
    pool = {ref: value for value, ref in lookup.items()}
    def refs(value):
        if isinstance(value, str):
            return lookup.get(value, value)
        if isinstance(value, list):
            return [refs(v) for v in value]
        if isinstance(value, dict):
            return {k: v if k == COLS else refs(v) for k, v in value.items()}
        return value
    result = refs(tables)
    def unpack(value):
        if isinstance(value, str):
            return pool.get(value, value)
        if isinstance(value, list):
            return [unpack(v) for v in value]
        if isinstance(value, dict):
            if set(value) == {COLS, ROWS}:
                return [{k: unpack(v) for k, v in zip(value[COLS], row)} for row in value[ROWS]]
            return {k: unpack(v) for k, v in value.items()}
        return value
    if unpack(result) != payload:
        raise ValueError("Wire payload roundtrip differs")
    result[POOL] = pool
    result[META] = {"version": "1", "roundtrip_verified": True, "string_prefix": prefix,
                    "dictionary_entries": len(pool), "source_fields_removed": 0}
    return result


def factor_schema(schema):
    counts = Counter()
    schema_maps = {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
    schema_lists = {"anyOf", "oneOf", "allOf", "prefixItems"}
    schema_values = {"items", "additionalItems", "additionalProperties", "unevaluatedProperties", "unevaluatedItems",
                     "contains", "propertyNames", "not", "if", "then", "else", "contentSchema"}
    def children(value, callback):
        # A properties map is not itself a schema. Neither are enum/default
        # instance values. Only factor actual schema positions.
        if not isinstance(value, dict):
            return deepcopy(value)
        result = {}
        for key, child in value.items():
            if key in schema_maps and isinstance(child, dict):
                result[key] = {name: callback(node) for name, node in child.items()}
            elif key in schema_lists and isinstance(child, list):
                result[key] = [callback(node) for node in child]
            elif key in schema_values:
                result[key] = [callback(node) for node in child] if isinstance(child, list) else callback(child)
            else:
                result[key] = deepcopy(child)
        return result
    def signature(value):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    scoped = False
    root_definitions = schema.get("$defs", {}) if isinstance(schema, dict) else {}
    def check_scope(value):
        nonlocal scoped
        if isinstance(value, dict):
            if set(value) & {"$id", "$anchor", "$dynamicAnchor", "$dynamicRef", "$recursiveAnchor", "$recursiveRef"}:
                scoped = True
            ref = value.get("$ref")
            if "$ref" in value and (not isinstance(ref, str)
                                    or not re.fullmatch(r"#/\$defs/[a-zA-Z0-9_-]+", ref)
                                    or ref.split("/")[-1] not in root_definitions):
                scoped = True
            children(value, check_scope)
    check_scope(schema)
    # Plain local references to root definitions survive factoring. Other
    # references and identifier scopes may depend on the fragment's location.
    if scoped:
        return deepcopy(schema)
    def collect(value):
        if isinstance(value, dict):
            token = signature(value)
            if len(token) >= 100 and "$ref" not in value and "$id" not in value and "$anchor" not in value:
                counts[token] += 1
            children(value, collect)
    collect(schema)
    candidates = sorted(token for token, n in counts.items() if n >= 2)
    aliases = (name for name in (f"w{i:x}" for i in count()) if name not in root_definitions)
    names = dict(zip(candidates, aliases))
    definitions = {}
    def lower(value, *, own=False):
        if isinstance(value, dict):
            token = signature(value)
            if token in names and not own:
                name = names[token]
                if name not in definitions:
                    definitions[name] = None
                    definitions[name] = lower(value, own=True)
                return {"$ref": "#/$defs/" + name}
            return children(value, lower)
        return value
    result = lower(schema)
    original_defs = deepcopy(result.get("$defs", {}))
    if set(original_defs) & set(definitions):
        raise ValueError("Schema definition collision")
    if definitions:
        result["$defs"] = {**original_defs, **definitions}
    def expand(value):
        if isinstance(value, dict):
            ref = value.get("$ref", "")
            name = ref.removeprefix("#/$defs/")
            if set(value) == {"$ref"} and name in definitions:
                return expand(definitions[name])
            return children(value, expand)
        return value
    expanded = expand(result)
    if definitions:
        expanded["$defs"] = {k: v for k, v in expanded["$defs"].items() if k not in definitions}
        if "$defs" not in schema:
            del expanded["$defs"]
    if expanded != schema:
        raise ValueError("Factored schema expands to a different schema")
    return result
