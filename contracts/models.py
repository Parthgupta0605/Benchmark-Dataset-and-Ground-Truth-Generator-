"""Provider-independent contract format and strict JSON decoding (stdlib only)."""
from __future__ import annotations

import json
import math
import types
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

FORMAT_VERSION = "0.2"
VALIDATOR_VERSION = "18"
INTERFACE_VERSION = "1"
Origin = Literal["schema_explicit", "ontology_explicit", "schema_conversion", "policy_default", "llm_proposed"]
PhysicalType = Literal["string", "integer", "decimal", "number", "boolean", "date", "datetime", "json"]
# The broader input/registry decoder preserves historical and unsupported types.
# New executable plans use only these six types; datetime means a UTC timestamp.
PROTOTYPE_TYPES = ("string", "integer", "decimal", "boolean", "date", "datetime")
Role = Literal["base", "conditional", "derived", "reference", "representation"]


class DecodeError(ValueError):
    pass


def decode(cls, value, path="$", depth=0):
    """Reject unknown fields, wrong types and non-JSON values; never coerce facts."""
    if depth > 50:
        raise DecodeError(f"{path}: nesting exceeds 50")
    origin, args = get_origin(cls), get_args(cls)
    if cls is Any:
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float and math.isfinite(value):
            return value
        if isinstance(value, list):
            return [decode(Any, v, f"{path}[{i}]", depth + 1) for i, v in enumerate(value)]
        if isinstance(value, dict) and all(isinstance(k, str) for k in value):
            return {k: decode(Any, v, f"{path}.{k}", depth + 1) for k, v in value.items()}
        raise DecodeError(f"{path}: expected a finite JSON value")
    if origin in (Union, types.UnionType):
        for alternative in args:
            try:
                return decode(alternative, value, path, depth + 1)
            except DecodeError:
                pass
        raise DecodeError(f"{path}: incompatible value for {cls}")
    if origin is Literal:
        if value not in args or not any(type(value) is type(a) for a in args):
            raise DecodeError(f"{path}: expected one of {args}")
        return value
    if origin is list:
        if not isinstance(value, list):
            raise DecodeError(f"{path}: expected array")
        return [decode(args[0], v, f"{path}[{i}]", depth + 1) for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise DecodeError(f"{path}: expected object")
        return {decode(args[0], k, path, depth + 1): decode(args[1], v, f"{path}.{k}", depth + 1)
                for k, v in value.items()}
    if is_dataclass(cls):
        if not isinstance(value, dict):
            raise DecodeError(f"{path}: expected object")
        known = {f.name: f for f in fields(cls)}
        extra = set(value) - set(known)
        if extra:
            raise DecodeError(f"{path}: unknown fields {sorted(extra)}")
        hints = get_type_hints(cls)
        result = {}
        for name, f in known.items():
            if name in value:
                result[name] = decode(hints[name], value[name], f"{path}.{name}", depth + 1)
            elif f.default is MISSING and f.default_factory is MISSING:
                raise DecodeError(f"{path}.{name}: required field missing")
        return cls(**result)
    if cls is float and type(value) in (int, float) and math.isfinite(value):
        return float(value)
    if cls is type(None) and value is None:
        return None
    if type(value) is cls:
        return value
    raise DecodeError(f"{path}: expected {cls.__name__}")


def json_schema(cls):
    origin, args = get_origin(cls), get_args(cls)
    if cls is Any:
        return {}
    if origin in (Union, types.UnionType):
        return {"anyOf": [json_schema(a) for a in args]}
    if origin is Literal:
        return {"enum": list(args)}
    if origin is list:
        return {"type": "array", "items": json_schema(args[0])}
    if origin is dict:
        return {"type": "object", "additionalProperties": json_schema(args[1])}
    if is_dataclass(cls):
        hints = get_type_hints(cls)
        return {"type": "object", "additionalProperties": False,
                "properties": {f.name: json_schema(hints[f.name]) for f in fields(cls)},
                "required": [f.name for f in fields(cls)
                             if f.default is MISSING and f.default_factory is MISSING]}
    return {"type": {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}[cls]}


def to_json(value):
    return json.dumps(asdict(value) if is_dataclass(value) else value,
                      sort_keys=True, ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class Evidence:
    origin: Origin
    source: str
    rationale: str = ""


@dataclass
class Parameter:
    value: Any
    evidence: Evidence


@dataclass
class Fact:
    predicate: str
    value: Any
    evidence: Evidence


@dataclass(frozen=True)
class Identity:
    owner_iri: str
    property_iri: str
    context: dict[str, str] = field(default_factory=dict)


@dataclass
class InputColumn:
    id: str
    name: str
    dtype: PhysicalType
    identity: Identity | None
    property_iri: str | None = None
    entity_path: list[str] = field(default_factory=list)
    primary_key: bool = False
    foreign_table: str | None = None
    foreign_column: str | None = None
    facts: list[Fact] = field(default_factory=list)
    semantic_owner_iri: str | None = None


@dataclass
class InputTable:
    id: str
    name: str
    class_iris: list[str]
    columns: list[InputColumn]
    row_meaning: Parameter | None = None
    facts: list[Fact] = field(default_factory=list)


@dataclass
class Relationship:
    iri: str
    domain_iri: str
    range_iri: str
    evidence: Evidence


@dataclass
class OntologyContext:
    source: str
    content_hash: str
    ontology_iris: list[str] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)
    unresolved_imports: list[str] = field(default_factory=list)
    parse_errors: dict[str, str] = field(default_factory=dict)
    reasoning: str = "none"
    missing_definitions: list[str] = field(default_factory=list)


@dataclass
class InputBundle:
    ontology: OntologyContext
    tables: list[InputTable]
    relationships: list[Relationship] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    format_version: Literal["0.1"] = "0.1"
    # Additive, independently versioned evidence. Absent on historical bundles.
    ontology_evidence: dict[str, Any] | None = None


@dataclass
class GenerationPolicy:
    locale: str = "en"
    reference_date: str | None = None
    allow_synthetic_assumptions: bool = True
    repair_budget: int = 0
    max_response_bytes: int = 1_000_000
    max_resources: int = 20
    max_resource_items: int = 1000
    policy_version: str = "1"
    allow_model_defaults: bool = True


@dataclass(frozen=True)
class ContractRef:
    id: str
    version: str


@dataclass
class DistributionSpec:
    """Values live once in contract.parameters; bindings identify their meaning."""
    family: Parameter
    parameter_bindings: dict[str, str]
    conditioning: list[str] = field(default_factory=list)


@dataclass
class GenerationProfile:
    distribution: DistributionSpec
    pattern: Parameter
    nulls: Parameter
    duplicates: Parameter
    cardinality: Parameter
    dependencies: Parameter
    domain_rationale: Parameter


@dataclass
class Variation:
    """An executable rendering of canonical values, never a new value sampler."""
    id: str
    kind: Literal["identity", "affine", "mapping", "method"]
    evidence: Evidence
    weight: float | None = None
    unit: str | None = None
    factor: str = "1"
    offset: str = "0"
    scale: int | None = None
    rounding: str = "half_even"
    tolerance: str = "0"
    mapping: dict[str, Any] = field(default_factory=dict)
    method: ContractRef | None = None
    parameters: dict[str, Parameter] = field(default_factory=dict)
    category: Literal["unit", "abbreviation", "representation"] = "representation"


@dataclass
class AttributeContract:
    id: str
    version: str
    identity: Identity
    dtype: PhysicalType
    category: str
    evidence: Evidence
    method: ContractRef | None = None
    output_field: str = "value"
    parameters: dict[str, Parameter] = field(default_factory=dict)
    constraints: dict[str, Parameter] = field(default_factory=dict)
    reproducibility: str = "entity_key_seed_method_version"
    joint_group: str | None = None
    generation: GenerationProfile | None = None
    canonical_unit: str | None = None
    allowed_variations: list[Variation] = field(default_factory=list)
    variation_scope: Literal["column", "row"] = "column"


@dataclass
class OccurrenceRepresentation:
    """Rendering overrides for one binding; the canonical law stays immutable."""
    allowed_variations: list[Variation] = field(default_factory=list)
    variation_scope: Literal["column", "row"] = "column"


@dataclass
class Binding:
    column_id: str
    contract: ContractRef
    role: Role
    entity_path: list[str] = field(default_factory=list)
    row_scope: Literal["row_entity", "referenced_entity"] = "row_entity"
    entity_owner_iri: str | None = None
    representation: OccurrenceRepresentation | None = None


def occurrence_definition(definition, binding):
    """An ephemeral rendering view, never written back to the canonical registry."""
    if definition is None or binding.representation is None:
        return definition
    from copy import deepcopy
    result = deepcopy(definition)
    result.allowed_variations = deepcopy(binding.representation.allowed_variations)
    result.variation_scope = binding.representation.variation_scope
    return result


@dataclass
class Expression:
    op: str
    args: list[Any]


@dataclass
class Dependency:
    id: str
    kind: Literal["formula", "lookup", "conditional", "joint", "temporal", "aggregate", "representation", "determinant_sample"]
    inputs: list[str]
    outputs: list[str]
    evidence: Evidence
    scope: Literal["row", "entity", "table", "cross_table"] = "row"
    expression: Expression | None = None
    method: ContractRef | None = None
    parameters: dict[str, Parameter] = field(default_factory=dict)
    source_table: str | None = None
    group_keys: list[str] = field(default_factory=list)
    unit: str | None = None
    rounding: str | None = None
    input_fields: dict[str, str] = field(default_factory=dict)
    output_fields: dict[str, str] = field(default_factory=dict)
    phase: Literal["entity_generation", "after_source_population"] = "entity_generation"
    # Explicit FK column paths for input-dependent operations (not inherited outputs).
    input_paths: dict[str, list[str]] = field(default_factory=dict)
    group_path: list[str] = field(default_factory=list)
    aggregate_filter: dict[str, str] = field(default_factory=dict)


@dataclass
class Resource:
    id: str
    kind: str
    evidence: Evidence
    items: list[Any] = field(default_factory=list)
    location: str | None = None
    resolved: bool = False
    assurance: str = "unverified"
    capacity: int | None = None


@dataclass
class MethodSpec:
    id: str
    version: str
    purpose: str
    outputs: dict[str, PhysicalType]
    parameter_schema: dict[str, Any]
    inputs: dict[str, PhysicalType] = field(default_factory=dict)
    resources: list[str] = field(default_factory=list)
    reproducibility: str = "entity_key_seed_method_version"
    capacity: int | None = None
    implementation: str | None = None
    imports: list[str] = field(default_factory=list)
    validation_conditions: list[str] = field(default_factory=list)


@dataclass
class MembershipRule:
    """A rule for a single FK; scenario settings can override this whole rule."""
    distinct_parents: int | None = None
    participation_probability: float = 1.0
    children_per_parent: int | None = None
    count_method: ContractRef | None = None
    parameters: dict[str, Parameter] = field(default_factory=dict)


@dataclass
class Proposal:
    table_id: str
    definitions: list[AttributeContract]
    reused: list[ContractRef]
    bindings: list[Binding]
    dependencies: list[Dependency] = field(default_factory=list)
    methods: list[MethodSpec] = field(default_factory=list)
    resources: list[Resource] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    format_version: Literal["0.1", "0.2"] = FORMAT_VERSION
    row_meaning: Parameter | None = None
    memberships: dict[str, MembershipRule] = field(default_factory=dict)
    planning: dict[str, Any] = field(default_factory=dict)


@dataclass
class Issue:
    code: str
    message: str
    severity: Literal["error", "unresolved", "warning"] = "error"


@dataclass
class ValidationReport:
    status: Literal["ready", "ready_with_assumptions", "needs_resolution", "failed"]
    issues: list[Issue]
    execution_order: list[list[str]]
    executable: bool
    semantic_assurance: str = "unverified"
    feasibility: str = "runtime_checks_required"


@dataclass
class PlanResult:
    table_id: str
    proposal: Proposal | None
    validation: ValidationReport
    repairs: int = 0
    cache_hit: bool = False
    provider_metadata: list[dict[str, Any]] = field(default_factory=list)
