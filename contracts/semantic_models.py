"""Provider-independent typed semantic decisions shared by table and dataset planning."""
from dataclasses import dataclass, field
from typing import Any, Literal
from .models import Expression, MethodSpec
from .capabilities import CapabilityRequest

IR_VERSION = "1"

@dataclass
class SourceRef:
    attribute_ref: str
    relation_ref: str | None = None
    role: str | None = None


@dataclass
class AggregateFilter:
    source: str
    target: str
    operator: Literal["eq", "lt", "le", "gt", "ge"]


@dataclass
class RenderingDecision:
    kind: Literal["unit", "abbreviation"]
    output_unit: str | None = None
    mapping: dict[str, str] = field(default_factory=dict)
    include_identity: bool = False
    scope: Literal["column", "row"] = "column"
    scale: int = 2
    rounding: Literal["half_even", "half_up"] = "half_even"


@dataclass
class SemanticDecision:
    target: str
    kind: Literal["independent", "dependent_date", "mapping", "formula", "method", "aggregate", "inherit", "representation", "unsupported_capability", "determinant_sample"]
    rationale: str
    method_id: str | None = None
    method_version: str = "1"
    parameters: dict[str, Any] = field(default_factory=dict)
    sources: list[SourceRef] = field(default_factory=list)
    expression: Expression | None = None
    constraints: dict[str, Any] = field(default_factory=dict)
    pattern: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)
    provenance_class: Literal["model_hypothesis", "source_fact", "ontology_asserted", "ontology_entailed", "external_source", "user_requirement"] = "model_hypothesis"
    confidence: float | None = None
    null_rate: float = 0
    unique: bool = False
    canonical_unit: str | None = None
    rendering: RenderingDecision | None = None
    new_method: MethodSpec | None = None
    family: str | None = None
    # Aggregate source grouping is a declared FK handle, never an invented join.
    group_ref: str | None = None
    group_path: list[str] = field(default_factory=list)
    aggregate_filter: AggregateFilter | None = None
    capability: CapabilityRequest | None = None
    parameter_bindings: dict[str, str] = field(default_factory=dict)
    capacity: int | None = None
    uncertainty: str | None = None
    alternatives: list[str] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)


@dataclass
class CorrespondenceDecision:
    """A model interpretation, never an implicit copying/identity operation."""
    source: str
    target: str
    kind: Literal["property_meaning", "entity_identity", "representation"]
    rationale: str
    evidence_ids: list[str] = field(default_factory=list)
    confidence: float | None = None
    uncertainty: str | None = None
    provenance_class: Literal["model_hypothesis", "ontology_asserted"] = "model_hypothesis"


@dataclass
class SemanticPlan:
    decisions: list[SemanticDecision]
    ir_version: Literal["1"] = IR_VERSION
    row_meaning: str | None = None
    correspondences: list[CorrespondenceDecision] = field(default_factory=list)

