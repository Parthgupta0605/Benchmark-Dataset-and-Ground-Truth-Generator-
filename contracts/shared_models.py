"""Schema-level resource and relationship decisions, independent of domain labels."""
from dataclasses import dataclass, field
from typing import Any, Literal

from .models import ContractRef, Evidence, PhysicalType, json_schema
from .semantic_models import SemanticDecision, CorrespondenceDecision


@dataclass
class GeneratorSuggestion:
    """Semantic field generator choice; the planner binds executable outputs."""
    method_id: str
    parameters: dict[str, Any] = field(default_factory=dict)
    method_version: str = "1"
    inputs: dict[str, str] = field(default_factory=dict)


@dataclass
class VocabularyStep:
    id: str
    method: ContractRef
    outputs: dict[str, str]  # resource field -> method output
    parameters: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)  # method input -> prior resource field
    key_fields: list[str] = field(default_factory=list)


@dataclass
class VocabularyGenerator:
    capacity: int
    steps: list[VocabularyStep]
    seed: int = 0
    materialize: bool = False
    version: Literal["1"] = "1"


@dataclass
class Vocabulary:
    id: str
    version: str
    fields: dict[str, PhysicalType]
    evidence: Evidence
    kind: Literal["records", "composition", "generator", "semantic"] = "records"
    records: list[dict[str, Any]] = field(default_factory=list)
    components: dict[str, list[str]] = field(default_factory=dict)
    template: str | None = None
    # A composition can append a stable ordinal to expand beyond seed combinations.
    suffix_capacity: int = 1
    dependencies: dict[str, list[str]] = field(default_factory=dict)
    generator: VocabularyGenerator | None = None
    # Model intent, retained alongside the planner's executable preparation.
    domain: Literal["closed", "open"] | None = None
    estimated_size: int | None = None
    examples_complete: bool = False
    examples: list[dict[str, Any]] = field(default_factory=list)
    generators: dict[str, GeneratorSuggestion] = field(default_factory=dict)
    field_intents: dict[str, Literal["categorical", "composition", "identifier", "free_text", "numeric", "temporal", "boolean"]] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)


@dataclass
class ResourceAssignment:
    target: str
    resource_id: str
    resource_version: str
    field: str
    rationale: str
    group: str = "default"
    anchor: bool = False
    weights: list[float] = field(default_factory=list)
    null_rate: float = 0
    unique: bool = False


@dataclass
class SharedRendering:
    kind: Literal["identity", "mapping", "case", "unit"] = "identity"
    mapping: dict[str, str] = field(default_factory=dict)
    case: Literal["upper", "lower", "title"] = "upper"
    include_identity: bool = False
    scope: Literal["column", "row"] = "column"
    output_unit: str | None = None
    scale: int = 2
    rounding: Literal["half_even", "half_up"] = "half_even"


@dataclass
class ColumnReview:
    target: str
    disposition: Literal["resource", "decision", "inherited", "unresolved"]
    rationale: str


@dataclass
class ColumnRelationship:
    id: str
    kind: Literal["value_overlap", "keyed_reuse"]
    source: str
    target: str
    rationale: str
    source_key: str | None = None
    target_key: str | None = None
    metric: Literal["jaccard", "source_containment", "target_containment"] = "jaccard"
    target_overlap: float = 0
    tolerance: float = 0
    source_distinct: int | None = None
    target_distinct: int | None = None
    rendering: SharedRendering | None = None
    evidence: Evidence = field(default_factory=lambda: Evidence("llm_proposed", "schema relationship plan"))
    key_coverage: Literal["overlap", "target_subset", "same_keys"] | None = None
    # Planner-owned structural paths, persisted for execution and provenance.
    source_key_path: list[str] = field(default_factory=list)
    target_key_path: list[str] = field(default_factory=list)
    alignment_target: str | None = None


@dataclass
class SharedPlan:
    resources: list[Vocabulary] = field(default_factory=list)
    assignments: list[ResourceAssignment] = field(default_factory=list)
    relationships: list[ColumnRelationship] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    # v1 retains implicit source-population containment for old keyed_reuse plans.
    # v2 groups equivalent attributes without assuming their entity sets coincide.
    # v3 delegates vocabulary preparation and default grouping to the planner.
    version: Literal["1", "2", "3", "4"] = "3"
    decisions: list[SemanticDecision] = field(default_factory=list)
    correspondences: list[CorrespondenceDecision] = field(default_factory=list)
    representations: dict[str, SharedRendering] = field(default_factory=dict)
    column_reviews: list[ColumnReview] = field(default_factory=list)


def shared_plan_schema(*, semantic_only=False, registry=None, version="4"):
    """Semantic model interface or compatibility schema for executable plans."""
    from copy import deepcopy
    schema = json_schema(SharedPlan)
    vocabulary = schema["properties"]["resources"]["items"]
    semantic = deepcopy(vocabulary)
    semantic["properties"] = {k: v for k, v in semantic["properties"].items() if k in (
        "id", "version", "fields", "evidence", "kind", "domain", "estimated_size",
        "examples", "examples_complete", "generators", "dependencies", "field_intents", "units")}
    semantic["properties"]["kind"] = {"enum": ["semantic"]}
    semantic["properties"]["domain"] = {"enum": ["closed", "open"]}
    semantic["properties"]["estimated_size"] = {"type": "integer", "minimum": 1, "maximum": 10**9}
    semantic["required"] = ["id", "version", "fields", "evidence", "kind", "domain", "estimated_size", "examples_complete", "field_intents"]
    semantic["properties"]["generators"]["description"] = "Resource field to generator suggestion; executable output binding is planner-owned."
    semantic["properties"]["evidence"]["properties"]["rationale"] = {"type": "string", "minLength": 1}
    if registry is not None:
        from .vocabulary_preparation import suggestion_catalog
        choices = []
        for method in suggestion_catalog(registry)["generators"]:
            branch = json_schema(GeneratorSuggestion)
            branch["properties"]["method_id"] = {"enum": [method["id"]]}
            branch["properties"]["method_version"] = {"enum": [method["version"]]}
            branch["properties"]["parameters"] = deepcopy(method["parameter_schema"])
            if method["parameter_schema"].get("required"):
                branch["required"].append("parameters")
            choices.append(branch)
        semantic["properties"]["generators"]["additionalProperties"] = {"anyOf": choices}
    if semantic_only:
        if version not in ("3", "4"):
            raise ValueError("Unknown semantic shared-plan version")
        if version == "3":
            for name in ("decisions", "correspondences", "representations", "column_reviews"):
                if name == "representations":
                    schema["properties"][name]["maxProperties"] = 0
                else:
                    schema["properties"][name]["maxItems"] = 0
            semantic["required"].remove("field_intents")
        for name in ("source_key_path", "target_key_path", "alignment_target"):
            schema["properties"]["relationships"]["items"]["properties"].pop(name)
        assignments = schema["properties"]["assignments"]["items"]
        assignments["properties"]["anchor"]["description"] = (
            "Required true for exactly one assignment in every table-local resource group, including "
            "singleton groups and isolated keyed_reuse endpoints; the sole assignment anchors a singleton. "
            "Choose the most-limiting field in a multi-field group. value_overlap endpoints must be anchors."
        )
        assignments["properties"]["group"]["description"] = (
            "Table-local coherent tuple group. Reuse a group only when its assignments use the same resource/version "
            "and joint record-selection law. Use separate groups for different resources or independent attributes; "
            "a keyed_reuse endpoint must not pull unrelated table fields into its group."
        )
        assignments["properties"]["rationale"]["minLength"] = 1
        assignments["required"].append("anchor")

        relationship_list = schema["properties"]["relationships"]
        relationship = relationship_list["items"]
        overlap = deepcopy(relationship)
        overlap["properties"]["kind"] = {"enum": ["value_overlap"]}
        overlap["properties"]["source_distinct"] = {"type": "integer", "minimum": 1}
        overlap["properties"]["target_distinct"] = {"type": "integer", "minimum": 1}
        overlap["properties"]["target_overlap"] = {"type": "number", "minimum": 0, "maximum": 1}
        overlap["properties"]["tolerance"] = {"type": "number", "minimum": 0, "maximum": 1}
        overlap["properties"]["metric"] = {"enum": ["jaccard", "source_containment", "target_containment"]}
        overlap["properties"]["key_coverage"] = {"type": "null"}
        overlap["properties"]["source_distinct"]["description"] = "Required distinct anchor values in the source population."
        overlap["properties"]["target_distinct"]["description"] = "Required distinct anchor values in the target population."
        overlap["properties"]["target_overlap"]["description"] = (
            "Required explicit overlap target; use a positive value when the scenario needs a join."
        )
        overlap["properties"]["key_coverage"]["description"] = "Not valid for value_overlap; omit this property."
        overlap["required"] = list(dict.fromkeys(overlap["required"] + [
            "source_distinct", "target_distinct", "target_overlap", "metric", "tolerance",
        ]))
        overlap["description"] = (
            "Controlled overlap on the coherent group's declared anchor. Both assignments must use the same "
            "resource ID/version/field, but stay in independent local groups. key_coverage is not valid."
        )
        keyed_reuse = deepcopy(relationship)
        keyed_reuse["properties"]["kind"] = {"enum": ["keyed_reuse"]}
        keyed_reuse["description"] = (
            "Exact canonical-value reuse for the same key-owned attribute, aligned by source_key and target_key. "
            "All endpoints must use one compatible resource/version/field and weight law. Only the declared endpoints "
            "are equivalent; keep unrelated fields in their own local resource groups."
        )
        relationship_list["items"] = {"oneOf": [overlap, keyed_reuse]}
        schema["properties"]["resources"]["items"] = semantic
        schema["properties"]["version"] = {"enum": [version]}
        schema["required"] = list(schema["properties"])
        if version == "3":
            schema["required"] = [name for name in schema["required"] if name not in (
                "decisions", "correspondences", "representations", "column_reviews")]
        return schema
    alternatives = []
    for kind, required in (("records", ["records"]), ("composition", ["components", "template"]), ("generator", ["generator"])):
        branch = deepcopy(vocabulary)
        branch["properties"]["kind"] = {"enum": [kind]}
        branch["required"] = list(dict.fromkeys(branch["required"] + ["kind"] + required))
        if kind == "records":
            branch["properties"]["records"]["minItems"] = 1
            branch["properties"]["generator"] = {"type": "null"}
        elif kind == "composition":
            branch["properties"]["components"]["minProperties"] = 1
            branch["properties"]["components"]["additionalProperties"]["minItems"] = 1
            branch["properties"]["template"] = {"type": "string", "minLength": 1}
            branch["properties"]["generator"] = {"type": "null"}
        else:
            branch["properties"]["generator"] = json_schema(VocabularyGenerator)
            branch["properties"]["generator"]["properties"]["capacity"]["minimum"] = 1
            branch["properties"]["generator"]["properties"]["capacity"]["maximum"] = 10**9
            branch["properties"]["generator"]["properties"]["steps"]["minItems"] = 1
            branch["properties"]["generator"]["properties"]["steps"]["items"]["properties"]["outputs"]["minProperties"] = 1
        if kind != "records":
            branch["properties"]["records"]["maxItems"] = 0
        if kind != "composition":
            branch["properties"]["components"]["maxProperties"] = 0
            branch["properties"]["template"] = {"type": "null"}
            branch["properties"]["suffix_capacity"] = {"enum": [1]}
        if kind == "composition":
            branch["properties"]["dependencies"]["maxProperties"] = 0
        alternatives.append(branch)
    schema["properties"]["resources"]["items"] = {"anyOf": [semantic, *alternatives]}
    schema["required"] = list(schema["properties"])
    return schema
