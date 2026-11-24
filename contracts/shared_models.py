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
    kind: Literal["identity", "mapping", "case", "unit", "method"] = "identity"
    mapping: dict[str, str] = field(default_factory=dict)
    case: Literal["upper", "lower", "title"] | None = None
    include_identity: bool = False
    scope: Literal["column", "row"] = "column"
    output_unit: str | None = None
    scale: int = 2
    rounding: Literal["half_even", "half_up"] = "half_even"
    method_id: str | None = None
    method_version: str = "1"
    parameters: dict[str, Any] = field(default_factory=dict)
    case_options: list[Literal["upper", "lower", "title"]] = field(default_factory=list)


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
    value_domains: dict[str, dict[str, Any]] = field(default_factory=dict)


def value_domain_schema(dtype):
    """Canonical value constraints, independent of the selection law."""
    if dtype == "string":
        properties = {
            "enum": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True},
            "min_length": {"type": "integer", "minimum": 0},
            "max_length": {"type": "integer", "minimum": 0},
            "regex": {"type": "string", "maxLength": 256},
        }
    elif dtype == "boolean":
        properties = {"enum": {"type": "array", "items": {"type": "boolean"},
                               "minItems": 1, "uniqueItems": True}}
    else:
        bound = {"type": {"integer": "integer", "decimal": "number"}.get(dtype, "string")}
        if dtype in ("date", "datetime"):
            bound["format"] = "date" if dtype == "date" else "date-time"
        properties = {"min": bound, "max": bound}
        if dtype in ("integer", "decimal"):
            properties["unit"] = {"type": "string", "minLength": 1}
    return {"type": "object", "properties": properties, "minProperties": 1, "additionalProperties": False}


def representation_methods(registry):
    """Reviewed same-type scalar methods available for an occurrence view."""
    return [method.spec for method in registry.data.methods
            if method.state == "accepted" and not method.spec.resources
            and len(method.spec.inputs) == 1 and "value" in method.spec.inputs
            and method.spec.inputs == method.spec.outputs]


def representation_schema(dtype, methods):
    def branch(kind, required=None, **properties):
        return {"type": "object", "additionalProperties": False, "required": ["kind", *(required or [])],
                "properties": {"kind": {"const": kind}, "scope": {"enum": ["column", "row"]},
                               "include_identity": {"type": "boolean"}, **properties}}

    choices = [branch("identity")]
    if dtype == "string":
        case_method = next((method for method in methods if (method.id, method.version) == ("render_case", "1")), None)
        if case_method:
            styles = case_method.parameter_schema["properties"]["case"]
            choices.extend([
                branch("case", ["case"], case=styles),
                branch("case", ["case_options"], scope={"const": "column"}, case_options={
                    "type": "array", "items": styles, "minItems": 1, "uniqueItems": True}),
            ])
        choices.append(branch("mapping", ["mapping"], mapping={"type": "object", "minProperties": 1,
                                                               "additionalProperties": {"type": "string"}}))
    if dtype in ("integer", "decimal"):
        from .unit_rules import ALIASES, UNITS
        choices.append(branch("unit", ["output_unit"],
            output_unit={"enum": sorted(set(UNITS) | set(ALIASES))},
            scope={"const": "column"}, scale={"type": "integer", "minimum": 0, "maximum": 8},
            rounding={"enum": ["half_even", "half_up"]}))
    for method in methods:
        if method.outputs != {"value": dtype}:
            continue
        required = ["method_id", "method_version"]
        if method.parameter_schema.get("required"):
            required.append("parameters")
        choices.append(branch("method", required, method_id={"const": method.id},
                              method_version={"const": method.version}, parameters=method.parameter_schema))
    return {"oneOf": choices}


def _decision_format_schema(*, registry=None, bundle=None, relation_paths=None):
    """Require executable fields for the operation the model chooses."""
    from copy import deepcopy
    from .models import Expression, MethodSpec
    original = json_schema(SemanticDecision)
    other = deepcopy(original)
    other["properties"]["kind"]["enum"] = [kind for kind in other["properties"]["kind"]["enum"]
                                          if kind not in ("formula", "aggregate")]
    formula = deepcopy(original)
    formula["properties"]["kind"] = {"enum": ["formula"]}
    formula["properties"]["sources"]["minItems"] = 1
    formula["properties"]["expression"] = json_schema(Expression)
    formula["required"] += ["sources", "expression"]
    numerical = {"scale": {"type": "integer", "minimum": 0, "maximum": 8},
                 "rounding": {"enum": ["half_even", "half_up"]}}
    formula["properties"]["parameters"] = {"type": "object", "properties": numerical, "additionalProperties": False}
    aggregate = deepcopy(original)
    aggregate["properties"]["kind"] = {"enum": ["aggregate"]}
    aggregate["properties"]["sources"].update(minItems=1, maxItems=1)
    aggregate["properties"]["parameters"] = {"type": "object", "properties": {
        "function": {"enum": ["sum", "count", "min", "max", "mean"]}, **numerical},
        "required": ["function"], "additionalProperties": False}
    aggregate["required"] += ["sources", "parameters"]
    path, direct = deepcopy(aggregate), deepcopy(aggregate)
    path["properties"]["group_path"].update(minItems=1,
        description="Ordered FK column handles from the source row to the output row.")
    path["properties"]["group_ref"] = {"type": "null"}
    path["required"].append("group_path")
    direct["properties"]["group_ref"] = {"type": "string", "minLength": 1,
        "description": "Supplied FK column handle for a direct grouping relationship."}
    direct["properties"]["group_path"]["maxItems"] = 0
    direct["required"].append("group_ref")
    alternatives = [other, formula, path, direct]
    if bundle is not None and registry is not None:
        from .vocabulary_preparation import suggestion_catalog
        from .semantic import semantic_constraint_schema
        attrs = {t.name + "." + c.name: (t, c) for t in bundle.tables for c in t.columns}
        targets = [h for h, (_, c) in attrs.items() if not c.primary_key and not c.foreign_table]
        writable = [h for h in targets if not attrs[h][1].entity_path]
        numeric = [h for h in writable if attrs[h][1].dtype in ("integer", "decimal")]
        metadata = {"target", "kind", "rationale", "constraints", "pattern", "evidence_ids",
            "provenance_class", "confidence", "null_rate", "unique", "canonical_unit", "rendering",
            "uncertainty", "alternatives", "missing_evidence"}
        from dataclasses import asdict
        defaults = asdict(SemanticDecision("", "independent", ""))

        def fields(branch, extra):
            # Describe only fields interpreted for this operation; unrelated
            # method/aggregate fields need not inflate every grammar branch.
            branch["properties"] = {k: v if k in metadata | extra else {"const": defaults[k]}
                                    for k, v in branch["properties"].items()}
            return branch

        other["properties"]["kind"]["enum"] = [k for k in other["properties"]["kind"]["enum"]
                                                   if k not in ("independent", "method", "representation")]
        for branch in alternatives:
            branch["properties"]["target"] = {"enum": targets}
            branch["properties"]["constraints"] = semantic_constraint_schema()
        formula["properties"]["target"] = {"enum": numeric}
        fields(formula, {"sources", "expression", "parameters"})
        alternatives = [other] + ([formula] if numeric else [])
        # Expose the same accepted method signatures the compiler executes. The
        # model still chooses the method and its values; no label-based defaults.
        for method in suggestion_catalog(registry)["generators"]:
            if len(method["outputs"]) != 1 or method["id"] == "entity_identifier":
                continue
            dtype = next(iter(method["outputs"].values()))
            compatible = [h for h in writable if attrs[h][1].dtype == dtype]
            if not compatible:
                continue
            branch = deepcopy(original)
            p = branch["properties"]
            p["kind"] = {"enum": ["method" if method["inputs"] else "independent"]}
            p["target"] = {"enum": compatible}
            p["method_id"] = {"enum": [method["id"]]}
            p["method_version"] = {"enum": [method["version"]]}
            p["parameters"] = deepcopy(method["parameter_schema"])
            p["constraints"] = semantic_constraint_schema()
            p["sources"].update(minItems=len(method["inputs"]), maxItems=len(method["inputs"]))
            p["new_method"] = {"type": "null"}
            branch["required"] += ["method_id", "parameters"]
            if method["version"] != "1":
                branch["required"].append("method_version")
            if method["inputs"]:
                branch["required"].append("sources")
            if not method.get("profile_hints"):
                branch["required"] += ["family", "parameter_bindings"]
            alternatives.append(fields(branch, {"method_id", "method_version", "parameters", "sources",
                                                "family", "parameter_bindings", "capacity"}))
        for kind in (("independent", "method") if writable else ()):
            branch = deepcopy(original)
            branch["properties"].update(kind={"enum": [kind]}, target={"enum": writable},
                method_id={"enum": ["NEW"]}, family={"type": "string", "minLength": 1},
                new_method=json_schema(MethodSpec))
            branch["required"] += ["method_id", "new_method", "parameters", "family"]
            if kind == "method":
                branch["properties"]["sources"]["minItems"] = 1
                branch["required"].append("sources")
            alternatives.append(fields(branch, {"method_id", "method_version", "new_method", "parameters",
                "sources", "family", "parameter_bindings", "capacity"}))
        # Tie the entire route to its input/output tables. A valid suffix of a
        # route must not be accepted for an input from a different table.
        for route in (relation_paths or {}).values():
            if route.get("reverse_fk_handles"):
                continue
            output = [h for h in numeric if attrs[h][0].name == route["to_table"]]
            if not output:
                continue
            for numeric_source in (True, False):
                inputs = [h for h, (t, c) in attrs.items() if t.name == route["from_table"]
                          and (c.dtype in ("integer", "decimal")) == numeric_source]
                if not inputs:
                    continue
                branch = deepcopy(path)
                p = branch["properties"]
                p["target"] = {"enum": output}
                p["group_path"] = {"enum": [route["fk_handles"]]}
                p["sources"]["items"]["properties"]["attribute_ref"] = {"enum": inputs}
                p["sources"]["items"]["properties"]["relation_ref"] = {"type": "null"}
                if not numeric_source:
                    p["parameters"]["properties"]["function"] = {"enum": ["count"]}
                fields(branch, {"sources", "parameters", "group_path", "group_ref", "aggregate_filter"})
                alternatives.append(branch)
                if len(route["fk_handles"]) == 1:
                    single = deepcopy(branch)
                    single["properties"]["group_path"] = {"type": "array", "maxItems": 0}
                    single["properties"]["group_ref"] = {"enum": route["fk_handles"]}
                    single["required"] = [n for n in single["required"] if n != "group_path"] + ["group_ref"]
                    alternatives.append(single)
    return {"anyOf": alternatives}


def shared_plan_schema(*, semantic_only=False, registry=None, version="4", bundle=None, relation_paths=None):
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
            schema["properties"]["value_domains"]["maxProperties"] = 0
        else:
            schema["properties"]["decisions"]["items"] = _decision_format_schema(
                registry=registry, bundle=bundle, relation_paths=relation_paths)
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
        schema["required"] = [name for name in schema["properties"] if name != "value_domains"]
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
    schema["required"] = [name for name in schema["properties"] if name != "value_domains"]
    return schema
