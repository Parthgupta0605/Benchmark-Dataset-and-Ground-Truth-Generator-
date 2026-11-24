"""Compile the model's semantic choices into the versioned shared contract."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import math

import networkx as nx

from .dataset_intent import HumanReviewRequired, canonical_reuse_targets
from .models import to_json
from .shared_models import representation_methods, representation_schema, shared_plan_schema, value_domain_schema


INTENT_VERSION = "13"
INTENT_PROMPT = """Use the ontology and schema as evidence. Return JSON with columns, preferred_rules,
resources, relationships and unresolved. Describe three separate parts of generation:
1. Value domain: use value_domains[target] for justified constraints on canonical
   values: min/max for numbers, dates or timestamps, enum for finite strings or
   booleans, and string length/pattern where relevant. unit declares a numeric
   canonical unit. Use resources for reusable domains with categorical seeds,
   valid tuples or typed generators. Bounds on numbers and dates need no vocabulary.
2. Value rule: in columns give every model_selects target an independent backup
   with an accepted method_id and parameters. In preferred_rules[target] give
   up to two executable dependency or resource sampling candidates. In relationships
   propose keyed_reuse or controlled value_overlap where justified. Exact dependencies
   take priority over independent selection. Keys and inherited values remain planner-owned.
3. Representation: choose a supported view of the already assigned value
   independently from the decision to share that value. Use representations[target]
   and the representation_catalog. When the evidence supports a semantic relationship,
   prefer a listed perturbation if it adds useful visible variation while preserving
   canonical alignment. Omit the view when canonical display is appropriate.

Review the full schema before choosing independent generators. For each writable
column, look for facts owned by the same entity, determinants and mappings, weaker
associations, arithmetic inputs, related rows, time ordering, and differing units.
The supplied ontology, schema and evidence define the world for this synthetic run.
Use only modeled entities, fields, relationships and constraints as factors in a law.
When synthetic assumptions are allowed, use the simplest rule supported by the
column descriptions and supplied paths, and state the assumption in rationale.
Give the dependency actual input handles and an executable preferred rule. Use
unresolved for a concrete conflict, missing required modeled input or path, or an
unsupported operation. Give the affected handles and reason. Keep source facts and
synthetic assumptions distinct.

Distinguish column references from vocabulary fields:
* To sample a resource field, use kind=vocabulary with separate resource_id and
  field. Reference a resource declared in resources or supplied in existing_resources.
  A vocabulary field belongs in those two fields; attribute_ref is reserved for
  handles listed in attribute_handles.
* To reuse a value already generated for another column, use kind=copy with one
  singular source object. Choose source.attribute_ref from attribute_handles.
  The source must differ from the target and have a compatible type and unit.
  Use relation_paths from output to source, including a proven reverse step.
  Supply source.relation_ref when multiple paths fit. Omit role for a copy.

Format examples only. Replace these handles with values from the supplied task:
{"kind":"vocabulary","resource_id":"domain_id","field":"value","rationale":"Sample the declared resource field."}
{"kind":"copy","source":{"attribute_ref":"Owner.label","relation_ref":"supplied_path"},"rationale":"Reuse the linked column value."}

Choose a rule based on how each canonical value is obtained:
* For vocabulary resources, declare id, typed fields, domain, estimated_size
  and rationale for new resources.
  Reuse one resource across occurrences of the same domain.
  For finite categories, supply example values as records or a categorical generator.
  For an open composable domain, use compose_tokens with component lists and a
  template under generators. Use a numeric resource only when its values need
  to be shared. Declare its unit if it represents a physical quantity.
  For related categories sampled together, supply valid tuples in examples and
  assign their fields to the columns in the same role. Identical weights on
  those column laws weight the joint records. Set examples_complete only if
  examples is exhaustive. Use resource dependencies for fixed field-to-field laws.
  Put actual determinant column handles in a vocabulary rule's optional sources
  when those columns fix the sampled value. With supplied tuples, declare the
  resource's determinant fields in dependencies so the planner can look up the
  exact value. For a source generated outside that resource, sources[].role can
  name the resource field it corresponds to. A top-level role on a lookup must
  match the source vocabulary bindings. Use weighted tuples for weaker associations.
* mapping uses one source and parameters.mapping for a complete string lookup.
* dependent_date uses one date source and parameters.start, end, min_days and
  max_days where needed to express a justified absolute window or relative lag.
* formula computes one value from scalar inputs. Use add, subtract, multiply or divide
  and supply the actual operands in expression.args. Include every referenced column
  in sources. For scalar cross-table inputs use relation_paths from output to input
  and select relation_ref if multiple paths fit. If conversion is only the visible
  view of the same canonical measurement, put it in representations. A formula
  is for a value that must itself be computed before downstream rules use it.
* aggregate summarizes multiple source rows. Put sum, count, min, max or mean in
  parameters.function and name one input column in sources. group_path lists FK column
  handles in order from source to output. Choose it if more than one route fits.
  State the row or time scope and use aggregate_filter when the scope requires it.
  When the supplied scenario gives no narrower scope, use the linked rows in the
  generated cohort and state that assumption.
* independent is the backup in columns. Use method_id and parameters from
  generator_catalog to generate the column on its own if no preferred rule applies.

Format examples only. Choose handles and parameters from the supplied task:
{"value_domains":{"Entry.count":{"min":0,"max":10}},"representations":{"Entry.label":{"kind":"case","case":"title"}}}
{"kind":"case","case_options":["lower","upper"]}
{"columns":{"Entry.result":{"kind":"independent","method_id":"sample_integer","parameters":{"min":0,"max":100},"rationale":"Backup range."}},"preferred_rules":{"Entry.result":[{"kind":"formula","rationale":"Multiply scalar inputs.","sources":[{"attribute_ref":"Entry.x"},{"attribute_ref":"Entry.y"}],"expression":{"op":"multiply","args":[{"column":"Entry.x"},{"column":"Entry.y"}]}}]}}
{"kind":"aggregate","rationale":"Sum all input rows linked to this output.","sources":[{"attribute_ref":"Entry.amount"}],"parameters":{"function":"sum"},"group_path":["Entry.owner","Owner.summary"]}

Review reusable domains and cross-table relationships. For keyed_reuse, give the value
handles in source and target, the actual local determinants in source_key and target_key,
and the canonical field as vocabulary={"resource_id":"domain","field":"value"}.
Set key_coverage only when the scenario requires a subset or identical key sets.
For independent populations sharing a domain, the relationship_catalog offers
controlled value_overlap. Jaccard is the size of the intersection divided by the
size of the union of distinct canonical values. Supply source, target, the shared
vocabulary field, metric, target_overlap and tolerance feasible for the domain and
row counts. The planner computes distinct support sizes. Give each relationship a rationale.
Where a column genuinely samples a reusable domain on its own, give it an explicit
vocabulary preferred rule so it remains usable independently of any relationship.
Keyed reuse shares one canonical value for each aligned key. For a semantic
relationship, establish correspondence from evidence and supplied paths first.
A case view applies to a string occurrence. Use case for one style, or case_options
for approved alternatives from which the planner selects one per column using the run
seed. include_identity also allows the original spelling. Case normalization is a
visible value predicate; identity follows the declared key alignment.
A unit view uses compatible physical dimensions and explicit canonical and output
units. Specify scale and rounding where precision matters. A mapping view uses a
complete string lookup. A method view uses method_id, method_version and the declared
parameters. Record uncertain matches as correspondences. Require a declared key
alignment for identity and an executable rule for a fixed value dependency.

Check that every writable target has an independent backup and every new resource has
at least one assignment. Check that every resource_id and field used in a preferred
rule or relationship resolves to a declared resource field. Put unresolved requirements
in unresolved. For missing domain
parameters, use allowed synthetic assumptions and state them in rationale. Return JSON only."""


def unique_json_object(pairs):
    """Reject duplicate column keys before the JSON decoder discards them."""
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate key in model intent: " + name)
        result[name] = value
    return result


def capability_catalog(registry, schema):
    """Describe the available operations alongside the data sent to the model."""
    from .unit_rules import UNITS

    methods = representation_methods(registry)
    representation = {
        "units": {symbol: details[0] for symbol, details in UNITS.items()},
        "methods": [{"method_id": method.id, "method_version": method.version,
                     "dtype": method.outputs["value"], "purpose": method.purpose,
                     "parameters": method.parameter_schema} for method in methods],
        "operations": {
            "identity": {"effect": "preserve the canonical value"},
            "mapping": {"dtype": "string", "scopes": ["column", "row"],
                        "requires": ["complete mapping"], "predicate": "declared_value_normalization"},
            "unit": {"dtypes": ["integer", "decimal"], "scopes": ["column"],
                     "requires": ["registered canonical and output units of the same dimension"],
                     "parameters": ["output_unit", "scale", "rounding"],
                     "integer_output": "requires integral converted values",
                     "predicate": "affine_tolerance"},
        },
    }
    if any((method.id, method.version) == ("render_case", "1") for method in methods):
        representation["operations"]["case"] = {
            "method_id": "render_case", "method_version": "1", "dtype": "string",
            "scopes": ["column", "row"], "case_options_scope": "column",
            "predicate": "declared_case_normalization",
        }
    overlap = next(branch for branch in schema["properties"]["relationships"]["items"]["oneOf"]
                   if branch["properties"]["kind"]["enum"] == ["value_overlap"])["properties"]
    relationships = {"value_overlap": {
        "requires": ["independent populations", "same canonical vocabulary field", "finite distinct support"],
        "parameters": {name: overlap[name] for name in ("metric", "target_overlap", "tolerance")},
        "measurement": "distinct canonical values",
    }}
    return {"representation_catalog": representation, "relationship_catalog": relationships}


def intent_schema(registry, bundle, relation_paths):
    """Expose semantic fields and accepted method signatures without runtime wiring."""
    from .expressions import numeric_expression_schema
    from .models import json_schema
    from .semantic_models import SourceRef

    schema = shared_plan_schema(semantic_only=True, registry=registry, bundle=bundle, relation_paths=relation_paths)
    props = schema["properties"]
    for name in ("version", "column_reviews", "value_domains"):
        del props[name]
    # The other sections may be empty or absent when the dataset does not need them.
    schema["required"] = ["resources", "columns", "relationships", "unresolved"]
    resource = props["resources"]["items"]
    for name in ("version", "evidence", "kind", "field_intents"):
        del resource["properties"][name]
    resource["properties"]["id"] = {"type": "string", "minLength": 1, "description": "Local vocabulary name."}
    resource["properties"]["rationale"] = {"type": "string", "minLength": 1}
    resource["properties"]["fields"] = {"type": "object", "minProperties": 1,
        "additionalProperties": {"enum": ["string", "integer", "decimal"]}}
    choices = resource["properties"]["generators"]["additionalProperties"]["anyOf"]
    resource["properties"]["generators"]["additionalProperties"]["anyOf"] = [
        branch for branch in choices if branch["properties"]["method_id"]["enum"][0] in
        ("sample_categorical", "formatted_identifier", "compose_tokens", "sample_decimal", "sample_integer")]
    resource["properties"]["examples_complete"]["description"] = "True only if examples lists all joint records."
    resource["required"] = ["id", "fields", "rationale"]
    assignment = props.pop("assignments")["items"]
    for name in ("anchor", "group"):
        del assignment["properties"][name]
    assignment["required"] = [name for name in assignment["required"] if name not in ("anchor", "resource_version")]
    assignment["properties"]["resource_version"] = {"type": "string", "minLength": 1,
        "description": "Only for selecting an existing resource version."}
    assignment["properties"]["role"] = {"type": "string", "minLength": 1,
        "description": "Semantic entity role when a row uses this vocabulary more than once."}
    assignment["properties"]["kind"] = {"enum": ["vocabulary"]}
    assignment["properties"]["sources"] = {"type": "array", "minItems": 1, "items": json_schema(SourceRef),
        "description": "Functional dependency. These determinant values fix the selected category."}
    del assignment["properties"]["target"]
    assignment["required"] = [name for name in assignment["required"] if name != "target"] + ["kind"]
    binding = {"type": "object", "additionalProperties": False, "required": ["resource_id", "field"],
               "properties": {name: assignment["properties"][name]
                              for name in ("resource_id", "resource_version", "field")}}
    for relationship in props["relationships"]["items"]["oneOf"]:
        relation = relationship["properties"]
        for name in ("id", "evidence", "source_distinct", "target_distinct"):
            del relation[name]
        relationship["required"] = [name for name in relationship["required"] if name in relation]
        relation["vocabulary"] = binding
        relationship["description"] = (
            "Controlled overlap for independent populations. Bind both endpoints with vocabulary "
            "or assign them separately to the same field." if relation["kind"]["enum"] == ["value_overlap"]
            else "The same canonical value for aligned entity keys.")
    decisions = props.pop("decisions")["items"]["anyOf"]
    attrs = {t.name + "." + c.name: (t.name, c) for t in bundle.tables for c in t.columns}
    slots = {h: c for h, (_, c) in attrs.items()
             if not c.primary_key and not c.foreign_table and not c.entity_path}
    view_slots = {h: c for h, (_, c) in attrs.items() if not c.primary_key and not c.foreign_table}
    methods = representation_methods(registry)
    for name, columns, interface in (
        ("value_domains", slots, value_domain_schema),
        ("representations", view_slots, lambda dtype: representation_schema(dtype, methods)),
    ):
        definitions = {c.dtype: f"{name}_{c.dtype}" for c in columns.values()}
        schema.setdefault("$defs", {}).update({ref: interface(dtype) for dtype, ref in definitions.items()})
        props[name] = {"type": "object", "additionalProperties": False,
            "properties": {handle: {"$ref": "#/$defs/" + definitions[column.dtype]}
                           for handle, column in columns.items()}}
    numeric = [h for h, (_, c) in attrs.items() if c.dtype in ("integer", "decimal")]
    expression, expression_defs = numeric_expression_schema(numeric)
    routes_by_owner = defaultdict(set)
    grouping_routes = defaultdict(list)
    for route in relation_paths.values():
        start, end = route["from_table"], route["to_table"]
        routes_by_owner[start].add(end)
        if not route.get("reverse_fk_handles"):
            grouping_routes[start, end].append(route)
    branches_by_target = {target: [] for target in slots}
    for decision in decisions:
        dprops = decision["properties"]
        candidates = dprops.pop("target").get("enum", slots)
        decision["required"].remove("target")
        kinds = dprops["kind"]["enum"]
        if kinds == ["formula"]:
            for name in ("group_path", "group_ref", "aggregate_filter"):
                dprops.pop(name, None)
            dprops["expression"] = expression
            schema.setdefault("$defs", {}).update(expression_defs)
            by_owner = {}
            for target in candidates:
                owner = attrs[target][0]
                if owner not in by_owner:
                    readable_tables = {owner} | routes_by_owner[owner]
                    readable = [h for h in numeric if attrs[h][0] in readable_tables]
                    branch = deepcopy(decision)
                    branch["properties"]["sources"]["items"]["properties"]["attribute_ref"] = {"enum": readable}
                    by_owner[owner] = branch
                branches_by_target[target].append(by_owner[owner])
        elif kinds == ["aggregate"]:
            # Only the ordered path belongs in this interface. The planner can
            # provide it when exactly one declared route fits this table pair.
            if "group_ref" in decision["required"]:
                continue
            for name in ("group_ref", "expression"):
                dprops.pop(name, None)
            source_refs = dprops["sources"]["items"]["properties"]["attribute_ref"]["enum"]
            if len(grouping_routes[attrs[source_refs[0]][0], attrs[candidates[0]][0]]) == 1:
                decision["required"].remove("group_path")
            for target in candidates:
                branches_by_target[target].append(decision)
        elif len(kinds) > 1:
            # The previous catch-all let Qwen describe strings/numerics as
            # conditional dates and let structural targets slip into decisions.
            kinds = ("dependent_date", "mapping")
            for kind, dtype in zip(kinds, ("date", "string")):
                narrowed = deepcopy(decision)
                narrowed["properties"]["kind"] = {"enum": [kind]}
                narrowed["properties"]["sources"]["minItems"] = 1
                narrowed["properties"]["sources"]["maxItems"] = 1
                narrowed["required"] += ["sources", "parameters"]
                for target in candidates:
                    if target in slots and slots[target].dtype == dtype:
                        branches_by_target[target].append(narrowed)
        else:
            for target in candidates:
                if target in slots:
                    branches_by_target[target].append(decision)
    copy = {"type": "object", "additionalProperties": False, "properties": {
        "kind": {"enum": ["copy"]}, "rationale": {"type": "string", "minLength": 1},
        "source": json_schema(SourceRef)}, "required": ["kind", "rationale", "source"]}
    copy["properties"]["source"]["properties"]["role"] = {"type": "null"}
    for target, column in slots.items():
        branches_by_target[target].append(copy)
        if column.dtype in ("string", "integer", "decimal"):
            branches_by_target[target].append(assignment)
    props["columns"] = {"type": "object", "additionalProperties": False,
        "properties": {h: {"anyOf": branches} for h, branches in branches_by_target.items()},
        "description": "One independent backup generator per writable column when using preferred_rules."}
    props["preferred_rules"] = {"type": "object", "additionalProperties": False,
        "properties": {h: {"type": "array", "minItems": 1, "maxItems": 2,
                           "items": {"anyOf": [branch for branch in branches
                                               if branch["properties"]["kind"]["enum"] != ["independent"]]}}
                       for h, branches in branches_by_target.items()},
        "description": "Ranked executable dependency or vocabulary candidates keyed by writable target."}
    # A model reporting a genuine unresolved conflict may leave laws missing.
    return schema


def _overlap_sizes(left, right, capacity, metric, target, tolerance, *,
                   minimum_left=1, minimum_right=1):
    """Find feasible distinct counts using bounded support, not population rows."""
    from .shared_planning import overlap_count
    left, right = min(left, capacity), min(right, capacity)
    if minimum_left > left or minimum_right > right:
        raise ValueError("Vocabulary cannot support the required unique row counts for overlap")
    if metric not in ("jaccard", "source_containment", "target_containment"):
        raise ValueError("Unknown overlap metric: " + str(metric))
    if any(type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= 1 for x in (target, tolerance)):
        raise ValueError("Overlap target and tolerance must be probabilities")

    def nearest(ideal, low, high):
        if low <= high:
            yield from sorted({min(high, max(low, n)) for n in (math.floor(ideal), math.ceil(ideal))},
                              key=lambda n: (abs(n - ideal), n))

    def feasible(a, b):
        try:
            shared = overlap_count(a, b, metric, target, tolerance)
        except ValueError:
            return False
        return a + b - shared <= capacity

    if metric == "jaccard":
        for total in range(left + right, minimum_left + minimum_right - 1, -1):
            lo, hi = max(minimum_left, total - right), min(left, total - minimum_right)
            if lo > hi:
                continue
            a = min(hi, max(lo, total // 2))
            for shared in nearest(target * total / (1 + target), max(0, total - capacity), min(a, total - a)):
                first = min(hi, max(lo, shared, total // 2))
                if feasible(first, total - first):
                    return first, total - first
    else:
        reverse = metric == "target_containment"
        denominators, other = (right, left) if reverse else (left, right)
        min_denominator, min_other = (minimum_right, minimum_left) if reverse else (minimum_left, minimum_right)
        for side in range(denominators, min_denominator - 1, -1):
            for shared in nearest(target * side, max(0, side + min_other - capacity), min(side, other)):
                peer = min(other, capacity - side + shared)
                pair = (peer, side) if reverse else (side, peer)
                if feasible(*pair):
                    return pair
    raise ValueError("Overlap target is infeasible for the row counts and available vocabulary")


def _copy_matches_keyed_reuse(law, endpoint, relation, attrs, relation_paths):
    if law["kind"] != "copy" or relation["kind"] != "keyed_reuse":
        return False
    side, peer = (("source", "target") if endpoint == relation["source"] else ("target", "source"))
    source, peer_value = law["source"], relation[peer]
    key, peer_key = relation.get(side + "_key"), relation.get(peer + "_key")
    if source["attribute_ref"] != peer_value or key not in attrs or peer_key not in attrs:
        return False
    table, peer_table = attrs[endpoint][0], attrs[peer_value][0]
    if table.id == peer_table.id:
        return key == peer_key and source.get("relation_ref") is None
    fk, pk = attrs[key][1], attrs[peer_key][1]
    if fk.foreign_table != peer_table.id or fk.foreign_column != pk.id or not pk.primary_key:
        return False
    routes = [ref for ref, route in relation_paths.items()
              if route["from_table"] == table.name and route["to_table"] == peer_table.name
              and (source.get("relation_ref") is None or source["relation_ref"] == ref)]
    return len(routes) == 1 and relation_paths[routes[0]]["fk_handles"] == [key]


def _bind_relationships(relationships, laws, attrs, relation_paths):
    """Bind domain sampling without replacing an independently meaningful value rule."""
    for relation in relationships:
        endpoints = (relation["source"], relation["target"])
        for endpoint in endpoints:
            if endpoint not in attrs:
                raise ValueError("Unknown relationship endpoint: " + endpoint)
            column = attrs[endpoint][1]
            if column.primary_key or column.foreign_table or column.entity_path:
                raise ValueError("Relationship cannot override structural ownership: " + endpoint)
        binding = relation.pop("vocabulary", None)
        if binding is None:
            for endpoint, peer in (endpoints, endpoints[::-1]):
                law, anchor = laws.get(endpoint), laws.get(peer)
                if (law and anchor and anchor["kind"] == "vocabulary" and not anchor.get("sources")
                        and _copy_matches_keyed_reuse(law, endpoint, relation, attrs, relation_paths)):
                    binding = {key: anchor[key] for key in ("resource_id", "field", "resource_version") if key in anchor}
                    break
        if binding is None:
            continue
        for endpoint in endpoints:
            law = laws.get(endpoint)
            if law is None or law["kind"] == "independent":
                laws[endpoint] = {"kind": "vocabulary", **binding, "rationale": relation["rationale"]}
            elif _copy_matches_keyed_reuse(law, endpoint, relation, attrs, relation_paths):
                laws[endpoint] = {"kind": "vocabulary", **binding,
                    "rationale": "Key-aligned copy of " + law["source"]["attribute_ref"] + ": " + law["rationale"]}
            elif (law["kind"] != "vocabulary" or law.get("sources")
                  or any(law.get(key, value) != value for key, value in binding.items())):
                raise ValueError("Relationship vocabulary conflicts with the column law: " + endpoint)
            elif "resource_version" in binding:
                law.setdefault("resource_version", binding["resource_version"])


def _bind_determinant_fields(item, sources, determinants, fields, bindings, attrs):
    """Map schema-column inputs to the vocabulary's typed determinant tuple."""
    target = item["target"]
    if ((determinants and len(sources) != len(determinants))
            or len({s["attribute_ref"] for s in sources}) != len(sources)):
        raise ValueError("Sources must match the declared determinant fields: " + target)
    matched, unbound = {}, []
    for source in sources:
        handle = source["attribute_ref"]
        binding = bindings.get(handle)
        same_resource = binding and all(binding[k] == item[k] for k in ("resource_id", "resource_version"))
        role = item.get("role")
        if role and not (same_resource and binding.get("role") == role
                         and binding.get("weights", []) == item.get("weights", [])
                         and source.get("relation_ref") is None):
            raise ValueError("Determinant and output need compatible vocabulary bindings for role " + role + ": " + target)
        hint = source.get("role")
        if same_resource and hint is not None and hint != binding["field"]:
            raise ValueError("Source field disagrees with its vocabulary binding: " + handle)
        field = binding["field"] if same_resource else hint
        if field is None:
            unbound.append(source)
        elif ((determinants and field not in determinants) or field == item["field"]
                or field in matched or fields.get(field) != attrs[handle][1].dtype):
            raise ValueError("Incompatible or repeated determinant field " + field + ": " + target)
        else:
            matched[field] = source
    if not determinants:
        if unbound and matched:
            raise ValueError("Bind every determinant source to a vocabulary field: " + target)
        return sorted(matched.items())
    for source in unbound:
        dtype = attrs[source["attribute_ref"]][1].dtype
        choices = [field for field in determinants if field not in matched and fields.get(field) == dtype]
        if len(choices) != 1:
            raise ValueError("Name the determinant field in sources[].role for " + source["attribute_ref"])
        matched[choices[0]] = source
    return sorted(matched.items())


def compile_intent(bundle, raw, registry, hints, policy, relation_paths, *, schema=None):
    """Give model choices deterministic identities and executable coverage."""
    from jsonschema import Draft202012Validator
    from .expressions import expression_columns, normalize_expression
    from .shared_planning import handles
    from .vocabularies import capacity, distinct_field_count
    from .vocabulary_preparation import _rows

    error = next(Draft202012Validator(schema or intent_schema(registry, bundle, relation_paths)).iter_errors(raw), None)
    if error:
        path = list(error.absolute_path)
        if len(path) == 2 and path[0] == "columns" and isinstance(error.instance, dict) and error.instance.get("kind") == "formula":
            expression = error.instance.get("expression")
            if isinstance(expression, dict) and expression.get("op") in ("aggregate", "sum", "count", "min", "max", "mean"):
                raise ValueError(f"Model intent {path[1]}: use kind=aggregate and parameters.function for a row summary")
            try:
                normalize_expression(expression)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Model intent {path[1]}: invalid scalar expression ({exc})") from exc
        details = error.context
        if details:
            # Report a concrete field diagnostic where branch schemas disagree.
            error = max(details, key=lambda item: len(item.absolute_path))
        raise ValueError(f"Model intent {error.json_path}: {error.message[:240]}")
    plan = deepcopy(raw)
    plan["version"] = "4"
    if plan["unresolved"]:
        raise HumanReviewRequired(plan["unresolved"])
    attrs = handles(bundle)
    laws = plan.pop("columns")
    _bind_relationships(plan["relationships"], laws, attrs, relation_paths)
    plan["assignments"], plan["decisions"] = [], []
    for target, law in laws.items():
        law["target"] = target
        if law["kind"] == "vocabulary":
            law.pop("kind")
            plan["assignments"].append(law)
        else:
            if law["kind"] == "copy":
                source = law.pop("source")
                if source["attribute_ref"] == target:
                    raise ValueError("Copy must read another column: " + target)
                law.update(kind="method", method_id="copy_" + attrs[target][1].dtype, sources=[source])
            plan["decisions"].append(law)
    row_counts = {table.id: _rows(table, hints) for table in bundle.tables}
    desired = min(10**9, max([1, *row_counts.values()]))

    from .unit_rules import normalize_unit
    field_methods = {"formatted_identifier": "identifier", "compose_tokens": "composition"}
    proposed, explicit, existing = {}, {}, defaultdict(list)
    for resource in registry.data.vocabularies:
        existing[resource.id].append(resource)
        explicit[resource.id, resource.version] = resource
    for resource in plan["resources"]:
        name = resource["id"]
        if not name.strip() or name in proposed:
            raise ValueError("New vocabulary names must be unique and nonempty: " + name)
        rationale = resource.pop("rationale")
        resource.setdefault("estimated_size", max(desired, len(resource.get("examples", []))))
        resource.setdefault("domain", "closed" if resource.get("examples_complete") else "open")
        resource["kind"] = "semantic"
        resource["evidence"] = {"origin": "llm_proposed", "source": "shared model intent", "rationale": rationale}
        units = resource.get("units", {})
        for field, unit in units.items():
            if resource["fields"].get(field) not in ("integer", "decimal"):
                raise ValueError(f"Vocabulary unit requires a numeric field: {name}.{field}")
            units[field] = normalize_unit(unit)
        resource["field_intents"] = {}
        for field, dtype in resource["fields"].items():
            method = resource.get("generators", {}).get(field, {}).get("method_id")
            if field in units or dtype == "decimal" or method in ("sample_decimal", "sample_integer"):
                resource["field_intents"][field] = "numeric"
            else:
                resource["field_intents"][field] = field_methods.get(method, "categorical")
        fingerprint = {"intent": resource, "bundle": bundle.ontology.content_hash, "population": hints,
                       "max_resource_items": policy.max_resource_items, "compiler": INTENT_VERSION}
        resource["version"] = "intent-" + sha256(to_json(fingerprint).encode()).hexdigest()[:16]
        proposed[name] = resource

    assignments = {}
    groups = defaultdict(list)
    decisions = {}

    def resolve_scalar_sources(target, sources):
        for source in sources:
            handle = source["attribute_ref"]
            if handle not in attrs:
                raise ValueError("Unknown source for " + target + ": " + handle)
            if source.get("relation_ref") is not None or attrs[target][0].id == attrs[handle][0].id:
                continue
            routes = [ref for ref, path in relation_paths.items() if path["from_table"] == attrs[target][0].name
                      and path["to_table"] == attrs[handle][0].name]
            if len(routes) != 1:
                raise HumanReviewRequired(["Select a declared scalar source path for " + target + " -> " + handle])
            source["relation_ref"] = routes[0]

    for item in plan["decisions"]:
        target = item["target"]
        if target in decisions:
            raise ValueError("Multiple decisions for " + target)
        decisions[target] = item
        if item["kind"] == "formula":
            refs = {source["attribute_ref"] for source in item["sources"]}
            if refs != set(expression_columns(normalize_expression(item["expression"]))):
                raise ValueError("Formula sources and expression operands disagree: " + target)
        if item["kind"] != "aggregate":
            resolve_scalar_sources(target, item.get("sources", []))
        if item["kind"] != "aggregate" or item.get("group_path") or item.get("group_ref"):
            continue
        source = item["sources"][0]["attribute_ref"]
        routes = [r["fk_handles"] for r in relation_paths.values()
                  if r["from_table"] == attrs[source][0].name and r["to_table"] == attrs[target][0].name
                  and not r.get("reverse_fk_handles")]
        if len(routes) != 1:
            raise HumanReviewRequired(["Select the grouping route for " + source + " -> " + target])
        item["group_path"] = routes[0]

    bindings = {}
    resources = {**explicit, **{(name, resource["version"]): resource for name, resource in proposed.items()}}
    for item in plan["assignments"]:
        target, name, field = item["target"], item["resource_id"], item["field"]
        if target in bindings or target in decisions:
            raise ValueError("Multiple generation laws for " + target)
        if target not in attrs:
            raise ValueError("Unknown assignment target: " + target)
        table, column = attrs[target]
        if column.primary_key or column.foreign_table or column.entity_path:
            raise ValueError("Assignment overrides a structural or inherited column: " + target)
        version = item.get("resource_version")
        if version is None and name in proposed:
            version = proposed[name]["version"]
        elif version is None and len(existing[name]) == 1:
            version = existing[name][0].version
        elif (name, version) not in explicit:
            raise ValueError("Use a declared vocabulary or select an existing version for " + target)
        resource = resources[name, version]
        fields = resource["fields"] if isinstance(resource, dict) else resource.fields
        if fields.get(field) != column.dtype:
            raise ValueError(f"Vocabulary field {name}.{field} is unknown or incompatible with {target}")
        item["resource_version"] = version
        bindings[target] = item

    for target, assignment in bindings.items():
        item = dict(assignment)
        name, version, field = item["resource_id"], item["resource_version"], item["field"]
        resource = resources[name, version]
        table, column = attrs[target]
        sources = item.pop("sources", None)
        if sources:
            resolve_scalar_sources(target, sources)
            metadata = resource if isinstance(resource, dict) else {
                "fields": resource.fields, "dependencies": resource.dependencies,
                "examples": resource.examples or resource.records, "units": resource.units,
            }
            determinants = metadata.get("dependencies", {}).get(field)
            parameters = {"resource_id": name, "resource_version": version, "field": field,
                          "group": "determinant:" + field, "weights": item.get("weights", [])}
            method_version = "1"
            binding = (_bind_determinant_fields(item, sources, determinants, metadata["fields"], bindings, attrs)
                       if determinants or (metadata.get("examples") and len(metadata["fields"]) > 1) else [])
            if binding:
                keys, sources = map(list, zip(*binding))
                parameters.update(key_fields=keys, group="determinant:" + to_json(keys))
                method_version = "2"
            elif item.get("role"):
                parameters["group"] = "determinant:" + to_json([item["role"], field])
            decision = {"target": target, "kind": "determinant_sample", "rationale": item["rationale"],
                        "sources": sources, "method_id": "sample_resource_" + column.dtype, "method_version": method_version,
                        "parameters": parameters, "canonical_unit": metadata.get("units", {}).get(field),
                        "unique": item.get("unique", False), "null_rate": item.get("null_rate", 0)}
            decisions[target] = decision
            plan["decisions"].append(decision)
            continue
        assignments[target] = item
        groups[table.id, name, version, item.pop("role", None), to_json(item.get("weights", []))].append(item)
    plan["assignments"] = list(assignments.values())

    overlaps = {}
    for rel in plan["relationships"]:
        rel["id"] = "rel_" + sha256(to_json([rel[k] for k in ("kind", "source", "target")]).encode()).hexdigest()[:20]
        if rel["kind"] == "value_overlap":
            pair = rel["source"], rel["target"]
            if pair in overlaps or pair[::-1] in overlaps:
                raise ValueError("Duplicate overlap declaration: " + " -> ".join(pair))
            overlaps[pair] = rel
    declared_overlaps = hints.get("required_value_overlaps", [])
    for requirement in declared_overlaps:
        if not isinstance(requirement, dict) or set(requirement) != {"source", "target", "metric", "target_overlap", "tolerance"}:
            raise ValueError("Invalid required value-overlap scenario")
        pair = requirement["source"], requirement["target"]
        rel = overlaps.get(pair) or overlaps.pop(pair[::-1], None)
        if rel is None:
            rel = {"id": "required_" + sha256(to_json(requirement).encode()).hexdigest()[:20],
                   "kind": "value_overlap", "rationale": "Explicit population overlap requirement"}
            plan["relationships"].append(rel)
        rel.update(requirement)
        rel["evidence"] = {"origin": "schema_explicit", "source": "population_hints.required_value_overlaps",
                           "rationale": "Preserve the supplied overlap target and tolerance"}
        overlaps[pair] = rel

    overlap_anchors = set()
    for (left, right), rel in overlaps.items():
        signature = lambda a: (a["resource_id"], a["resource_version"], a["field"])
        if left not in assignments or right not in assignments or signature(assignments[left]) != signature(assignments[right]):
            raise ValueError("Overlap endpoints must be assigned to the same vocabulary field: " + left + " -> " + right)
        name, version, field = signature(assignments[left])
        budget = min(policy.max_resource_items, 10000)
        resource = proposed.get(name)
        if resource and resource["version"] == version:
            examples = resource.get("examples", [])
            generator = resource.get("generators", {}).get(field, {})
            if resource.get("examples_complete") or (resource["domain"] == "closed" and not resource.get("generators")):
                budget = min(budget, len({to_json(row[field]) for row in examples if field in row}))
            elif generator.get("method_id") == "sample_categorical":
                p = generator["parameters"]
                budget = min(budget, len({to_json(v) for v, w in zip(p["values"], p["weights"]) if w > 0}))
            elif generator.get("method_id") == "formatted_identifier":
                p = generator["parameters"]
                budget = min(budget, len(p["alphabet"]) ** p["width"] - p["start"])
        else:
            resource = explicit[name, version]
            budget = min(budget, distinct_field_count(resource, resource.records, field) if resource.kind == "records" else capacity(resource))
        # A unique endpoint must have one distinct support value per row.
        counts = [row_counts[attrs[h][0].id] for h in (left, right)]
        minima = [count if assignments[h].get("unique") or any(f.predicate == "unique" and f.value is True
                   for f in attrs[h][1].facts) else 1 for h, count in zip((left, right), counts)]
        try:
            rel["source_distinct"], rel["target_distinct"] = _overlap_sizes(
                *counts, budget, rel.get("metric", "jaccard"), rel["target_overlap"], rel.get("tolerance", 0),
                minimum_left=minima[0], minimum_right=minima[1])
        except ValueError as exc:
            raise ValueError(f"{left} -> {right}: {exc}") from exc
        overlap_anchors.update((left, right))

    for (_, name, version, role, _), members in groups.items():
        resource = proposed.get(name)
        if not resource or resource["version"] != version:
            resource = explicit[name, version]
            dependencies = resource.dependencies
            joint = resource.kind == "records"
            method_inputs = {field: list(step.inputs.values()) for step in resource.generator.steps for field in step.outputs} if resource.generator else {}
        else:
            dependencies = resource.get("dependencies", {})
            joint = resource.get("examples_complete", False) or (
                resource["domain"] == "closed" and bool(resource.get("examples")) and not resource.get("generators"))
            method_inputs = {field: list(generator.get("inputs", {}).values())
                             for field, generator in resource.get("generators", {}).items()}
        graph = nx.Graph((field, dep) for field, inputs in dependencies.items() for dep in inputs)
        graph.add_edges_from((field, source) for field, inputs in method_inputs.items() for source in inputs)
        graph.add_nodes_from(a["field"] for a in members)
        fields = {field: min(component) for component in nx.connected_components(graph) for field in component}
        selection_groups = defaultdict(list)
        for item in members:
            selection_groups["joint" if joint else fields[item["field"]]].append(item)
        selections = []
        for selection in selection_groups.values():
            selected_fields = {item["field"] for item in selection}
            if len(selected_fields) == len(selection):
                selections.append(selection)
            elif len(selected_fields) == 1 and role is None:
                selections.extend([item] for item in selection)
            else:
                raise HumanReviewRequired(["Distinguish the entity roles for " + ", ".join(a["target"] for a in selection)])
        determinant_roots = {source for inputs in dependencies.values() for source in inputs} - dependencies.keys()
        for selection in selections:
            required = [a for a in selection if a["target"] in overlap_anchors]
            if len(required) > 1:
                raise ValueError("One coherent vocabulary group needs multiple overlap anchors")
            anchor = required[0] if required else min(selection,
                key=lambda a: (a["field"] not in determinant_roots, a["target"]))
            group_id = "intent_" + sha256(to_json(sorted(a["target"] for a in selection)).encode()).hexdigest()[:16]
            for item in selection:
                item.update(group=group_id, anchor=item is anchor)

    coverage = {target: ("decision", item["rationale"]) for target, item in decisions.items()}
    coverage.update({target: ("resource", item["rationale"]) for target, item in assignments.items()})
    for rel in plan["relationships"]:
        if rel["kind"] == "keyed_reuse":
            for endpoint in (rel["source"], rel["target"]):
                coverage.setdefault(endpoint, ("resource", rel["rationale"]))
    for target in canonical_reuse_targets(bundle, attrs, coverage, registry):
        coverage[target] = ("inherited", "Reuse the canonical contract for this property")

    reviews, missing = [], []
    for target, (_, column) in attrs.items():
        if column.primary_key or column.foreign_table:
            continue
        if column.entity_path:
            coverage.setdefault(target, ("inherited", "Inherited through the declared entity path"))
        if target not in coverage:
            missing.append(target)
        else:
            disposition, rationale = coverage[target]
            reviews.append({"target": target, "disposition": disposition, "rationale": rationale})
    if missing:
        raise ValueError("Missing generation laws: " + ", ".join(missing))
    plan["column_reviews"] = reviews
    return plan
