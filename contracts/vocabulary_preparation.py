"""Compile vocabulary meaning into reusable runtime resources, without model wiring.

No table/column label selects a domain or establishes a relationship. The model
declares domains, examples, generators and determinants; the planner owns bindings.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib

from .models import ContractRef, GenerationPolicy, decode, to_json
from .shared_models import SharedPlan, VocabularyGenerator, VocabularyStep, GeneratorSuggestion

PREPARATION_VERSION = "5"


def _align_keys(bundle, plan):
    """Resolve the complete equivalence component before assigning local keys."""
    from .entity_alignment import align_group_keys
    align_group_keys(bundle, plan)


def _coalesce_equivalent_resources(plan):
    """Unify identical semantic declarations explicitly joined by the model."""
    import networkx as nx
    resources = {(resource.id, resource.version): resource for resource in plan.resources}
    assignments = {assignment.target: assignment for assignment in plan.assignments}
    graph = nx.Graph()
    for relation in plan.relationships:
        if relation.kind == "keyed_reuse":
            graph.add_edge(relation.source, relation.target)
    aliases = {}
    for component in nx.connected_components(graph):
        refs = {(assignments[handle].resource_id, assignments[handle].resource_version)
                for handle in component if handle in assignments}
        if len(refs) < 2 or any(ref not in resources or resources[ref].kind != "semantic" for ref in refs):
            continue
        declarations = []
        for ref in refs:
            declaration = asdict(resources[ref])
            for key in ("id", "version", "evidence"):
                declaration.pop(key)
            declarations.append(to_json(declaration))
        if len(set(declarations)) == 1:
            anchor = min(refs)
            aliases.update({ref: anchor for ref in refs if ref != anchor})
    for old in list(aliases):
        while aliases[old] in aliases:
            aliases[old] = aliases[aliases[old]]
    for assignment in plan.assignments:
        ref = (assignment.resource_id, assignment.resource_version)
        if ref in aliases:
            assignment.resource_id, assignment.resource_version = aliases[ref]
    for decision in plan.decisions:
        if decision.kind == "determinant_sample":
            ref = decision.parameters.get("resource_id"), decision.parameters.get("resource_version")
            if ref in aliases:
                decision.parameters["resource_id"], decision.parameters["resource_version"] = aliases[ref]
    plan.resources = [resource for resource in plan.resources if (resource.id, resource.version) not in aliases]
    return aliases


def resource_description(resource):
    """Present reusable meaning to the model, leaving execution metadata private."""
    from .vocabularies import capacity
    keys = ("id", "version", "fields", "evidence", "dependencies", "generators", "field_intents", "units")
    serialized = asdict(resource)
    result = {key: serialized[key] for key in keys}
    result.update(kind="semantic", domain=resource.domain or ("closed" if resource.kind == "records" else "open"),
        estimated_size=resource.estimated_size or capacity(resource),
        examples=resource.examples or resource.records[:8],
        examples_complete=resource.examples_complete if resource.domain else resource.kind == "records" and len(resource.records) <= 8)
    return result


def suggestion_catalog(registry):
    """Only advertise methods usable for vocabulary preparation."""
    from .catalog import generator_catalog
    catalog = generator_catalog(registry)
    catalog.pop("shared_resources", None)
    catalog["generators"] = [entry for entry in catalog["generators"]
        if not entry["id"].startswith(("sample_resource_", "copy_")) and not entry.get("resources")
        and entry["reproducibility"] == "entity_key_seed_method_version"]
    catalog["interface"] = "Suggest method_id, method_version and parameters per resource field; planner binds outputs and dependency inputs."
    return catalog


def _rows(table, hints):
    value = hints.get("row_counts", {}).get(table.id,
        hints.get("row_counts", {}).get(table.name, hints.get("default_rows", 100)))
    if type(value) is not int or value < 0:
        raise ValueError("Vocabulary preparation needs nonnegative integer row counts")
    return value


def _demand(plan, resource, row_counts, groups, attrs):
    from .shared_planning import overlap_count
    required, expected_rows, overlap = 1, 1, False
    unique_fields = {}
    for group in groups:
        for member in group["members"]:
            count = row_counts[member["table_id"]]
            expected_rows = max(expected_rows, count)
            if member["unique"]:
                required = max(required, count)
                field = member["field"]
                unique_fields[field] = max(unique_fields.get(field, 1), count)
    assignments = {a.target: a for a in plan.assignments}
    for decision in plan.decisions:
        if decision.kind != "determinant_sample":
            continue
        if (decision.parameters.get("resource_id"), decision.parameters.get("resource_version")) == (resource.id, resource.version):
            count = row_counts[attrs[decision.target][0].id]
            expected_rows = max(expected_rows, count)
            if decision.unique:
                required = max(required, count)
                field = decision.parameters["field"]
                unique_fields[field] = max(unique_fields.get(field, 1), count)
    for rel in plan.relationships:
        if rel.kind != "value_overlap":
            continue
        assignment = assignments.get(rel.source)
        if assignment and (assignment.resource_id, assignment.resource_version) == (resource.id, resource.version):
            intersection = overlap_count(rel.source_distinct, rel.target_distinct, rel.metric, rel.target_overlap, rel.tolerance)
            required = max(required, rel.source_distinct + rel.target_distinct - intersection)
            overlap = True
    return required, max(required, min(resource.estimated_size, expected_rows)), overlap, unique_fields


def _steps(resource, registry):
    """Infer mechanical bindings from method interfaces and declared determinants."""
    from .vocabularies import validate_vocabulary
    if resource.examples:
        seeds = deepcopy(resource)
        seeds.kind, seeds.records = "records", deepcopy(resource.examples)
        validate_vocabulary(seeds, registry)
    unknown = set(resource.generators) - set(resource.fields)
    if unknown:
        raise ValueError("Vocabulary " + resource.id + ": generators refer to unknown fields " + str(sorted(unknown)))
    steps, combined = [], {}
    for field, dtype in sorted(resource.fields.items()):
        suggestion = resource.generators.get(field)
        if suggestion is None:
            examples = list(dict.fromkeys(row[field] for row in resource.examples))
            intent = resource.field_intents.get(field)
            if intent == "categorical" and dtype == "string" and examples:
                suggestion = GeneratorSuggestion("sample_categorical", {"values": examples, "weights": [1] * len(examples)})
            elif intent == "composition" and dtype == "string" and examples:
                tokens = [value.split() for value in examples]
                widths = {len(value) for value in tokens}
                if len(widths) != 1 or not next(iter(widths)):
                    raise ValueError("Vocabulary " + resource.id + ": ambiguous component layout; supply composition components/template")
                names = ["part_" + str(i) for i in range(len(tokens[0]))]
                suggestion = GeneratorSuggestion("compose_tokens", {
                    "components": {name: list(dict.fromkeys(row[i] for row in tokens)) for i, name in enumerate(names)},
                    "template": " ".join("{" + name + "}" for name in names)})
            elif intent == "identifier" and dtype == "string" and examples:
                import re
                matches = [re.fullmatch(r"(.*?)([0-9]+)([^0-9]*)", value) for value in examples]
                patterns = {(m[1], len(m[2]), m[3]) for m in matches if m}
                if not all(matches) or len(patterns) != 1:
                    raise ValueError("Vocabulary " + resource.id + ": ambiguous identifier pattern; supply an explicit generator")
                prefix, width, suffix = next(iter(patterns))
                suggestion = GeneratorSuggestion("formatted_identifier", {"alphabet": "0123456789", "width": width,
                    "prefix": prefix, "suffix": suffix, "start": min(int(m[2]) for m in matches)})
            elif intent is not None:
                raise ValueError("Vocabulary " + resource.id + ": field " + field + " needs an explicit domain-preserving generator for " + intent)
            elif resource.domain == "open" and dtype == "string":
                suggestion = (GeneratorSuggestion("expand_seed_string", {"examples": examples}) if examples
                              else GeneratorSuggestion("synthetic_name", {"prefix": resource.id}))
            else:
                raise ValueError("Vocabulary " + resource.id + ": field " + field + " needs a generator suggestion to expand beyond examples")
        ref = ContractRef(suggestion.method_id, suggestion.method_version)
        registered = registry.method(ref)
        if registered is None or registered.state != "accepted":
            raise ValueError("Vocabulary " + resource.id + ": unavailable generator " + ref.id + "@" + ref.version)
        spec = registered.spec
        incompatible = {
            "categorical": {"synthetic_name", "expand_seed_string", "compose_tokens", "formatted_identifier"},
            "composition": {"synthetic_name", "expand_seed_string", "formatted_identifier"},
            "identifier": {"synthetic_name", "expand_seed_string", "compose_tokens"},
        }
        if spec.id in incompatible.get(resource.field_intents.get(field), set()):
            raise ValueError("Vocabulary " + resource.id + ": generator " + spec.id +
                             " contradicts declared value intent for " + field)
        if spec.resources or spec.id.startswith("sample_resource_"):
            raise ValueError("Vocabulary " + resource.id + ": assign reusable resource fields directly; a vocabulary generator cannot recursively sample another resource")
        candidates = [output for output, kind in spec.outputs.items() if kind == dtype]
        output = field if spec.outputs.get(field) == dtype else candidates[0] if len(candidates) == 1 else None
        if output is None:
            raise ValueError("Vocabulary " + resource.id + ": ambiguous generator output for field " + field)
        determinants = sorted(resource.dependencies.get(field, []))
        inputs = dict(suggestion.inputs)
        if not inputs and spec.inputs:
            if set(spec.inputs) <= set(determinants):
                inputs = {role: role for role in spec.inputs}
            elif len(spec.inputs) == len(determinants) == 1:
                inputs = {next(iter(spec.inputs)): determinants[0]}
            else:
                raise ValueError("Vocabulary " + resource.id + ": ambiguous input roles for " + field + "; name the determinant field for each generator input")
        # Joint methods named on several fields run once. Single-output methods
        # remain distinct even when their parameters happen to match.
        signature = to_json([asdict(ref), suggestion.parameters, inputs,
                             [] if len(spec.outputs) > 1 else determinants])
        token = signature if len(spec.outputs) > 1 else signature + ":" + field
        if token in combined:
            step = combined[token]
            if output in step.outputs.values():
                raise ValueError("Vocabulary " + resource.id + ": a joint output is ambiguously bound to multiple fields")
            step.outputs[field] = output
            step.key_fields = sorted(set(step.key_fields) | set(determinants))
        else:
            step = VocabularyStep("field_" + str(len(steps) + 1), ref, {field: output},
                                  deepcopy(suggestion.parameters), inputs, list(determinants))
            steps.append(step)
            combined[token] = step
    for step in steps:
        if len(step.outputs) > 1:
            step.key_fields = [field for field in step.key_fields if field not in step.outputs]
    return steps


def _categorical_overlap_bank(resource, step, registry, max_records):
    """Use the exact finite support declared by the accepted categorical sampler."""
    from .method_builder import sample_records

    sample_records(registry, step.method, step.parameters, [1], {"seed": 0, "contract_id": resource.id})
    values = step.parameters["values"]
    weights = step.parameters["weights"]
    if sum(weight > 0 for weight in weights) > max_records:
        raise ValueError("Vocabulary " + resource.id + ": categorical overlap exceeds the finite resource budget")
    field = next(iter(resource.fields))
    records = [{field: value} for value, weight in zip(values, weights) if weight > 0]
    return records, [weight for weight in weights if weight > 0]


def prepare_vocabularies(bundle, proposal, registry, *, population_hints=None, policy=None):
    """Return a compiled copy and a trace of planner decisions; preserve intent."""
    from .vocabularies import capacity, distinct_field_count, validate_vocabulary
    plan = decode(SharedPlan, asdict(proposal) if isinstance(proposal, SharedPlan) else proposal)
    from .dataset_intent import reconcile
    reconcile(bundle, plan, registry)
    policy, hints = policy or GenerationPolicy(), population_hints or {}
    aliases = _coalesce_equivalent_resources(plan) if plan.version in ("3", "4") else {}
    if plan.version in ("3", "4"):
        _align_keys(bundle, plan)
        for assignment in plan.assignments:
            if assignment.group == "default":
                assignment.group = "resource_" + hashlib.sha256(to_json(
                    [assignment.resource_id, assignment.resource_version]).encode()).hexdigest()[:16]
    from .shared_planning import handles
    attrs = handles(bundle)
    if any(assignment.target not in attrs for assignment in plan.assignments):
        raise ValueError("Vocabulary assignment references an unknown attribute handle")
    resources = {(resource.id, resource.version): resource for resource in plan.resources}
    for resource in plan.resources:
        if resource.kind != "semantic":
            validate_vocabulary(resource, registry)
    for assignment in plan.assignments:
        resource = resources.get((assignment.resource_id, assignment.resource_version))
        if resource is None:
            resource = registry.vocabulary(assignment.resource_id, assignment.resource_version)
        if resource is None:
            raise ValueError("Vocabulary assignment references an unknown resource: " + assignment.target)
        dtype = resource.fields.get(assignment.field)
        if dtype is None:
            raise ValueError("Vocabulary assignment references unknown resource field " +
                             resource.id + "." + assignment.field + ": " + assignment.target)
        if dtype != attrs[assignment.target][1].dtype:
            raise ValueError("Vocabulary assignment field type does not match target: " + assignment.target)
    decisions = []
    groups_by_resource = {}
    row_counts = {}
    if any(resource.kind == "semantic" for resource in plan.resources):
        from .generation_groups import generation_groups
        for group in generation_groups(bundle, plan):
            groups_by_resource.setdefault((group["resource_id"], group["resource_version"]), []).append(group)
        row_counts = {table.id: _rows(table, hints) for table in bundle.tables}
    for resource in plan.resources:
        if resource.kind != "semantic":
            continue  # Previously executable contracts remain supported.
        if resource.domain not in ("closed", "open") or type(resource.estimated_size) is not int or not 1 <= resource.estimated_size <= 10**9:
            raise ValueError("Vocabulary " + resource.id + ": declare closed/open domain and estimated_size in 1..1000000000")
        if plan.version == "4" and set(resource.field_intents) != set(resource.fields):
            raise ValueError("Version-4 vocabulary must declare an intended value kind for every field: " + resource.id)
        if resource.records or resource.generator or resource.components or resource.template is not None:
            raise ValueError("Vocabulary " + resource.id + ": semantic intent contains planner-owned execution wiring")
        if len(resource.examples) > policy.max_resource_items:
            raise ValueError("Vocabulary " + resource.id + ": examples exceed the resource budget")
        if any(field not in resource.fields or not set(values) <= set(resource.fields)
               for field, values in resource.dependencies.items()):
            raise ValueError("Vocabulary " + resource.id + ": dependencies reference unknown fields")
        if any(not values for values in resource.dependencies.values()):
            # An empty determinant list explicitly declares no dependency.
            resource.dependencies = {field: values for field, values in resource.dependencies.items() if values}
        groups = groups_by_resource.get((resource.id, resource.version), [])
        required, desired, overlap, unique_fields = _demand(plan, resource, row_counts, groups, attrs)
        seed_resource = deepcopy(resource)
        seed_resource.kind, seed_resource.records = "records", deepcopy(resource.examples)
        if resource.examples:
            validate_vocabulary(seed_resource, registry)
        distinct_ok = all(distinct_field_count(resource, resource.examples, field) >= count
                          for field, count in unique_fields.items())
        enough = distinct_ok and len(resource.examples) >= required
        reuse = enough and (resource.domain == "closed" or resource.examples_complete or len(resource.examples) >= desired)
        if resource.examples_complete and not enough:
            raise ValueError(f"Vocabulary {resource.id}: complete supplied domain cannot meet required distinct support "
                             f"{required} ({len(resource.examples)} joint example records supplied)")
        decision = {"resource_id": resource.id, "resource_version": resource.version,
            "domain": resource.domain, "estimated_domain_size": resource.estimated_size,
            "examples_complete": resource.examples_complete, "supplied_examples": len(resource.examples),
            "required_distinct_support": required, "desired_slots": desired,
            "preparation_version": PREPARATION_VERSION}
        decision["coalesced_from"] = [list(old) for old, target in sorted(aliases.items()) if target == (resource.id, resource.version)]
        steps = []
        if not reuse:
            if resource.domain == "closed" and not resource.generators:
                raise ValueError("Vocabulary " + resource.id + ": supplied closed-domain values are insufficient; provide more valid values or a domain-preserving generator")
            steps = _steps(resource, registry)
        if reuse:
            resource.kind, resource.records = "records", deepcopy(resource.examples)
            decision["strategy"] = "reuse_supplied_values"
            decision["domain_coverage"] = "complete" if resource.examples_complete else "supplied_subset"
        elif overlap and len(resource.fields) == 1 and steps[0].method == ContractRef("sample_categorical", "1"):
            resource.kind = "records"
            resource.records, weights = _categorical_overlap_bank(
                resource, steps[0], registry, min(policy.max_resource_items, 10000))
            if len(resource.records) < required:
                raise ValueError("Vocabulary " + resource.id + ": declared generator cannot meet required distinct support")
            for assignment in plan.assignments:
                if (assignment.resource_id, assignment.resource_version) == (resource.id, resource.version) and not assignment.weights:
                    assignment.weights = list(weights)
            decision["strategy"] = "enumerate_categorical_overlap_support"
            decision["compiled_steps"] = [asdict(steps[0])]
        else:
            resource.kind = "generator"
            for step in steps:
                limit = None
                if step.method.id == "compose_tokens":
                    import math
                    limit = math.prod(len(v) for v in step.parameters["components"].values())
                elif step.method.id == "formatted_identifier":
                    limit = len(step.parameters["alphabet"]) ** step.parameters["width"] - step.parameters["start"]
                elif step.method.id == "sample_categorical":
                    limit = len({value for value, weight in zip(step.parameters["values"], step.parameters["weights"]) if weight > 0})
                if limit is not None and (len(resource.fields) == 1 or
                                         step.method.id == "formatted_identifier" and not step.key_fields):
                    if required > limit:
                        raise ValueError("Vocabulary " + resource.id + ": declared generator cannot meet required distinct support")
                    desired = min(desired, limit)
            internal_dependencies = any(set(resource.dependencies.get(field, [])) & set(step.outputs)
                for step in steps for field in step.outputs)
            weighted = any(assignment.weights and (assignment.resource_id, assignment.resource_version) == (resource.id, resource.version)
                           for assignment in plan.assignments)
            bounded = overlap or internal_dependencies or weighted
            resource.generator = VocabularyGenerator(desired, steps, materialize=bounded)
            if bounded and desired > min(policy.max_resource_items, 10000):
                raise ValueError("Vocabulary " + resource.id + ": requested finite preparation exceeds the bounded resource budget")
            decision["strategy"] = "generate_bounded_bank" if bounded else "generate_virtual_vocabulary"
            decision["compiled_steps"] = [asdict(step) for step in resource.generator.steps]
            from .vocabulary_generators import field_capacities
            bounds = field_capacities(resource, registry)
            for field, count in unique_fields.items():
                if count > bounds[field]:
                    raise ValueError(f"Vocabulary {resource.id}: unique field {field} requires {count} distinct values. "
                                     f"Generator/dependency support is at most {bounds[field]}")
            decision["field_support_upper_bounds"] = bounds
            decision["dependency_sampling"] = "seeded_by_determinant_values; batch-local reuse"
        validate_vocabulary(resource, registry)
        decision["prepared_slots"] = capacity(resource)
        decisions.append(decision)
    return plan, decisions
