"""Metadata/resource checks, independent of the DAG compiler and population scans.

Construction claims are conditional on the pinned, trusted repository runtime.
They are not proofs of arbitrary Python, domain truth or statistical realism.
"""
from dataclasses import asdict, dataclass
import hashlib
from typing import Callable

from ..models import Evidence, occurrence_definition, to_json


def digest(value):
    return hashlib.sha256(to_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class MethodRule:
    """Trusted local extension, never loaded from model output or a receipt.

    A reviewer supplies an exact-spec-bound parameter checker and describes its
    scope. This supplements, rather than replaces, normal method acceptance.
    """
    method_id: str
    version: str
    spec_sha256: str
    reviewer: str
    guarantee: str
    check_parameters: Callable


def executable_snapshot(bundle, proposals, registry, plan):
    """Normalize new/reused bookkeeping while retaining all executable metadata."""
    proposals = list(proposals)
    normalized, refs, methods = [], set(), set()
    for proposal in sorted(proposals, key=lambda p: p.table_id):
        item = asdict(proposal)
        item["definitions"], item["reused"] = [], []
        item["bindings"] = sorted(item["bindings"], key=lambda b: b["column_id"])
        normalized.append(item)
        for binding in proposal.bindings:
            refs.add((binding.contract.id, binding.contract.version))
        for op in proposal.dependencies:
            if op.method:
                methods.add((op.method.id, op.method.version))
        for rule in proposal.memberships.values():
            if rule.count_method:
                methods.add((rule.count_method.id, rule.count_method.version))
        for binding in proposal.bindings:
            for variation in binding.representation.allowed_variations if binding.representation else []:
                if variation.method:
                    methods.add((variation.method.id, variation.method.version))
    contracts = [c for c in registry.data.contracts if (c.id, c.version) in refs]
    if len(contracts) != len(refs):
        raise ValueError("Assurance needs every bound contract committed in the registry")
    for contract in contracts:
        if contract.method:
            methods.add((contract.method.id, contract.method.version))
        for variation in contract.allowed_variations:
            if variation.method:
                methods.add((variation.method.id, variation.method.version))
    for resource in registry.data.vocabularies:
        if resource.kind == "generator":
            methods.update((step.method.id, step.method.version) for step in resource.generator.steps)
    from ..vocabularies import finite_records
    banks = [{"id": r.id, "version": r.version, "records": finite_records(r, registry)}
             for r in registry.data.vocabularies if r.kind == "generator" and r.generator.materialize]
    return {"bundle": asdict(bundle), "proposals": normalized, "plan": plan,
        "materialized_vocabularies": banks,
        "contracts": [asdict(c) for c in sorted(contracts, key=lambda c: (c.id, c.version))],
        # Resource definitions can also be referenced by accepted methods. Freeze
        # the registry's bounded vocabulary inventory, including supplied seeds.
        "resources": [asdict(r) for r in sorted(registry.data.vocabularies, key=lambda r: (r.id, r.version))],
        "methods": [asdict(m) for m in sorted(registry.data.methods, key=lambda m: (m.spec.id, m.spec.version))
                    if (m.spec.id, m.spec.version) in methods]}


def check_construction(bundle, proposals, registry, plan, method_rules=()):
    """Return a coverage ledger; never read generated rows or propose semantics."""
    from ..registry import builtin_methods
    from ..vocabularies import method_specs, validate_vocabulary
    from ..shared_planning import plan_from_proposals, handles
    from ..generation_groups import GROUP_COMPILER_VERSION
    from ..entity_alignment import binding_inputs, validate_binding
    proposals = list(proposals)
    claims = []

    def claim(identifier, status, guarantee, operations=(), **details):
        claims.append(dict(id=identifier, status=status, guarantee=guarantee,
                           operations=list(operations), **details))

    if plan.get("engine") != "column_group_dag":
        claim("engine", "unsupported", "Construction assurance currently covers the shared column/group engine")
        return claims
    columns = {c.id: c for t in bundle.tables for c in t.columns}
    tables = {t.id: t for t in bundle.tables}
    owners = {c.id: t.id for t in bundle.tables for c in t.columns}
    bindings = {b.column_id: b for p in proposals for b in p.bindings}
    units = plan["execution_units"]
    by_id = {u["id"]: u for u in units}
    writers, positions, errors = {}, {}, []
    if len(by_id) != len(units):
        errors.append("duplicate operation IDs")
    for index, unit in enumerate(units):
        positions[unit["id"]] = index
        for column in unit["outputs"]:
            if column in writers or column not in columns:
                errors.append("multiple/unknown writer: " + column)
            writers[column] = unit["id"]
        if set(unit["outputs"]) & set(unit["inputs"]):
            errors.append("self input: " + unit["id"])
    if set(writers) != set(columns):
        errors.append("not exactly one writer per schema column")
    edges = {tuple(edge) for edge in plan["dependency_edges"]}
    for unit in units:
        for column in unit["inputs"]:
            producer = writers.get(column)
            if producer is None or (producer, unit["id"]) not in edges or positions[producer] >= positions[unit["id"]]:
                errors.append("missing/unordered producer: " + column)
    if any(a not in positions or b not in positions or positions[a] >= positions[b] for a, b in edges):
        errors.append("invalid dependency edge")
    claim("dataset:dag", "violated" if errors else "construction_verified",
          "Single writers and producer-before-consumer order", by_id, errors=errors)

    for column, binding in bindings.items():
        source, path = None, []
        if columns[column].foreign_table:
            source = columns[column].foreign_column
        elif binding.entity_path:
            owner = tables[owners[column]]
            for prop in binding.entity_path:
                links = [c for c in owner.columns if c.foreign_table and c.entity_path == [prop]]
                if len(links) != 1:
                    break
                path.append(links[0].id)
                owner = tables[links[0].foreign_table]
            else:
                candidates = [c.id for c in owner.columns if bindings[c.id].contract == binding.contract and not bindings[c.id].entity_path]
                if len(candidates) == 1:
                    source = candidates[0]
        if columns[column].foreign_table or binding.entity_path:
            unit = by_id.get(writers.get(column), {})
            valid = (source is not None and plan.get("sources", {}).get(column) == source and
                     {source, *path} <= set(unit.get("inputs", [])) and unit.get("kind") in ("inherited", "lookup"))
            claim("structural:" + column, "construction_verified" if valid else "violated",
                  "Structural source and explicit entity-path coordinates are preserved", [writers.get(column)])

    shared = plan_from_proposals(proposals)
    if shared is None:
        claim("shared_plan", "unsupported", "Missing schema-level relationship declarations")
        return claims
    attrs = handles(bundle)
    groups = {g["id"]: g for g in plan["generation_groups"]}
    members = {m["column_id"]: (g, m) for g in groups.values() for m in g["members"]}
    assignments = {a.target: a for a in shared.assignments}
    selection_by_column = {attrs[a.target][1].id: (attrs[a.target][0].id, a.group) for a in shared.assignments}
    if len(members) != sum(len(g["members"]) for g in groups.values()):
        claim("group_members", "violated", "A column occurs in more than one generation group")
    for resource in registry.data.vocabularies:
        try:
            validate_vocabulary(resource, registry)  # Recipe metadata/seeds, never population rows.
            if resource.kind == "generator" and resource.generator.materialize:
                from ..vocabulary_generators import check_dependencies
                from ..vocabularies import finite_records
                check_dependencies(resource, finite_records(resource, registry))
            status, reason = "construction_verified", ("Typed generator recipe checked against accepted methods; virtual dependencies are determinant-keyed and bounded banks are checked once"
                if resource.kind == "generator" else "Typed resource and declared functional dependencies checked on bounded seeds")
        except ValueError as exc:
            status, reason = "violated", str(exc)
        claim("resource:" + resource.id + "@" + resource.version, status, reason,
              dependencies=resource.dependencies, scope="resource records/components only")
    for group in groups.values():
        unit = by_id.get(group["id"], {})
        expected_selections = {selection_by_column[m["column_id"]] for m in group["members"] if m["column_id"] in selection_by_column}
        coordinates_valid = all(m["handle"] in attrs and attrs[m["handle"]][1].id == m["column_id"] and
                                attrs[m["handle"]][0].id == m["table_id"] and
                                (m["key_column"] is None or owners.get(m["key_column"]) == m["table_id"])
                                for m in group["members"])
        try:
            for member in group["members"]:
                validate_binding(member, columns, owners)
        except ValueError:
            coordinates_valid = False
        valid = (unit.get("kind") == "generation_group" and unit.get("group") == group["id"] and
                 set(unit.get("outputs", [])) == {m["column_id"] for m in group["members"]} and
                 set(unit.get("inputs", [])) == set().union(*(binding_inputs(m) for m in group["members"])) and
                 group.get("generator_version") == GROUP_COMPILER_VERSION and group.get("canonical_retention") == "batch_only" and
                 {tuple(s) for s in group["selection_groups"]} == expected_selections and coordinates_valid)
        claim("group:" + group["id"], "construction_verified" if valid else "violated",
              "One record selection per logical coordinate; members are outputs, not copy inputs", [group["id"]])
        for member in group["members"]:
            binding = bindings[member["column_id"]]
            definition = registry.get(binding.contract)
            params = {k: p.value for k, p in definition.parameters.items()}
            valid = (definition.method is not None and definition.method.id == "sample_resource_" + definition.dtype and
                     definition.method.version == "1" and
                     all(params.get(k) == value for k, value in {
                         "resource_id": group["resource_id"], "resource_version": group["resource_version"],
                         "field": member["field"], "weights": group["weights"]}.items()) and
                     definition.generation.nulls.value["rate"] == member["null_rate"] and
                     (definition.generation.duplicates.value["policy"] == "unique_per_entity") == member["unique"])
            claim("group_law:" + member["column_id"], "construction_verified" if valid else "violated",
                  "Attribute resource law agrees with the effective group law; group supplies the joint namespace", [group["id"]])
    local = {}
    for assignment in shared.assignments:
        table, column = attrs[assignment.target]
        pair = members.get(column.id)
        valid = pair is not None
        if pair:
            group, member = pair
            source_unique = any(f.predicate == "unique" and f.value is True for f in column.facts)
            valid = (group["resource_id"] == assignment.resource_id and group["resource_version"] == assignment.resource_version and
                     member["field"] == assignment.field and member["null_rate"] == assignment.null_rate and
                     member["unique"] == (assignment.unique or source_unique) and
                     member["anchor"] == assignment.anchor and group["weights"] == assignment.weights and
                     writers.get(column.id) == group["id"])
            local.setdefault((table.id, assignment.group), set()).add(group["id"])
        claim("assignment:" + assignment.target, "construction_verified" if valid else "violated",
              "Declared resource, field, weights and occurrence policy retained", [writers[column.id]] if column.id in writers else [])
    for key, owners in local.items():
        claim("tuple:" + to_json(key), "construction_verified" if len(owners) == 1 else "violated",
              "All local tuple fields use one record-selection operation", sorted(owners))
    for rel in shared.relationships:
        source, target = attrs[rel.source][1].id, attrs[rel.target][1].id
        if rel.kind == "keyed_reuse":
            left, right = members.get(source), members.get(target)
            valid = bool(left and right and left[0]["id"] == right[0]["id"] and
                         left[1]["field"] == right[1]["field"] and
                         left[1]["key_column"] == attrs[rel.source_key][1].id and
                         right[1]["key_column"] == attrs[rel.target_key][1].id and
                         left[1].get("key_path", []) == [attrs[h][1].id for h in rel.source_key_path] and
                         right[1].get("key_path", []) == [attrs[h][1].id for h in rel.target_key_path] and
                         not left[1]["null_rate"] and not right[1]["null_rate"])
            claim("relationship:" + rel.id, "construction_verified" if valid else "violated",
                  "Equal logical keys use the same canonical generator namespace and field",
                  [writers[c] for c in (source, target) if c in writers])
            coverage = rel.key_coverage or ("target_subset" if shared.version == "1" else "overlap")
            if coverage != "overlap":
                # Do not claim arbitrary entity-set containment from equal generators.
                claim("coverage:" + rel.id, "runtime_required", "Explicit key-set coverage uses existing materialized validation",
                      coverage=coverage)
        else:
            support = by_id.get("support:" + rel.id)
            valid = bool(support and support.get("kind") == "overlap_support" and support.get("relationship") == rel.id and
                         all((support["id"], writers.get(c)) in edges for c in (source, target)) and
                         writers.get(source) != writers.get(target))
            claim("relationship:" + rel.id, "construction_verified" if valid else "violated",
                  "Independent generators depend on explicit finite support preparation",
                  ["support:" + rel.id], metric=rel.metric, target=rel.target_overlap,
                  runtime_obligation="Inspect bounded support witness and completed coverage schedule")
    from ..shared_planning import shared_rendering
    views = dict(shared.representations)
    for rel in shared.relationships:
        if rel.rendering:
            if rel.target in views and views[rel.target] != rel.rendering:
                claim("rendering:" + rel.id, "violated", "Conflicting occurrence views")
            views[rel.target] = rel.rendering
    for handle, rendering in views.items():
        column = attrs[handle][1].id
        binding = bindings[column]
        definition = registry.get(binding.contract)
        try:
            expected = shared_rendering(rendering, Evidence("llm_proposed", "dataset occurrence representation"),
                canonical_unit=definition.canonical_unit, dtype=definition.dtype)
            valid = binding.representation == expected
        except (ValueError, TypeError, AttributeError):
            valid = False
        claim("rendering:" + handle, "construction_verified" if valid else "violated",
              "Occurrence view matches the declared canonical transformation", [writers.get(column)])

    known = {(s.id, s.version): asdict(s) for s in builtin_methods() + method_specs()}
    rules = {(r.method_id, r.version, r.spec_sha256): r for r in method_rules}

    def method_claim(identifier, ref, parameters, operation):
        method = registry.method(ref) if ref else None
        status, guarantee = "unsupported", "No accepted construction rule for this generator"
        if method and method.state == "accepted":
            spec = asdict(method.spec)
            if known.get((ref.id, ref.version)) == spec:
                status, guarantee = "construction_verified", "Exact repository generator interface and effective parameters pinned"
            else:
                rule = rules.get((ref.id, ref.version, digest(spec)))
                if rule and rule.reviewer.strip() and rule.guarantee.strip() and rule.check_parameters(parameters) is True:
                    status, guarantee = "construction_verified", rule.guarantee + " (trusted reviewer: " + rule.reviewer + ")"
        claim(identifier, status, guarantee, [operation] if operation else [],
              method=asdict(ref) if ref else None, parameters=parameters)

    for resource in registry.data.vocabularies:
        if resource.kind == "generator":
            for step in resource.generator.steps:
                method_claim("resource_method:" + resource.id + ":" + step.id, step.method, step.parameters, None)

    for column, binding in bindings.items():
        definition = occurrence_definition(registry.get(binding.contract), binding)
        unit = by_id.get(writers.get(column), {})
        if unit.get("kind") == "independent" or column in members:
            method_claim("generator:" + column, definition.method,
                         {k: p.value for k, p in definition.parameters.items()}, writers.get(column))
        # Retain an honest coverage boundary: this sidecar supplements existing
        # scalar checks; it does not certify arbitrary predicates by pinning JSON.
        claim("scalar_policy:" + column, "runtime_required",
              "Scalar type, constraints, null/uniqueness and pattern policies retain existing validation",
              [writers.get(column)], constraints={k: p.value for k, p in definition.constraints.items()})
        for variation in definition.allowed_variations:
            if variation.kind == "method":
                method_claim("transform:" + column + ":" + variation.id, variation.method,
                             {k: p.value for k, p in variation.parameters.items()}, writers.get(column))
    for proposal in proposals:
        for op in proposal.dependencies:
            identifier = "operation:" + proposal.table_id + ":" + op.id
            unit = by_id.get(identifier, {})
            required = set(op.inputs + op.group_keys)
            if op.kind == "aggregate":
                from ..aggregation import execution_inputs
                required.update(execution_inputs(op, columns))
            required.update(c for path in op.input_paths.values() for c in path)
            valid = (unit.get("operation") == op.id and unit.get("kind") == op.kind and
                     unit.get("table_id") == proposal.table_id and set(unit.get("outputs", [])) == set(op.outputs) and
                     required <= set(unit.get("inputs", [])))
            claim("dependency:" + identifier, "construction_verified" if valid else "violated",
                  "Declared dependency inputs, paths and outputs are scheduled", [identifier])
            if op.method:
                method_claim("method:" + identifier, op.method, {k: p.value for k, p in op.parameters.items()}, identifier)
    return claims
