"""Deterministic validation; model confidence never assigns readiness."""
from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal, InvalidOperation

import networkx as nx

from .expressions import ROUNDING, expression_columns
from .models import (PROTOTYPE_TYPES, ContractRef, GenerationPolicy, InputBundle, Issue, Proposal,
                     ValidationReport, decode, occurrence_definition)
from .registry import Registry, contract_id, identity_key
from .profiles import profile_issues
from .temporal import bound_value, temporal_grid


def parameter_errors(value, schema, path="parameters"):
    """Documented JSON Schema subset. Unsupported keywords fail explicitly."""
    allowed = {"type", "properties", "required", "additionalProperties", "minimum", "maximum",
               "enum", "items", "minItems", "maxItems", "minLength", "maxLength", "description", "minProperties", "maxProperties"}
    errors = []
    if not isinstance(schema, dict):
        return [f"{path}: parameter schema must be an object"]
    if "type" in schema and not isinstance(schema["type"], str):
        return [f"{path}: parameter schema type must be a string"]
    if not isinstance(schema.get("properties", {}), dict) or not isinstance(schema.get("required", []), list):
        return [f"{path}: malformed parameter schema properties/required"]
    if any(not isinstance(k, str) for k in schema.get("required", [])):
        return [f"{path}: required entries must be strings"]
    if any(type(schema[k]) not in (int, float) for k in ("minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties") if k in schema):
        return [f"{path}: malformed parameter schema bounds"]
    if any(type(schema[k]) is not int or schema[k] < 0 for k in ("minProperties", "maxProperties") if k in schema):
        return [f"{path}: object-size bounds must be nonnegative integers"]
    if "enum" in schema and not isinstance(schema["enum"], list):
        return [f"{path}: malformed enum"]
    if set(schema) - allowed:
        return [f"{path}: unsupported parameter schema keywords {sorted(set(schema) - allowed)}"]
    kind = schema.get("type")
    matches = {"object": isinstance(value, dict), "array": isinstance(value, list),
               "integer": type(value) is int, "number": type(value) in (int, float),
               "string": isinstance(value, str), "boolean": type(value) is bool, "null": value is None}
    if kind is not None and (kind not in matches or not matches[kind]):
        return [f"{path}: expected {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: outside enum")
    if isinstance(value, dict):
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errors.append(f"{path}: too few properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            errors.append(f"{path}: too many properties")
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}.{name}: required")
        for name, item in value.items():
            if name in properties:
                errors.extend(parameter_errors(item, properties[name], f"{path}.{name}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{name}: unknown parameter")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(parameter_errors(item, schema["additionalProperties"], f"{path}.{name}"))
    if type(value) in (int, float):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above maximum")
    if isinstance(value, (list, str)):
        lower, upper = ("minItems", "maxItems") if isinstance(value, list) else ("minLength", "maxLength")
        if lower in schema and len(value) < schema[lower]:
            errors.append(f"{path}: too short")
        if upper in schema and len(value) > schema[upper]:
            errors.append(f"{path}: too long")
        if isinstance(value, list) and "items" in schema:
            for i, item in enumerate(value):
                errors.extend(parameter_errors(item, schema["items"], f"{path}[{i}]"))
    return errors


def validate(proposal: Proposal, bundle: InputBundle, registry: Registry,
             policy: GenerationPolicy | None = None, *, requirements=None) -> ValidationReport:
    policy = policy or GenerationPolicy()
    issues = []
    def issue(code, message, severity="error"):
        issues.append(Issue(code, message, severity))
    try:
        # Also validate dataclasses built programmatically, not just provider JSON.
        decode(Proposal, asdict(proposal))
        decode(InputBundle, asdict(bundle))
        decode(GenerationPolicy, asdict(policy))
    except ValueError as exc:
        return ValidationReport("failed", [Issue("format", str(exc))], [], False)
    tables = {t.id: t for t in bundle.tables}
    if proposal.format_version != "0.2":
        issue("format_version", "Generation profiles require contract format 0.2; upgrade the proposal")
    columns = {c.id: c for t in bundle.tables for c in t.columns}
    if len(tables) != len(bundle.tables) or len(columns) != sum(len(t.columns) for t in bundle.tables):
        issue("input_ids", "Input table and column IDs must be unique")
    table = tables.get(proposal.table_id)
    if table is None:
        return ValidationReport("failed", [Issue("table", "Unknown target table")], [], False)
    relevant_ids = {c.id for c in table.columns}
    if len({t.name for t in bundle.tables}) != len(bundle.tables):
        issue("input_names", "Table names must be unique")
    for t in bundle.tables:
        if len({c.name for c in t.columns}) != len(t.columns):
            issue("input_names", "Column names must be unique within table " + t.name)
    for column in table.columns:
        if column.dtype not in PROTOTYPE_TYPES:
            issue("unsupported_type", f"{column.id}: source type {column.dtype} requires explicit mapping or added support", "unresolved")
    table_graph = nx.DiGraph()
    table_graph.add_nodes_from(tables)
    for owner in bundle.tables:
        table_graph.add_edges_from((c.foreign_table, owner.id) for c in owner.columns if c.foreign_table in tables)
    for component in nx.strongly_connected_components(table_graph):
        if proposal.planning.get("shared_plan") is None and table.id in component and (len(component) > 1 or table_graph.has_edge(table.id, table.id)):
            issue("cross_table_cycle", f"Population strategy required for table group {sorted(component)}", "unresolved")
    facts = [f for t in bundle.tables for f in t.facts] + [f for c in columns.values() for f in c.facts]
    sources = {f.evidence.source: f.evidence.origin for f in facts}
    sources.update({t.row_meaning.evidence.source: t.row_meaning.evidence.origin for t in bundle.tables if t.row_meaning})
    sources.update({r.evidence.source: r.evidence.origin for r in bundle.relationships})
    sources.update({c.id: "schema_conversion" for c in columns.values()})
    if requirements is not None:
        from .acceptance import specification
        for requirement in specification(requirements, bundle).requirements:
            if requirement.hard:
                sources[requirement.evidence.source] = requirement.evidence.origin
    assumptions_used = False
    shared_dependency_inputs, normalized_groups = {}, []
    if proposal.planning.get("shared_plan") is not None:
        try:
            from .shared_planning import validate_shared, shared_inputs
            from .generation_groups import generation_groups
            parsed_shared = validate_shared(bundle, proposal.planning["shared_plan"], registry)
            normalized_groups = generation_groups(bundle, parsed_shared)
            shared_dependency_inputs = shared_inputs(bundle, parsed_shared, normalized_groups)
        except (ValueError, TypeError) as exc:
            issue("shared_plan", str(exc))
    def evidence(ev):
        nonlocal assumptions_used
        if not ev.source.strip():
            issue("provenance", "Evidence must identify a source or rationale")
        if ev.origin in ("ontology_explicit", "schema_explicit", "schema_conversion"):
            if sources.get(ev.source) != ev.origin:
                issue("provenance", f"Unsupported explicit source {ev.origin}: {ev.source}")
        else:
            assumptions_used = True
            if not policy.allow_synthetic_assumptions:
                issue("assumptions", "Policy forbids proposed synthetic assumptions", "unresolved")
    for requirement in bundle.unresolved:
        issue("input_unresolved", requirement, "unresolved")
    for iri in bundle.ontology.unresolved_imports:
        issue("unresolved_import", iri, "unresolved")
    for path, error in bundle.ontology.parse_errors.items():
        issue("ontology_parse", f"{path}: {error}", "unresolved")
    for requirement in proposal.unresolved:
        issue("proposal_unresolved", requirement, "unresolved")
    if table.row_meaning:
        if not proposal.row_meaning or proposal.row_meaning.value != table.row_meaning.value:
            issue("row_meaning", "Explicit row meaning was changed or omitted")
    elif proposal.row_meaning is None:
        issue("row_meaning", "Row meaning requires a permitted proposal or an upstream mapping", "unresolved")
    if proposal.row_meaning:
        evidence(proposal.row_meaning.evidence)
    if proposal.assumptions and not policy.allow_synthetic_assumptions:
        issue("assumptions", "Policy forbids synthetic assumptions", "unresolved")
    definitions = {}
    for ref in proposal.reused:
        found = registry.get(ref)
        if found is None:
            issue("reuse_missing", f"Unknown contract {ref.id}@{ref.version}")
        else:
            if (ref.id, ref.version) in definitions:
                issue("duplicate_definition", ref.id)
            definitions[ref.id, ref.version] = found
    new_identities = set()
    for definition in proposal.definitions:
        evidence(definition.evidence)
        key = definition.id, definition.version
        if not definition.version.strip() or definition.id != contract_id(definition.identity):
            issue("canonical_identity", definition.id)
        if key in definitions or identity_key(definition.identity) in new_identities:
            issue("duplicate_definition", definition.id)
        new_identities.add(identity_key(definition.identity))
        existing = registry.get(ContractRef(*key))
        if existing and asdict(existing) != asdict(definition):
            issue("shared_conflict", f"Immutable definition conflict: {definition.id}@{definition.version}")
        current = registry.find(definition.identity)
        if existing:
            issue("redefinition", "Existing definitions must be referenced through reused, not proposed again")
        if current and existing is None and not (current.generation is None and definition.version == registry.expected_version(definition.identity)):
            issue("version_conflict", "New shared-contract versions require explicit registry migration")
        if current and current.generation is None and existing is None and definition.version == registry.expected_version(definition.identity):
            issue("legacy_upgrade", f"Upgrading incomplete {current.id}@{current.version} to {definition.version}; old version retained", "warning")
            for name, prior in current.constraints.items():
                if prior.evidence.origin in ("ontology_explicit", "schema_explicit", "schema_conversion"):
                    replacement = definition.constraints.get(name)
                    if replacement is None or replacement.value != prior.value:
                        issue("legacy_constraint", f"Upgrade cannot relax explicit {name}: {definition.id}")
        definitions[key] = definition
    binding_map = {}
    for binding in proposal.bindings:
        if binding.column_id in binding_map:
            issue("duplicate_binding", binding.column_id)
        binding_map[binding.column_id] = binding
    if set(binding_map) != relevant_ids:
        issue("coverage", f"Missing bindings {sorted(relevant_ids - set(binding_map))}; extra {sorted(set(binding_map) - relevant_ids)}")
    for column in table.columns:
        binding = binding_map.get(column.id)
        if not binding:
            continue
        definition = definitions.get((binding.contract.id, binding.contract.version))
        if definition is None:
            issue("binding_contract", column.id)
            continue
        if column.identity is None:
            issue("identity_unknown", column.id, "unresolved")
        elif identity_key(definition.identity) != identity_key(column.identity):
            issue("binding_identity", column.id)
        if column.identity:
            fixed = registry.reusable(column.identity)
            if fixed and (binding.contract.id, binding.contract.version) != (fixed.id, fixed.version):
                issue("reuse_version", column.id)
        if definition.dtype != column.dtype:
            issue("dtype", column.id)
        if binding.representation is not None:
            from .variations import variation_errors
            rendered = occurrence_definition(definition, binding)
            for message in variation_errors(rendered, registry):
                issue("occurrence_variation", column.id + ": " + message)
            for variation in rendered.allowed_variations:
                evidence(variation.evidence)
                for parameter in variation.parameters.values():
                    evidence(parameter.evidence)
        if binding.entity_path != column.entity_path:
            issue("entity_path", f"Binding changed source mapping: {column.id}")
        if binding.row_scope != ("referenced_entity" if column.entity_path else "row_entity"):
            issue("row_scope", column.id)
        if column.identity and column.identity.context.get("scope") == "shared_property" and binding.entity_owner_iri != column.semantic_owner_iri:
            issue("entity_owner", "Shared attributes must retain the table entity owner in their binding")
        if column.foreign_table:
            if column.foreign_table not in tables or column.foreign_column not in columns:
                issue("foreign_endpoint", column.id)
            elif column.foreign_column not in {c.id for c in tables[column.foreign_table].columns}:
                issue("foreign_endpoint", column.id)
            if binding.role != "reference":
                issue("foreign_role", column.id)
        if column.entity_path and not column.foreign_table and column.identity:
            owners = set(table.class_iris[:1])
            for prop in column.entity_path:
                owners = {r.range_iri for r in bundle.relationships if r.iri == prop and r.domain_iri in owners}
            if (column.semantic_owner_iri or column.identity.owner_iri) not in owners:
                issue("path_endpoint", f"Unresolved entity lookup path: {column.id}", "unresolved")
        target = columns.get(column.foreign_column) if column.foreign_column else None
        if column.primary_key or (target and target.primary_key):
            if definition.constraints.get("unique") is None or definition.constraints["unique"].value is not True:
                issue("primary_key", f"Primary key must be unique: {column.id}")
            if definition.constraints.get("nullable") is None or definition.constraints["nullable"].value is not False:
                issue("primary_key", f"Primary key must be non-null: {column.id}")
        for fact in column.facts:
            from .value_rules import CONSTRAINTS
            if fact.predicate in CONSTRAINTS:
                selected = definition.constraints.get(fact.predicate)
                from .unit_rules import same_unit
                if selected is None or (not same_unit(selected.value, fact.value) if fact.predicate == "unit" else selected.value != fact.value):
                    issue("explicit_constraint", f"Changed or omitted {fact.predicate} for {column.id}")
    used_contracts = {(b.contract.id, b.contract.version) for b in proposal.bindings}
    if set(definitions) - used_contracts:
        issue("unused_definition", "Response includes unbound definitions")
    methods = {(m.spec.id, m.spec.version): m for m in registry.data.methods}
    proposed_methods = {}
    for spec in proposal.methods:
        key = spec.id, spec.version
        if key in proposed_methods:
            issue("duplicate_method", spec.id)
        proposed_methods[key] = spec
        if key in methods and asdict(methods[key].spec) != asdict(spec):
            issue("method_conflict", spec.id)
        if not spec.outputs or spec.reproducibility != "entity_key_seed_method_version":
            issue("method_interface", spec.id)
        if spec.capacity is not None and spec.capacity < 1:
            issue("capacity", spec.id)
        if any(dtype not in PROTOTYPE_TYPES for dtype in list(spec.outputs.values()) + list(spec.inputs.values())):
            issue("method_types", f"Generator uses types outside the prototype: {spec.id}")
        if key not in methods and not spec.implementation:
            issue("method_implementation", f"New generator requires a Python implementation: {spec.id}", "unresolved")
    resources = {r.id: r for r in proposal.resources}
    if len(resources) != len(proposal.resources) or len(resources) > policy.max_resources:
        issue("resource_limits", "Duplicate resources or resource budget exceeded")
    for resource in resources.values():
        evidence(resource.evidence)
        if len(resource.items) > policy.max_resource_items:
            issue("resource_limits", resource.id)
        # A model's resolved=true assertion does not resolve an external location.
        if resource.location or not resource.items:
            issue("resource_unavailable", f"External/empty resource requires verified resolution: {resource.id}", "unresolved")
        elif not resource.resolved:
            issue("resource_unavailable", resource.id, "unresolved")
        if resource.capacity is not None and resource.capacity < 1:
            issue("capacity", resource.id)
        if resource.kind in ("factual_codes", "translation", "chemical_structures"):
            issue("semantic_resource", f"Domain validation not supplied for {resource.id}", "unresolved")
    def method_for(ref, parameters, output_type=None, output_field="value"):
        if ref is None:
            issue("method_missing", "Generation operation has no method", "unresolved")
            return None
        key = ref.id, ref.version
        registered = methods.get(key)
        spec = registered.spec if registered else proposed_methods.get(key)
        if spec is None:
            issue("method_missing", f"Unavailable method {ref.id}@{ref.version}", "unresolved")
            return None
        if registered is None or registered.state != "accepted":
            issue("method_pending", f"Implementation not accepted: {ref.id}@{ref.version}", "unresolved")
        if spec.implementation and any(name not in registry.runtime_checks for name in spec.validation_conditions):
            issue("runtime_validator_missing", "Trusted runtime validators must be loaded for " + ref.id, "unresolved")
        if any(dtype not in PROTOTYPE_TYPES for dtype in list(spec.outputs.values()) + list(spec.inputs.values())):
            issue("method_types", f"Unsupported generator types: {ref.id}", "unresolved")
        for resource_id in spec.resources:
            if resource_id not in resources:
                issue("resource_missing", resource_id, "unresolved")
        for error in parameter_errors({k: p.value for k, p in parameters.items()}, spec.parameter_schema):
            issue("parameters", error)
        if output_type and spec.outputs.get(output_field) != output_type:
            issue("method_output", ref.id)
        return spec
    supplied_outputs = {out for d in proposal.dependencies for out in d.outputs}
    for fact in table.facts:
        if fact.predicate.endswith("formula") and fact.evidence.origin in ("schema_explicit", "ontology_explicit"):
            if not any(op.kind == "formula" and op.expression and asdict(op.expression) == fact.value for op in proposal.dependencies):
                issue("explicit_formula_missing", "An explicit formula cannot be replaced by independent sampling: " + fact.evidence.source)
    for key, definition in definitions.items():
        from .value_rules import constraint_errors, decimal_grid
        from .unit_rules import unit_metadata
        if definition.canonical_unit is not None and unit_metadata(definition.canonical_unit, definition.dtype)["status"] != "registered":
            issue("unit_metadata_unverified", definition.id + ": canonical_unit is unverified metadata, not a validated physical unit", "warning")
        for message in constraint_errors(definition):
            issue("constraints", definition.id + ": " + message)
        if definition.method and definition.method.id == "sample_decimal":
            try:
                decimal_grid({k: p.value for k, p in definition.parameters.items()})
            except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                issue("decimal_grid", definition.id + ": " + str(exc))
        from .variations import variation_errors
        for message in variation_errors(definition, registry):
            issue("variation", definition.id + ": " + message)
        for variation in definition.allowed_variations:
            evidence(variation.evidence)
            for parameter in variation.parameters.values():
                evidence(parameter.evidence)
        if definition.dtype not in PROTOTYPE_TYPES:
            issue("unsupported_type", f"Contract {definition.id} uses unsupported type {definition.dtype}", "unresolved")
        issues.extend(profile_issues(definition))
        if not definition.category.strip():
            issue("category", definition.id)
        reused_definition = key in {(r.id, r.version) for r in proposal.reused}
        if definition.generation:
            profile = definition.generation
            for parameter in (profile.distribution.family, profile.pattern, profile.nulls, profile.duplicates,
                              profile.cardinality, profile.dependencies, profile.domain_rationale):
                if not reused_definition or parameter.evidence.origin in ("llm_proposed", "policy_default"):
                    evidence(parameter.evidence)
            for fact in facts:
                matching = [c for c in columns.values() if c.identity and identity_key(c.identity) == identity_key(definition.identity) and fact in c.facts]
                if matching and fact.predicate in ("distribution_family", "value_pattern", "null_rate"):
                    supplied = {"distribution_family": profile.distribution.family.value,
                                "value_pattern": profile.pattern.value,
                                "null_rate": profile.nulls.value.get("rate") if isinstance(profile.nulls.value, dict) else None}
                    if supplied[fact.predicate] != fact.value:
                        issue("explicit_generation_fact", f"Changed explicit {fact.predicate} for {definition.id}")
            known_ids = {contract_id(c.identity) for c in columns.values() if c.identity}
            known_ids.update(d.id for d in registry.data.contracts)
            declared_inputs = set()
            for dependency in profile.dependencies.value if isinstance(profile.dependencies.value, list) else []:
                if not isinstance(dependency, dict) or not isinstance(dependency.get("inputs"), list) or any(not isinstance(v, str) for v in dependency.get("inputs", [])):
                    issue("profile_dependency", "Profile dependencies need structured canonical input IDs")
                    continue
                declared_inputs.update(dependency["inputs"])
                if not set(dependency["inputs"]) <= known_ids:
                    issue("profile_dependency", definition.id)
            if not set(profile.distribution.conditioning) <= known_ids:
                issue("profile_conditioning", definition.id)
            outputs = [b.column_id for b in proposal.bindings if (b.contract.id, b.contract.version) == key]
            dependent_ops = [op for op in proposal.dependencies if set(op.outputs) & set(outputs) and op.kind in (
                "formula", "conditional", "aggregate", "joint", "temporal", "representation", "determinant_sample")]
            actual_inputs = {contract_id(columns[c].identity) for op in dependent_ops for c in op.inputs if c in columns and columns[c].identity}
            if proposal.planning.get("shared_plan") is not None:
                actual_inputs.update(contract_id(columns[c].identity) for output in outputs for c in shared_dependency_inputs.get(output, []) if columns[c].identity)
                actual_inputs.discard(definition.id)
            if (dependent_ops or not reused_definition) and declared_inputs != actual_inputs:
                issue("profile_dependency", f"Canonical dependency inputs disagree with table operations: {definition.id}")
            if not reused_definition and not set(profile.distribution.conditioning) <= actual_inputs:
                issue("profile_conditioning", f"Conditioning requires an executable dependency operation: {definition.id}")
        for parameter in list(definition.parameters.values()) + list(definition.constraints.values()):
            if not reused_definition or parameter.evidence.origin in ("llm_proposed", "policy_default"):
                evidence(parameter.evidence)
        if definition.reproducibility != "entity_key_seed_method_version":
            issue("reproducibility", definition.id)
        constrained = definition.constraints
        if any(name in constrained and type(constrained[name].value) is not bool for name in ("unique", "nullable")):
            issue("constraints", f"unique/nullable must be boolean: {definition.id}")
        try:
            params = {k: p.value for k, p in definition.parameters.items()}
            if "min" in params and "max" in params and Decimal(str(params["min"])) > Decimal(str(params["max"])):
                issue("bounds", definition.id)
            if "min" in constrained and "max" in constrained and bound_value(definition.dtype, constrained["min"].value) > bound_value(definition.dtype, constrained["max"].value):
                issue("bounds", definition.id)
            for name in ("min", "max"):
                parameter_name = {"min": "start", "max": "end"}[name] if definition.dtype in ("date", "datetime") else name
                if name in constrained:
                    bound_value(definition.dtype, constrained[name].value)
                if name in constrained and parameter_name in params:
                    actual, bound = bound_value(definition.dtype, params[parameter_name]), bound_value(definition.dtype, constrained[name].value)
                    if (name == "min" and actual < bound) or (name == "max" and actual > bound):
                        issue("bounds", f"Method parameters violate {name}: {definition.id}")
        except (InvalidOperation, TypeError, ValueError, OverflowError):
            issue("bounds", f"Invalid bounds for {definition.dtype}: {definition.id}")
        bindings = [b for b in proposal.bindings if (b.contract.id, b.contract.version) == key]
        needs_generator = any(b.role in ("base", "conditional") and b.column_id not in supplied_outputs for b in bindings)
        # A reference binding cannot introduce an incomplete canonical definition
        # that would later prevent the source entity from obtaining a generator.
        # Committed derived attributes are supplied by their source operations,
        # including aggregates. A lookup must not invent an independent sampler.
        referenced_derived = reused_definition and definition.generation and definition.generation.distribution.family.value in ("derived", "joint", "conditional", "temporal", "representation")
        needs_generator = needs_generator or (any(b.role == "reference" for b in bindings) and not referenced_derived)
        if definition.method or needs_generator:
            spec = method_for(definition.method, definition.parameters, definition.dtype, definition.output_field)
            if definition.method and definition.method.id.startswith("sample_resource_"):
                try:
                    from .vocabularies import sample_resource
                    parameters = {k: p.value for k, p in definition.parameters.items()}
                    resource = registry.vocabulary(parameters["resource_id"], parameters["resource_version"])
                    if resource is None or resource.fields.get(parameters["field"]) != definition.dtype:
                        raise ValueError("Resource field type/reference does not match contract")
                    sample_resource(registry, parameters, [1], {"seed": 0})
                except (ValueError, KeyError, TypeError) as exc:
                    issue("resource_contract", str(exc))
            if spec and spec.inputs and needs_generator:
                issue("method_inputs", f"Conditional method needs an operation with inputs: {definition.id}")
        for binding in bindings:
            if binding.role in ("derived", "conditional", "representation") and binding.column_id not in supplied_outputs:
                issue("dependency_missing", binding.column_id)
            if binding.role == "reference" and binding.column_id in columns and not columns[binding.column_id].foreign_table:
                if not binding.entity_path or binding.column_id not in supplied_outputs:
                    issue("lookup_missing", binding.column_id)
    from .population_config import scalar_reference_path, validate_membership, validate_reference_membership
    for column_id, rule in proposal.memberships.items():
        if column_id not in relevant_ids or not columns[column_id].foreign_table:
            issue("membership", "Membership must name a local FK: " + column_id)
        try:
            validate_membership(rule, registry)
            if column_id in columns:
                validate_reference_membership(columns[column_id], rule)
        except ValueError as exc:
            issue("membership", column_id + ": " + str(exc))
        for parameter in rule.parameters.values():
            evidence(parameter.evidence)
    graph = nx.DiGraph()
    graph.add_nodes_from(columns)
    joint_owner = {c: c for c in columns}
    if proposal.planning.get("shared_plan") is not None:
        try:
            for group in normalized_groups:
                joint_owner.update({c: group["id"] for c in group["outputs"]})
            graph.add_edges_from((key, output) for output, inputs in shared_dependency_inputs.items() for key in inputs)
        except (ValueError, KeyError) as exc:
            issue("shared_dependency", str(exc))
    writers, operation_ids = {}, set()
    for operation in proposal.dependencies:
        evidence(operation.evidence)
        for parameter in operation.parameters.values():
            evidence(parameter.evidence)
        if operation.id in operation_ids or not operation.outputs:
            issue("operation_id", operation.id)
        operation_ids.add(operation.id)
        if len(set(operation.inputs)) != len(operation.inputs) or len(set(operation.outputs)) != len(operation.outputs):
            issue("operation_ports", operation.id)
        if not set(operation.outputs) <= relevant_ids:
            issue("operation_scope", operation.id)
        if not set(operation.inputs + operation.outputs) <= set(columns):
            issue("operation_reference", operation.id)
            continue
        if not set(operation.input_paths) <= set(operation.inputs):
            issue("operation_input_path", operation.id + ": path for non-input")
        column_owners = {c.id: t.id for t in bundle.tables for c in t.columns}
        for source, path in operation.input_paths.items():
            try:
                owner, _ = scalar_reference_path(table.id, path, columns, column_owners)
            except (ValueError, KeyError):
                issue("operation_input_path", operation.id + ": invalid scalar FK path")
                continue
            if owner != column_owners.get(source):
                issue("operation_input_path", operation.id + ": wrong endpoint")
        for out in operation.outputs:
            if out in writers:
                issue("multiple_writers", out)
            writers[out] = operation.id
        if operation.kind == "formula":
            if operation.scope != "row" or operation.expression is None:
                issue("formula", operation.id)
            else:
                try:
                    if operation.evidence.origin in ("schema_explicit", "ontology_explicit"):
                        formula_facts = [f for f in facts if f.evidence.source == operation.evidence.source
                                         and f.predicate.endswith("formula")]
                        if not formula_facts:
                            issue("explicit_rule_unverified", operation.id, "unresolved")
                        elif not any(f.value == asdict(operation.expression) for f in formula_facts):
                            issue("explicit_formula", "Formula differs from its supplied definition")
                    if set(expression_columns(operation.expression)) != set(operation.inputs):
                        issue("expression_inputs", operation.id)
                    if any(columns[c].dtype not in ("integer", "decimal", "number") for c in operation.inputs + operation.outputs):
                        issue("formula_types", operation.id)
                    units = {columns[c].identity.context.get("unit") for c in operation.inputs if columns[c].identity}
                    if operation.expression.op in ("add", "subtract") and None not in units and len(units) > 1:
                        issue("units", operation.id)
                    if operation.expression.op in ("add", "subtract"):
                        canonical_units = set()
                        for c in operation.inputs + operation.outputs:
                            column_definition = registry.find(columns[c].identity) if columns[c].identity else None
                            local_binding = binding_map.get(c)
                            if local_binding:
                                column_definition = definitions.get((local_binding.contract.id, local_binding.contract.version))
                            if column_definition and column_definition.canonical_unit:
                                canonical_units.add(column_definition.canonical_unit)
                        if len(canonical_units) > 1:
                            issue("units", "Arithmetic requires compatible canonical units: " + operation.id)
                    if any(columns[c].dtype == "decimal" for c in operation.outputs):
                        scale = operation.parameters.get("scale")
                        if operation.rounding not in ROUNDING or scale is None or type(scale.value) is not int or not 0 <= scale.value <= 8:
                            issue("rounding", operation.id)
                except ValueError as exc:
                    issue("expression", str(exc))
        elif operation.kind == "aggregate":
            if operation.scope != "cross_table" or operation.source_table not in tables or not operation.group_keys or operation.phase != "after_source_population":
                issue("aggregate_scope", operation.id)
            else:
                from .aggregation import grouping
                for key in operation.group_path or operation.group_keys:
                    candidate = columns.get(key)
                    if candidate is not None and candidate.foreign_table and candidate.foreign_column not in columns:
                        issue("foreign_endpoint", candidate.id)
                try:
                    grouping(operation, columns, column_owners, table.id)
                except (ValueError, KeyError) as exc:
                    issue("aggregate_reference", str(exc))
                source_cols = {c.id for c in tables[operation.source_table].columns}
                if not set(operation.inputs + operation.group_keys) <= source_cols:
                    issue("aggregate_source", operation.id)
                if set(operation.inputs) & set(operation.outputs):
                    issue("aggregate_phase", "An aggregate cannot read its own output")
                function = operation.parameters.get("function")
                if function is None or function.value not in ("sum", "count", "min", "max", "mean"):
                    issue("aggregate_function", operation.id)
                elif function.value in ("sum", "mean") and any(columns[c].dtype not in ("integer", "decimal", "number") for c in operation.inputs + operation.outputs):
                    issue("aggregate_types", operation.id)
        elif operation.kind == "lookup":
            if operation.scope != "entity" or not operation.inputs:
                issue("lookup_scope", operation.id)
            for out in operation.outputs:
                if binding_map.get(out) is None or binding_map[out].role != "reference":
                    issue("lookup_role", out)
                elif columns[out].identity and not any(columns[c].identity and
                    identity_key(columns[c].identity) == identity_key(columns[out].identity) for c in operation.inputs):
                    issue("lookup_identity", out)
        else:
            spec = method_for(operation.method, operation.parameters)
            if operation.kind in ("conditional", "temporal", "representation", "determinant_sample") and (operation.scope not in ("row", "entity") or operation.phase != "entity_generation"):
                issue("operation_scope", operation.id)
            if operation.kind in ("conditional", "temporal", "determinant_sample") and not operation.inputs:
                issue("operation_inputs", "Input-dependent operation requires inputs: " + operation.id)
            if spec:
                if set(operation.output_fields) != set(operation.outputs) or set(operation.output_fields.values()) != set(spec.outputs):
                    issue("operation_output_mapping", operation.id)
                elif any(spec.outputs[operation.output_fields[c]] != columns[c].dtype for c in operation.outputs):
                    issue("operation_output_types", operation.id)
                if operation.kind == "determinant_sample":
                    if operation.input_fields or spec.inputs or not spec.id.startswith("sample_resource_"):
                        issue("invalid_determinant_sampling", operation.id)
                    elif spec.version == "2":
                        params = {k: p.value for k, p in operation.parameters.items()}
                        resource = registry.vocabulary(params.get("resource_id"), params.get("resource_version"))
                        output, fields = params.get("field"), params.get("key_fields")
                        declared = resource.dependencies.get(output) if resource and isinstance(output, str) else None
                        if (resource is None or not isinstance(output, str) or output not in resource.fields
                                or not isinstance(fields, list) or len(fields) != len(operation.inputs)
                                or any(not isinstance(field, str) for field in fields)
                                or len(set(fields)) != len(fields) or output in fields
                                or (declared and sorted(fields) != sorted(declared))
                                or (not declared and not (resource.records or resource.examples))
                                or any(c not in columns or columns[c].dtype != resource.fields.get(field)
                                       for c, field in zip(operation.inputs, fields))):
                            issue("invalid_determinant_mapping", "Inputs must match the declared typed vocabulary key: " + operation.id)
                        else:
                            from .vocabularies import determinant_mapping
                            try:
                                determinant_mapping(registry, resource, output, fields)
                            except (ValueError, KeyError) as exc:
                                issue("invalid_determinant_mapping", str(exc))
                elif set(operation.input_fields) != set(operation.inputs) or set(operation.input_fields.values()) != set(spec.inputs):
                    issue("operation_input_mapping", operation.id)
                elif any(spec.inputs[operation.input_fields[c]] != columns[c].dtype for c in operation.inputs):
                    issue("operation_input_types", operation.id)
        if operation.kind in ("joint", "conditional", "temporal", "representation", "determinant_sample"):
            if operation.kind == "joint" and operation.scope != "entity":
                issue("joint_scope", "Canonical joint records require entity scope")
            for output in operation.outputs:
                if operation.kind == "joint":
                    joint_owner[output] = operation.outputs[0]
                binding = binding_map.get(output)
                definition = definitions.get((binding.contract.id, binding.contract.version)) if binding else None
                if definition and ((operation.kind == "joint" and definition.joint_group != operation.id) or definition.method != operation.method
                    or definition.output_field != operation.output_fields.get(output)
                    or definition.parameters != operation.parameters):
                    issue("joint_contract" if operation.kind == "joint" else "operation_contract",
                          f"Canonical definition must preserve operation method/parameters/output: {output}")
        execution_inputs = set(operation.inputs)
        for path in operation.input_paths.values():
            execution_inputs.update(path)
        if operation.kind == "aggregate":
            from .aggregation import execution_inputs as aggregate_inputs
            try:
                execution_inputs.update(aggregate_inputs(operation, columns))
            except KeyError:
                issue("aggregate_reference", "Unknown grouping/filter column")
        for output in operation.outputs:
            if not execution_inputs <= set(columns):
                issue("operation_reference", "Unknown dependency path/filter input: " + operation.id)
            graph.add_edges_from((input_id, output) for input_id in execution_inputs if input_id in columns)
    # Explicit FK references are execution inputs even if omitted by the LLM.
    for c in table.columns:
        if c.foreign_column in columns:
            graph.add_edge(c.foreign_column, c.id)
    collapsed = nx.DiGraph()
    collapsed.add_nodes_from(joint_owner.values())
    for left, right in graph.edges:
        if joint_owner[left] != joint_owner[right]:
            collapsed.add_edge(joint_owner[left], joint_owner[right])
        elif left == right:
            issue("cycle", f"Self-dependent operation: {left}", "unresolved")
    order = []
    if not nx.is_directed_acyclic_graph(collapsed):
        for component in nx.strongly_connected_components(collapsed):
            if len(component) > 1:
                issue("cycle", f"Population strategy required for {sorted(component)}", "unresolved")
    else:
        relevant_nodes = set(relevant_ids)
        for c in relevant_ids:
            relevant_nodes.update(nx.ancestors(graph, c))
        for group in nx.lexicographical_topological_sort(collapsed):
            members = sorted(c for c, owner in joint_owner.items() if owner == group and c in relevant_nodes)
            if members:
                order.append(members)
    if assumptions_used and not proposal.assumptions:
        issue("assumptions_missing", "Synthetic choices need an assumptions summary")
    has_error = any(i.severity == "error" for i in issues)
    unresolved = any(i.severity == "unresolved" for i in issues)
    status = "failed" if has_error else "needs_resolution" if unresolved else "ready_with_assumptions" if assumptions_used or proposal.assumptions else "ready"
    return ValidationReport(status, issues, order, status in ("ready", "ready_with_assumptions"))


def check_feasibility(proposal: Proposal, registry: Registry, row_count: int) -> list[Issue]:
    """Runtime-only capacity checks. Does not involve the LLM or change contracts."""
    if type(row_count) is not int or row_count < 0:
        return [Issue("row_count", "Row count must be a nonnegative integer")]
    issues = []
    definitions = {(d.id, d.version): d for d in proposal.definitions}
    definitions.update({(ref.id, ref.version): registry.get(ref) for ref in proposal.reused})
    for binding in proposal.bindings:
        if binding.role == "reference":
            # Repeated child rows do not require new distinct parent values.
            # Source entity capacity is checked when its parent table is generated.
            continue
        definition = definitions.get((binding.contract.id, binding.contract.version))
        if not definition:
            continue
        unique = definition.constraints.get("unique")
        profile_unique = definition.generation and isinstance(definition.generation.duplicates.value, dict) and definition.generation.duplicates.value.get("policy") == "unique_per_entity"
        if not (unique and unique.value is True) and not profile_unique:
            continue
        capacity = None
        if definition.generation:
            capacity = definition.generation.cardinality.value.get("capacity")
        if definition.method:
            method = registry.method(definition.method)
            if method and method.spec.capacity is not None:
                capacity = method.spec.capacity if capacity is None else min(capacity, method.spec.capacity)
        enum = definition.constraints.get("enum")
        if enum and isinstance(enum.value, list):
            enum_capacity = len({repr(v) for v in enum.value})
            capacity = enum_capacity if capacity is None else min(capacity, enum_capacity)
        values = {k: p.value for k, p in definition.parameters.items()}
        if definition.method and definition.method.id in ("sample_date", "sample_datetime"):
            grid_capacity = temporal_grid(definition.dtype, values)[2]
            capacity = grid_capacity if capacity is None else min(capacity, grid_capacity)
        if definition.method and definition.method.id == "sample_boolean":
            bool_capacity = 2 if 0 < values["probability_true"] < 1 else 1
            capacity = bool_capacity if capacity is None else min(capacity, bool_capacity)
        if definition.dtype == "integer" and type(values.get("min")) is int and type(values.get("max")) is int:
            range_capacity = values["max"] - values["min"] + 1
            capacity = range_capacity if capacity is None else min(capacity, range_capacity)
        if capacity is not None and row_count > capacity:
            issues.append(Issue("finite_domain", f"{binding.column_id}: {row_count} distinct values exceeds capacity {capacity}"))
    return issues
