"""Normalize model-declared relationships into atomic, dataset-wide generators.

Equivalence is not a source-value dependency. Its members consume aligned keys
and one reusable generator. Overlap is a support constraint, never equivalence.
"""
import hashlib

import networkx as nx

from .models import to_json
from .shared_planning import handles

GROUP_COMPILER_VERSION = "5"


def generation_groups(bundle, shared):
    attrs = handles(bundle)
    assignments = {a.target: a for a in shared.assignments}
    selections, equivalence = nx.Graph(), nx.Graph()
    local_groups, determinants, alignments = {}, {}, {}
    for a in shared.assignments:
        selections.add_node(a.target)
        equivalence.add_node(a.target)
        local_groups.setdefault((attrs[a.target][0].id, a.group), []).append(a.target)
    for members in local_groups.values():
        selections.add_edges_from((members[0], member) for member in members[1:])
    for rel in shared.relationships:
        if rel.kind != "keyed_reuse":
            continue
        selections.add_edge(rel.source, rel.target)
        equivalence.add_edge(rel.source, rel.target)
        for value, key, path in ((rel.source, rel.source_key, rel.source_key_path), (rel.target, rel.target_key, rel.target_key_path)):
            previous = determinants.get(value)
            if previous is not None and previous != key:
                raise ValueError("One equivalent occurrence has conflicting determinant keys: " + value)
            determinants[value] = key
            coordinate = (path, rel.alignment_target)
            if value in alignments and alignments[value] != coordinate:
                raise ValueError("One equivalent occurrence has conflicting alignment paths: " + value)
            alignments[value] = coordinate
    groups = []
    for connected in sorted(nx.connected_components(selections), key=lambda members: sorted(members)):
        seeds = [assignments[h] for h in sorted(connected) if h in assignments]
        if not seeds:
            raise ValueError("An equivalence group needs a resource-backed generation law")
        anchor = seeds[0]
        signature = (anchor.resource_id, anchor.resource_version, anchor.weights)
        if any((a.resource_id, a.resource_version, a.weights) != signature for a in seeds):
            details = ", ".join(sorted(h + "=" + assignments[h].resource_id + "@" +
                assignments[h].resource_version + "." + assignments[h].field for h in connected if h in assignments))
            raise ValueError("Keyed reuse pulls incompatible local resource groups together for " +
                ", ".join(sorted(connected)) +
                "; all keyed endpoints must share one canonical resource/version/field/weight law (" + details +
                "). Keep the key and dependent value together on the source resource; isolate only unrelated local fields.")
        fields = {}
        for component in nx.connected_components(equivalence.subgraph(connected)):
            choices = {assignments[h].field for h in component if h in assignments}
            if len(choices) != 1:
                raise ValueError("Equivalent outputs need one compatible resource field")
            for h in component:
                fields[h] = next(iter(choices))
        keyed = any(h in determinants for h in connected)
        if keyed and any(a.null_rate for a in seeds):
            raise ValueError("Equivalent canonical assignments must be nonnull")
        # Tuple fields share a coordinate, while different occurrences/roles in
        # one table may use different keys within the same equivalence group.
        local_keys = dict(determinants)
        local_alignments = dict(alignments)
        for local_members in local_groups.values():
            if not set(local_members) & connected:
                continue
            keys = {determinants[h] for h in local_members if h in determinants}
            if len(keys) > 1:
                raise ValueError("A joint selection group has conflicting local entity keys")
            if keys:
                local_keys.update({h: next(iter(keys)) for h in local_members})
                paths = {to_json(alignments[h]) for h in local_members if h in alignments}
                if len(paths) > 1:
                    raise ValueError("A joint selection group has conflicting entity paths")
                if paths:
                    coordinate = next(alignments[h] for h in local_members if h in alignments)
                    local_alignments.update({h: coordinate for h in local_members})
        members = []
        for h in sorted(connected):
            table, column = attrs[h]
            key = local_keys.get(h)
            if key in connected:
                raise ValueError("A generation group cannot generate its own determinant")
            a = assignments.get(h)
            path, target = local_alignments.get(h, ([], None))
            members.append({"handle": h, "column_id": column.id, "table_id": table.id,
                "field": fields[h], "key_column": attrs[key][1].id if key else None,
                "key_path": [attrs[part][1].id for part in path],
                "key_target": attrs[target][1].id if target else attrs[key][1].id if key else None,
                "anchor": bool(a and a.anchor),
                "null_rate": a.null_rate if a else 0,
                "unique": (a.unique if a else anchor.unique) or any(f.predicate == "unique" and f.value is True for f in column.facts)})
        identifier = "group_" + hashlib.sha256(to_json([GROUP_COMPILER_VERSION,
            sorted(attrs[h][1].id for h in connected), signature,
            [[m["column_id"], m["key_column"], m["key_path"], m["key_target"]] for m in members]]).encode()).hexdigest()[:24]
        from .entity_alignment import binding_inputs, validate_binding
        columns = {column.id: column for _, column in attrs.values()}
        owners = {column.id: table.id for table, column in attrs.values()}
        for member in members:
            validate_binding(member, columns, owners)
        groups.append({"id": identifier, "kind": "equivalent_values" if keyed else "joint_resource",
            "resource_id": anchor.resource_id, "resource_version": anchor.resource_version,
            "weights": anchor.weights, "members": members,
            "anchor_columns": [m["column_id"] for m in members if m["anchor"]],
            "inputs": sorted(set().union(*(binding_inputs(m) for m in members))),
            "outputs": [m["column_id"] for m in members],
            "selection_groups": [list(g) for g, hs in sorted(local_groups.items()) if set(hs) & connected],
            "relationships": sorted(r.id for r in shared.relationships if r.kind == "keyed_reuse" and r.source in connected),
            "canonical_retention": "batch_only", "generator_version": GROUP_COMPILER_VERSION})
    return groups


def compile_group_plan(bundle, proposals, bindings, shared):
    from .population_plan import reference_sources
    tables = {t.id: t for t in bundle.tables}
    columns = {c.id: c for t in bundle.tables for c in t.columns}
    owners = {c.id: t.id for t in bundle.tables for c in t.columns}
    sources = reference_sources(bundle, bindings)
    groups = generation_groups(bundle, shared) if shared is not None else []
    relationships = shared.relationships if shared is not None else []
    units, writers = {}, {}

    def add(unit):
        if unit["id"] in units or any(c in writers for c in unit["outputs"]):
            raise ValueError("Multiple generation operations write the same column")
        if not set(unit["inputs"] + unit["outputs"]) <= set(columns):
            raise ValueError("Unknown operation column")
        if set(unit["inputs"]) & set(unit["outputs"]):
            raise ValueError("A generation operation consumes its own output")
        units[unit["id"]] = unit
        writers.update({c: unit["id"] for c in unit["outputs"]})

    for group in groups:
        add({"id": group["id"], "kind": "generation_group", "group": group["id"],
            "inputs": group["inputs"], "outputs": group["outputs"], "phase": "base"})
    for proposal in proposals:
        for op in proposal.dependencies:
            # Structural lookups may be explicit operations or implicit bindings.
            inputs = set(op.inputs)
            for path in op.input_paths.values():
                inputs.update(path)
            if op.kind == "aggregate":
                from .aggregation import grouping, execution_inputs
                grouping(op, columns, owners, proposal.table_id)
                inputs.update(execution_inputs(op, columns))
            add({"id": "operation:" + proposal.table_id + ":" + op.id,
                "kind": op.kind, "table_id": proposal.table_id, "operation": op.id,
                "inputs": sorted(inputs), "outputs": list(op.outputs),
                "phase": "after_source_population" if op.kind == "aggregate" else "base"})
    for c in sorted(columns):
        if c in writers:
            continue
        inputs = {sources[c]} if c in sources else set()
        if c in sources:
            owner = tables[owners[c]]
            for prop in bindings[c].entity_path:
                matches = [fk for fk in owner.columns if fk.foreign_table and fk.entity_path == [prop]]
                if len(matches) != 1:
                    raise ValueError("Ambiguous inherited generation path: " + c)
                if matches[0].id != c:
                    inputs.add(matches[0].id)
                owner = tables[matches[0].foreign_table]
        add({"id": "column:" + c, "kind": "inherited" if c in sources else "independent",
            "table_id": owners[c], "inputs": sorted(inputs), "outputs": [c], "phase": "base"})
    attrs = handles(bundle)
    for rel in relationships:
        if rel.kind != "value_overlap":
            continue
        identifier = "support:" + rel.id
        units[identifier] = {"id": identifier, "kind": "overlap_support", "relationship": rel.id,
            "inputs": [], "outputs": [], "phase": "preparation"}
    graph = nx.DiGraph()
    graph.add_nodes_from(units)
    for unit in units.values():
        graph.add_edges_from((writers[c], unit["id"]) for c in unit["inputs"])
    for rel in relationships:
        if rel.kind == "value_overlap":
            graph.add_edges_from(("support:" + rel.id, writers[attrs[h][1].id]) for h in (rel.source, rel.target))
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Cyclic generation-group dependencies require an explicit joint method: " + str(nx.find_cycle(graph)))
    membership = nx.DiGraph()
    membership.add_nodes_from(tables)
    membership.add_edges_from((c.foreign_table, owners[c.id]) for c in columns.values() if c.foreign_table)
    membership_order = list(nx.lexicographical_topological_sort(membership)) if nx.is_directed_acyclic_graph(membership) else sorted(membership.nodes)
    order = list(nx.lexicographical_topological_sort(graph))
    deferred = {node for node in order if units[node]["kind"] == "aggregate"}
    deferred.update(d for node in list(deferred) for d in nx.descendants(graph, node))
    steps = {t: [] for t in tables}
    for identifier in order:
        unit = units[identifier]
        if identifier in deferred:
            unit["phase"] = "deferred"
        for table in sorted({owners[c] for c in unit["outputs"]}):
            steps[table].append(dict(unit, outputs=[c for c in unit["outputs"] if owners[c] == table]))
    return {"engine": "column_group_dag", "group_compiler_version": GROUP_COMPILER_VERSION,
        "execution_units": [units[node] for node in order], "generation_groups": groups,
        "dependency_edges": [list(edge) for edge in sorted(graph.edges)],
        "membership_order": membership_order,
        # Compatibility view for row membership, rendering and output assembly only.
        "table_order": membership_order, "steps": steps,
        "column_order": [c for node in order for c in units[node]["outputs"]],
        "deferred_columns": sorted(c for node in deferred for c in units[node]["outputs"]), "sources": sources}
