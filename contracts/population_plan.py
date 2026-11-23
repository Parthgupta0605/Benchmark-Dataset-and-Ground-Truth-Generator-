"""Dataset-wide shared operation planning and compatible legacy table plans."""
import networkx as nx


def reference_sources(bundle, bindings):
    tables = {t.id: t for t in bundle.tables}
    sources = {}
    for table in bundle.tables:
        for column in table.columns:
            binding = bindings[column.id]
            if column.foreign_table:
                sources[column.id] = column.foreign_column
            elif binding.entity_path:
                owner = table
                for prop in binding.entity_path:
                    paths = [c for c in owner.columns if c.foreign_table and c.entity_path == [prop]]
                    if len(paths) != 1:
                        raise ValueError("Missing/ambiguous relationship for " + column.id + ": " + prop)
                    owner = tables[paths[0].foreign_table]
                matches = [c.id for c in owner.columns if bindings[c.id].contract == binding.contract and not bindings[c.id].entity_path]
                if len(matches) != 1:
                    raise ValueError("Inherited source must have one compatible canonical contract, entity and observation context: " + column.id)
                sources[column.id] = matches[0]
    return sources


def build_plan(bundle, proposals, bindings):
    proposals = list(proposals)
    from .population_config import scalar_reference_path
    from .shared_planning import plan_from_proposals
    shared = plan_from_proposals(proposals)
    tables = {t.id: t for t in bundle.tables}
    columns = {c.id: c for t in bundle.tables for c in t.columns}
    owner = {c.id: t.id for t in bundle.tables for c in t.columns}
    reverse_fks = {fk for proposal in proposals for op in proposal.dependencies
                   for path in op.input_paths.values()
                   for fk in scalar_reference_path(proposal.table_id, path, columns, owner)[1]}
    if shared is not None or reverse_fks:
        from .generation_groups import compile_group_plan
        plan = compile_group_plan(bundle, proposals, bindings, shared)
        if reverse_fks:
            plan["reverse_reference_columns"] = sorted(reverse_fks)
        return plan
    sources = reference_sources(bundle, bindings)
    graph = nx.DiGraph()
    graph.add_nodes_from(columns)
    from .shared_runtime import shared_edges
    graph.add_edges_from(shared_edges(bundle, proposals))
    operations = {}
    writers = {}
    for proposal in proposals:
        for op in proposal.dependencies:
            token = (proposal.table_id, op.id)
            operations[token] = op
            for output in op.outputs:
                writers[output] = token
            if op.kind == "aggregate":
                from .aggregation import grouping, execution_inputs
                grouping(op, columns, owner, proposal.table_id)
                # Grouped source fields, rather than an entire source table, determine readiness.
                inputs = sorted(execution_inputs(op, columns))
            else:
                inputs = op.inputs
            graph.add_edges_from((i, o) for i in inputs for o in op.outputs if i != o or op.kind != "joint")
            for path in op.input_paths.values():
                graph.add_edges_from((fk, o) for fk in path for o in op.outputs)
    graph.add_edges_from((source, column) for column, source in sources.items())
    for table in bundle.tables:
        for c in table.columns:
            for prop in bindings[c.id].entity_path:
                graph.add_edges_from((f.id, c.id) for f in table.columns if f.foreign_table and f.entity_path == [prop] and f.id != c.id)
    # A joint operation is an atomic writer; its outputs must not depend on one another.
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Cyclic column dependencies require an explicit strategy: " + str(nx.find_cycle(graph)))
    deferred = {o for op in operations.values() if op.kind == "aggregate" for o in op.outputs}
    while True:
        expanded = deferred | {d for c in deferred for d in nx.descendants(graph, c)}
        for op in operations.values():
            if set(op.outputs) & expanded:
                expanded.update(op.outputs)
        if expanded == deferred:
            break
        deferred = expanded
    if any(columns[c].primary_key or columns[c].foreign_table for c in deferred):
        raise ValueError("Deferred aggregates cannot determine PK/FK membership")
    table_graph = nx.DiGraph()
    table_graph.add_nodes_from(tables)
    for c in columns.values():
        if c.foreign_table:
            table_graph.add_edge(c.foreign_table, owner[c.id])
    for left, right in graph.edges:
        if right not in deferred and owner[left] != owner[right]:
            table_graph.add_edge(owner[left], owner[right])
    if not nx.is_directed_acyclic_graph(table_graph):
        raise ValueError("Cyclic table dependencies require an explicit population strategy: " + str(nx.find_cycle(table_graph)))
    steps, emitted = {t: [] for t in tables}, set()
    for c in nx.lexicographical_topological_sort(graph):
        token = writers.get(c)
        if token and token in emitted:
            continue
        if token:
            emitted.add(token)
            op = operations[token]
            if not all(i not in op.outputs for i in op.inputs):
                raise ValueError("Operation reads its own output: " + op.id)
            item = {"kind": op.kind, "operation": op.id, "inputs": op.inputs, "outputs": op.outputs,
                    "phase": "deferred" if any(o in deferred for o in op.outputs) else "base"}
        else:
            item = {"kind": "inherited" if c in sources else "independent", "outputs": [c],
                    "inputs": [sources[c]] if c in sources else [], "phase": "deferred" if c in deferred else "base"}
        steps[owner[c]].append(item)
    return {"table_order": list(nx.lexicographical_topological_sort(table_graph)), "steps": steps,
            "deferred_columns": sorted(deferred), "sources": sources,
            "column_order": list(nx.lexicographical_topological_sort(graph))}
