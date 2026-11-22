"""Group-wide structural coordinates for model-declared equivalent attributes."""
import networkx as nx


def align_group_keys(bundle, plan):
    from .dataset_intent import HumanReviewRequired
    from .shared_planning import handles
    attrs = handles(bundle)
    tables = {table.id: table for table in bundle.tables}
    by_id = {column.id: (table, column) for table in bundle.tables for column in table.columns}
    graph = nx.Graph()
    for relation in plan.relationships:
        if relation.kind == "keyed_reuse" and relation.source in attrs and relation.target in attrs:
            graph.add_edge(relation.source, relation.target)

    def routes(start):
        found, pending = {start: [[]]}, [(start, [], {start})]
        while pending:
            owner, path, visited = pending.pop()
            for column in sorted(tables[owner].columns, key=lambda c: c.id):
                if column.foreign_table not in tables or column.foreign_table in visited:
                    continue
                target = by_id.get(column.foreign_column)
                if target is None or not target[1].primary_key or target[1].dtype != column.dtype:
                    continue
                extended = path + [column.id]
                found.setdefault(column.foreign_table, []).append(extended)
                if sum(len(paths) for paths in found.values()) > 2048:
                    raise ValueError("Too many structural alignment paths; provide explicit keys")
                pending.append((column.foreign_table, extended, visited | {column.foreign_table}))
        return found

    route_cache = {}
    for component in nx.connected_components(graph):
        relations = [r for r in plan.relationships if r.kind == "keyed_reuse" and r.source in component]
        # Complete explicit coordinates remain authoritative, including distinct
        # entity roles within one table. Prepared path metadata also stays intact.
        if all(r.source_key and r.target_key for r in relations):
            continue
        constraints = {}
        for rel in relations:
            for handle, key in ((rel.source, rel.source_key), (rel.target, rel.target_key)):
                if key is not None:
                    constraints.setdefault(handle, set()).add(key)
        if any(len(keys) != 1 for keys in constraints.values()):
            raise ValueError("Explicit equivalence keys conflict within the group")
        owners = {attrs[handle][0].id for handle in component}
        for owner in owners:
            if owner not in route_cache:
                route_cache[owner] = routes(owner)
        common = set.intersection(*(set(route_cache[owner]) for owner in owners))
        candidates = []
        for anchor in sorted(common):
            pks = [column for column in tables[anchor].columns if column.primary_key]
            if len(pks) != 1:
                continue
            bindings, cost = {}, 0
            for handle in sorted(component):
                owner = attrs[handle][0]
                options = []
                for path in route_cache[owner.id][anchor]:
                    local = by_id[path[0]][1] if path else pks[0]
                    key = owner.name + "." + local.name
                    if handle not in constraints or key in constraints[handle]:
                        options.append((key, path))
                if len(options) != 1:
                    break  # Multiple roles/paths need semantic clarification.
                key, path = options[0]
                bindings[handle] = (key, [by_id[col][0].name + "." + by_id[col][1].name for col in path])
                cost += len(path)
            if len(bindings) == len(component):
                candidates.append((cost, anchor, pks[0], bindings))
        if not candidates:
            raise HumanReviewRequired(["Keyed reuse needs explicit source and target keys: no unambiguous common structural coordinate for " + ", ".join(sorted(component))])
        best = min(candidate[0] for candidate in candidates)
        candidates = [candidate for candidate in candidates if candidate[0] == best]
        if len(candidates) != 1:
            raise HumanReviewRequired(["Ambiguous group alignment anchor; provide explicit source and target keys"])
        _, anchor, pk, bindings = candidates[0]
        target = tables[anchor].name + "." + pk.name
        for rel in relations:
            rel.source_key, rel.source_key_path = bindings[rel.source]
            rel.target_key, rel.target_key_path = bindings[rel.target]
            rel.alignment_target = target


def binding_inputs(member):
    return set(member.get("key_path", [])) | ({member.get("key_target")} if member.get("key_target") else set()) | (
        {member["key_column"]} if member["key_column"] else set())


def resolved_key(member, row, parents, store, columns):
    path = member.get("key_path", [])
    for column_id in path[:-1]:
        pointer = parents.get(column_id)
        if pointer is None:
            raise ValueError("Null/missing structural alignment pointer: " + column_id)
        row, parents = store.additional_parent(columns[column_id].foreign_table, pointer)
    column = path[-1] if path else member["key_column"]
    return row[column] if column else None


def validate_binding(member, columns, owners):
    owner = member["table_id"]
    path, target = member.get("key_path", []), member.get("key_target")
    if not path:
        if member["key_column"] and owners.get(member["key_column"]) != owner:
            raise ValueError("Alignment key is not local to its occurrence")
        if target and target != member["key_column"]:
            raise ValueError("An alignment target in another coordinate system needs a structural path")
        return
    if member["key_column"] != path[0]:
        raise ValueError("Alignment path must start with its local determinant")
    for column in path:
        if column not in columns or owners[column] != owner or not columns[column].foreign_table:
            raise ValueError("Invalid structural alignment path")
        referenced = columns.get(columns[column].foreign_column)
        if referenced is None or not referenced.primary_key or referenced.dtype != columns[column].dtype:
            raise ValueError("Structural alignment path needs compatible PK/FK types")
        owner = columns[column].foreign_table
    if target not in columns or owners[target] != owner or columns[path[-1]].foreign_column != target:
        raise ValueError("Alignment path does not reach the shared key")
