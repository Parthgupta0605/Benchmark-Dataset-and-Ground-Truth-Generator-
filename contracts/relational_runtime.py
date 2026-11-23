"""Disk-backed relationship witnesses and source-rule closure.

This is native relational generation, independent of optional assurance. It stores
entity references and edges, never copies a canonical attribute vocabulary.
"""
import csv
import hashlib
import json

from .dataset_intent import HumanReviewRequired
from .models import to_json
from .registry import atomic_json


def projection(bundle):
    return ((bundle.ontology_evidence or {}).get("mapping_policy", {}).get("relational_projection") or {})


def prepare_counts(spec, tables, counts, explicit):
    by_name = {table.name: table for table in tables.values()}
    for rule in spec.get("literal_keys", []):
        if "owner_table" not in rule:
            continue
        table, owner = by_name[rule["table"]], by_name[rule["owner_table"]]
        if table.id in explicit and counts[table.id] != counts[owner.id]:
            raise HumanReviewRequired(["Key witness rows must cover each materialized owner once: " + table.name])
        counts[table.id] = counts[owner.id]


def prepare_memberships(spec, store, tables, counts, explicit, seed, requested_rules=None):
    """Coordinate identity and edge endpoint pointers before generating values."""
    db = store.db
    # Accepted custom membership allocations must survive endpoint coordination.
    db.execute("CREATE TEMP TABLE owl_requested_memberships (fk TEXT,parent INTEGER,n INTEGER,PRIMARY KEY(fk,parent))")
    columns_by_id = {column.id: (table, column) for table in tables.values() for column in table.columns}
    for column_id in requested_rules or {}:
        table, _ = columns_by_id[column_id]
        path = '$.' + json.dumps(column_id)
        db.execute("INSERT INTO owl_requested_memberships SELECT ?,json_extract(parents,?),count(*) FROM rows WHERE tab=? GROUP BY json_extract(parents,?)",
                   (column_id, path, table.id, path))
    by_name = {table.name: table for table in tables.values()}
    entity_rules = {rule["table"]: rule for rule in spec["entities"]}
    entities = {by_name[name].id: rule for name, rule in entity_rules.items()}
    db.execute("CREATE TABLE owl_entity_rows (tab TEXT,n INTEGER,e TEXT,PRIMARY KEY(tab,n))")
    db.execute("CREATE INDEX owl_entity_identity ON owl_entity_rows(e,tab)")
    db.execute("CREATE TABLE owl_members (c TEXT,e TEXT,PRIMARY KEY(c,e)) WITHOUT ROWID")
    db.execute("CREATE INDEX owl_members_entity ON owl_members(e,c)")
    db.execute("CREATE TABLE owl_disjoint (a TEXT,b TEXT,PRIMARY KEY(a,b)) WITHOUT ROWID")
    db.executemany("INSERT OR IGNORE INTO owl_disjoint VALUES (?,?)",
                   [(x, y) for a, b in spec["disjoint"] for x, y in ((a, b), (b, a))])
    import networkx as nx
    hierarchy = nx.DiGraph(); hierarchy.add_nodes_from(entities)
    for table_id in entities:
        for column in tables[table_id].columns:
            if column.foreign_table in entities:
                hierarchy.add_edge(column.foreign_table, table_id)
    if not nx.is_directed_acyclic_graph(hierarchy):
        raise HumanReviewRequired(["Class identity component was not normalized before membership allocation"])
    supers = {iri: set(rule["class_iris"]) for rule in entities.values() for iri in rule["class_iris"]}
    for table_id in nx.topological_sort(hierarchy):
        rule, table = entities[table_id], tables[table_id]
        classes = set(rule["class_iris"])
        fks = [column for column in table.columns if column.foreign_table in entities]
        for column in fks:
            classes.update(supers[entities[column.foreign_table]["class_iri"]])
        for iri in rule["class_iris"]:
            supers[iri] = classes
        if fks:
            parent = next((column for column in fks if column.primary_key), fks[0])
            # Select a distinct parent cohort that does not violate any asserted
            # disjointness. This is key membership, not a scan of generated cells.
            placeholders = ",".join("?" for _ in classes)
            cursor = db.execute("SELECT r.n,r.e FROM owl_entity_rows r WHERE r.tab=? AND NOT EXISTS "
                "(SELECT 1 FROM owl_members m JOIN owl_disjoint d ON d.b=m.c "
                f"WHERE m.e=r.e AND d.a IN ({placeholders})) ORDER BY r.n", (parent.foreign_table, *sorted(classes)))
            for n in range(1, counts[table_id] + 1):
                candidate = cursor.fetchone()
                if candidate is None:
                    raise HumanReviewRequired(["Insufficient compatible parent identities for " + table.name +
                        "; adjust class population sizes or provide a membership policy"])
                parent_n, key = candidate
                _, pointers = store.get(table_id, n)
                pointers[parent.id] = parent_n
                for other in fks:
                    if other.id == parent.id:
                        continue
                    match = db.execute("SELECT n FROM owl_entity_rows WHERE tab=? AND e=? LIMIT 1", (other.foreign_table, key)).fetchone()
                    if match is None:
                        anchor_class = entities[parent.foreign_table]["class_iri"]
                        candidate = db.execute("SELECT r.n,r.e FROM owl_entity_rows r WHERE r.tab=? AND NOT EXISTS "
                            "(SELECT 1 FROM owl_members m WHERE m.e=r.e AND m.c=?) ORDER BY r.n LIMIT 1",
                            (other.foreign_table, anchor_class)).fetchone()
                        if candidate is None:
                            raise HumanReviewRequired(["Insufficient parent identities for the shared membership cohort: " + table.name])
                        other_n, previous_key = candidate
                        old_types = {row[0] for row in db.execute("SELECT c FROM owl_members WHERE e=?", (previous_key,))}
                        new_types = old_types | {row[0] for row in db.execute("SELECT c FROM owl_members WHERE e=?", (key,))} | classes
                        if any(a in new_types and b in new_types for a, b in spec["disjoint"]):
                            raise HumanReviewRequired(["Intersection identity cohort conflicts with class disjointness: " + table.name])
                        db.execute("UPDATE owl_entity_rows SET e=? WHERE e=?", (key, previous_key))
                        db.executemany("INSERT OR IGNORE INTO owl_members VALUES (?,?)", [(iri, key) for iri in old_types])
                        db.execute("DELETE FROM owl_members WHERE e=?", (previous_key,))
                        match = (other_n,)
                    pointers[other.id] = match[0]
                db.execute("UPDATE rows SET parents=? WHERE tab=? AND ordinal=?", (to_json(pointers), table_id, n))
                db.execute("INSERT INTO owl_entity_rows VALUES (?,?,?)", (table_id, n, key))
                db.executemany("INSERT OR IGNORE INTO owl_members VALUES (?,?)", [(iri, key) for iri in classes])
        else:
            for n in range(1, counts[table_id] + 1):
                key = to_json([table_id, n])
                db.execute("INSERT INTO owl_entity_rows VALUES (?,?,?)", (table_id, n, key))
                db.executemany("INSERT OR IGNORE INTO owl_members VALUES (?,?)", [(iri, key) for iri in classes])

    def belongs(key, expression):
        kind = expression["kind"]
        if kind == "named_class":
            return db.execute("SELECT 1 FROM owl_members WHERE c=? AND e=?", (expression["iri"], key)).fetchone() is not None
        if kind == "union":
            return any(belongs(key, part) for part in expression["members"])
        if kind == "intersection":
            return all(belongs(key, part) for part in expression["members"])
        return kind == "unspecified"

    db.execute("CREATE TABLE owl_choices (p TEXT,s TEXT,o TEXT,PRIMARY KEY(p,s)) WITHOUT ROWID")
    db.execute("CREATE INDEX owl_choice_target ON owl_choices(p,o)")
    inverse_graph = nx.Graph(); inverse_graph.add_edges_from(spec["inverses"])
    inclusion_graph = nx.DiGraph(); inclusion_graph.add_edges_from(spec["inclusions"])
    def axes(prop):
        states, pending = {(prop, 0)}, [(prop, 0)]
        while pending:
            current, parity = pending.pop()
            for other in inverse_graph.neighbors(current) if current in inverse_graph else []:
                state = other, 1 - parity
                if state not in states:
                    states.add(state); pending.append(state)
            for other in inclusion_graph.successors(current) if current in inclusion_graph else []:
                state = other, parity
                if state not in states:
                    states.add(state); pending.append(state)
        source_groups, target_groups = set(), set()
        for iri, direction in states:
            if iri in spec["functional"]:
                (source_groups if direction == 0 else target_groups).add("functional:" + iri)
            if iri in spec["inverse_functional"]:
                (target_groups if direction == 0 else source_groups).add("inverse_functional:" + iri)
        return sorted(source_groups), sorted(target_groups)
    def condition(expression, entity_column, parameters):
        if expression["kind"] == "named_class":
            parameters.append(expression["iri"])
            return f"EXISTS(SELECT 1 FROM owl_members m WHERE m.e={entity_column} AND m.c=?)"
        operator = " OR " if expression["kind"] == "union" else " AND "
        return "(" + operator.join(condition(part, entity_column, parameters) for part in expression["members"]) + ")"
    slots = spec["assertion_tables"]
    for slot_index, rule in enumerate(slots):
        table = by_name[rule["table"]]
        subject = next(column for column in table.columns if column.name == rule["subject_column"])
        target = next(column for column in table.columns if column.name == rule["object_column"])
        source_groups, target_groups = axes(rule["property_iri"])
        functional = bool(source_groups)
        db.execute("CREATE TEMP TABLE IF NOT EXISTS owl_slot_pairs (n INTEGER PRIMARY KEY,s INTEGER,o INTEGER)")
        db.execute("DELETE FROM owl_slot_pairs")
        pair_count = 0
        for source_n, source_key in db.execute("SELECT n,e FROM owl_entity_rows WHERE tab=? ORDER BY n", (subject.foreign_table,)):
            compatible = [i for i, candidate in enumerate(slots) if candidate["property_iri"] == rule["property_iri"]
                          and belongs(source_key, {"kind": "named_class", "iri": candidate["subject_class"]})]
            if functional and compatible:
                bucket = int(hashlib.sha256(to_json([seed, rule["property_iri"], source_key]).encode()).hexdigest(), 16) % len(compatible)
                if compatible[bucket] != slot_index:
                    continue
            restrictions = [item["target"] for item in spec["all_values"] if item["property_iri"] == rule["property_iri"]
                            and belongs(source_key, {"kind": "named_class", "iri": item["class_iri"]})]
            previous = {row[0] for group in source_groups for row in db.execute("SELECT o FROM owl_choices WHERE p=? AND s=?", (group, source_key))}
            if len(previous) > 1:
                raise HumanReviewRequired(["Competing functional relationship groups need a joint endpoint method: " + rule["property_iri"]])
            # Indexed reference selection avoids a Python scan of every target
            # for every source. No generated attribute values are retained.
            parameters = [target.foreign_table]
            filters = ["r.tab=?"]
            if previous:
                filters.append("r.e=?"); parameters.append(next(iter(previous)))
            for expression in restrictions:
                filters.append(condition(expression, "r.e", parameters))
            for group in target_groups:
                filters.append("NOT EXISTS(SELECT 1 FROM owl_choices q WHERE q.p=? AND q.s=r.e AND q.o<>?)")
                parameters.extend([group, source_key])
            offset = int(hashlib.sha256(to_json([seed, rule["property_iri"], source_key, "target"]).encode()).hexdigest(), 16) % max(1, counts[target.foreign_table]) + 1
            query = "SELECT r.n,r.e FROM owl_entity_rows r WHERE " + " AND ".join(filters)
            choice = db.execute(query + " AND r.n>=? ORDER BY r.n LIMIT 1", (*parameters, offset)).fetchone()
            if choice is None:
                choice = db.execute(query + " AND r.n<? ORDER BY r.n LIMIT 1", (*parameters, offset)).fetchone()
            if choice is None:
                continue
            target_n, target_key = choice
            for group in source_groups:
                db.execute("INSERT OR REPLACE INTO owl_choices VALUES (?,?,?)", (group, source_key, target_key))
            for group in target_groups:
                db.execute("INSERT OR REPLACE INTO owl_choices VALUES (?,?,?)", (group, target_key, source_key))
            pair_count += 1
            db.execute("INSERT INTO owl_slot_pairs VALUES (?,?,?)", (pair_count, source_n, target_n))
        requested = counts[table.id]
        if requested and not pair_count:
            if table.id in explicit:
                raise HumanReviewRequired(["No compatible endpoint witnesses for explicitly requested relationship rows: " + table.name])
            counts[table.id] = 0
            db.execute("DELETE FROM rows WHERE tab=?", (table.id,))
        else:
            for n in range(1, requested + 1):
                source_n, target_n = db.execute("SELECT s,o FROM owl_slot_pairs WHERE n=?", ((n - 1) % pair_count + 1,)).fetchone()
                _, pointers = store.get(table.id, n)
                pointers.update({subject.id: source_n, target.id: target_n})
                db.execute("UPDATE rows SET parents=? WHERE tab=? AND ordinal=?", (to_json(pointers), table.id, n))
    for rule in spec["literal_keys"]:
        if "owner_table" not in rule:
            continue
        table = by_name[rule["table"]]
        column = next(column for column in table.columns if column.name == rule["owner_column"])
        for n in range(1, counts[table.id] + 1):
            _, pointers = store.get(table.id, n)
            pointers[column.id] = n
            db.execute("UPDATE rows SET parents=? WHERE tab=? AND ordinal=?", (to_json(pointers), table.id, n))
    store._cached.cache_clear()
    for column_id in requested_rules or {}:
        table, _ = columns_by_id[column_id]
        path = '$.' + json.dumps(column_id)
        query = "SELECT json_extract(parents,?) AS parent,count(*) AS n FROM rows WHERE tab=? GROUP BY parent"
        changed = db.execute("SELECT parent,n FROM owl_requested_memberships WHERE fk=? EXCEPT " + query,
                             (column_id, path, table.id)).fetchone()
        if changed:
            raise HumanReviewRequired(["Source relationship constraints conflict with the accepted membership allocation for " + column_id])
    db.commit()


def materialize_views(bundle, stage, store, tables, chunk_size):
    spec = projection(bundle)
    if not spec:
        return None
    db, by_name = store.db, {table.name: table for table in tables.values()}
    db.execute("CREATE TABLE owl_edges (s TEXT,p TEXT,o TEXT,k TEXT,PRIMARY KEY(s,p,o,k)) WITHOUT ROWID")
    db.execute("CREATE INDEX owl_edges_property ON owl_edges(p,s,o,k)")
    db.execute("CREATE INDEX owl_edges_object ON owl_edges(o,p,s,k)")
    def entity(tab, n):
        return db.execute("SELECT e FROM owl_entity_rows WHERE tab=? AND n=?", (tab, n)).fetchone()[0]
    def add_edges(sql, parameters=()):
        before = db.total_changes
        db.execute("INSERT OR IGNORE INTO owl_edges " + sql, parameters)
        return db.total_changes - before
    for rule in spec["assertion_tables"]:
        table = by_name[rule["table"]]
        subject = next(column for column in table.columns if column.name == rule["subject_column"])
        target = next(column for column in table.columns if column.name == rule["object_column"])
        for batch in store.scan(table.id, chunk_size):
            db.executemany("INSERT OR IGNORE INTO owl_edges VALUES (?,?,?,?)", [
                (entity(subject.foreign_table, pointers[subject.id]), rule["property_iri"], entity(target.foreign_table, pointers[target.id]), "entity")
                for _, _, pointers, _ in batch])
    for table in tables.values():
        owner_rule = next((rule for rule in spec["literal_keys"] if rule["table"] == table.name and "owner_table" in rule), None)
        if table.id not in {by_name[rule["table"]].id for rule in spec["entities"]} and owner_rule is None:
            continue
        owner_column = next((column for column in table.columns if owner_rule and column.name == owner_rule["owner_column"]), None)
        for batch in store.scan(table.id, chunk_size):
            for n, _, pointers, visible in batch:
                owner_key = entity(owner_column.foreign_table, pointers[owner_column.id]) if owner_column else entity(table.id, n)
                for column in table.columns:
                    if not column.primary_key and not column.foreign_table and visible[column.id] is not None:
                        db.execute("INSERT OR IGNORE INTO owl_edges VALUES (?,?,?,?)", (owner_key, column.property_iri,
                            to_json({"dtype": column.dtype, "value": visible[column.id]}), "literal"))
    asserted = db.execute("SELECT count(*) FROM owl_edges").fetchone()[0]
    rounds = 0
    while True:
        changed = 0; rounds += 1
        for a, b in spec["inverses"]:
            changed += add_edges("SELECT o,?,s,k FROM owl_edges WHERE p=? AND k='entity'", (b, a))
            changed += add_edges("SELECT o,?,s,k FROM owl_edges WHERE p=? AND k='entity'", (a, b))
        for a, b in spec["inclusions"]:
            changed += add_edges("SELECT s,?,o,k FROM owl_edges WHERE p=?", (b, a))
        for prop in spec["symmetric"]:
            changed += add_edges("SELECT o,p,s,k FROM owl_edges WHERE p=? AND k='entity'", (prop,))
        for rule in spec["chains"] + [{"property_iri": prop, "members": [prop, prop]} for prop in spec["transitive"]]:
            members = rule["members"]
            joins = " ".join("JOIN owl_edges e" + str(i) + " ON e" + str(i - 1) + ".o=e" + str(i) + ".s" for i in range(1, len(members)))
            conditions = " AND ".join("e" + str(i) + ".p=? AND e" + str(i) + ".k='entity'" for i in range(len(members)))
            changed += add_edges(f"SELECT e0.s,?,e{len(members)-1}.o,'entity' FROM owl_edges e0 {joins} WHERE {conditions}", (rule["property_iri"], *members))
        if not changed:
            break
    # Named hierarchy and universal restrictions are monotone membership rules.
    def expression_sql(expression, entity_sql, parameters):
        kind = expression["kind"]
        if kind == "named_class":
            parameters.append(expression["iri"])
            return f"EXISTS(SELECT 1 FROM owl_members m WHERE m.e={entity_sql} AND m.c=?)"
        if kind in ("intersection", "union"):
            return "(" + (" AND " if kind == "intersection" else " OR ").join(expression_sql(part, entity_sql, parameters) for part in expression["members"]) + ")"
        if kind == "all_values":
            parameters.append(expression["property_iri"])
            target = expression_sql(expression["target"], "a.o", parameters)
            return f"NOT EXISTS(SELECT 1 FROM owl_edges a WHERE a.s={entity_sql} AND a.p=? AND (a.k<>'entity' OR NOT ({target})))"
        raise HumanReviewRequired(["Unsupported executable class expression: " + kind])
    from ontology.relational_projection import _alternatives
    type_graph = {}
    for rule in spec["entities"]:
        for alias in rule["class_iris"]:
            type_graph[alias] = set(rule["class_iris"]) | set(rule["parent_classes"])
    def expanded_types(types):
        result, pending = set(types), list(types)
        while pending:
            current = pending.pop()
            for parent in type_graph.get(current, ()):
                if parent not in result:
                    result.add(parent); pending.append(parent)
        return result
    def witness_membership(key, expression):
        if expression["kind"] == "unspecified":
            return
        for alternative in _alternatives(expression):
            types = expanded_types(alternative)
            existing = {row[0] for row in db.execute("SELECT c FROM owl_members WHERE e=?", (key,))}
            all_types = types | existing
            if any(a in all_types and b in all_types for a, b in spec["disjoint"]):
                continue
            db.executemany("INSERT OR IGNORE INTO owl_members VALUES (?,?)", [(iri, key) for iri in types])
            return
        raise HumanReviewRequired(["No class-membership witness satisfies a relationship endpoint: " + to_json(expression)])
    while True:
        before = db.total_changes
        for rule in spec["entities"]:
            for alias in rule["class_iris"]:
                for parent in rule["parent_classes"]:
                    db.execute("INSERT OR IGNORE INTO owl_members SELECT ?,e FROM owl_members WHERE c=?", (parent, alias))
        for rule in spec["all_values"]:
            if rule["target"]["kind"] == "named_class":
                db.execute("INSERT OR IGNORE INTO owl_members SELECT ?,a.o FROM owl_edges a JOIN owl_members m ON m.e=a.s "
                           "WHERE m.c=? AND a.p=? AND a.k='entity'", (rule["target"]["iri"], rule["class_iri"], rule["property_iri"]))
            else:
                parameters = [rule["class_iri"], rule["property_iri"]]
                condition = expression_sql(rule["target"], "a.o", parameters)
                for key, in db.execute("SELECT DISTINCT a.o FROM owl_edges a JOIN owl_members m ON m.e=a.s "
                        "WHERE m.c=? AND a.p=? AND a.k='entity' AND NOT (" + condition + ")", parameters):
                    witness_membership(key, rule["target"])
        for rule in spec["property_constraints"]:
            for field, endpoint in (("domain", "s"), ("range", "o")):
                expression = rule[field]
                if expression["kind"] == "unspecified":
                    continue
                parameters = [rule["property_iri"]]
                condition = expression_sql(expression, "a." + endpoint, parameters)
                for key, in db.execute("SELECT DISTINCT a." + endpoint + " FROM owl_edges a WHERE a.p=? AND a.k='entity' AND NOT (" + condition + ")", parameters):
                    witness_membership(key, expression)
        for rule in spec["equivalent_expressions"]:
            parameters = [rule["class_iri"]]
            condition = expression_sql(rule["expression"], "e.e", parameters)
            db.execute("INSERT OR IGNORE INTO owl_members SELECT DISTINCT ?,e.e FROM owl_entity_rows e WHERE " + condition, parameters)
        if before == db.total_changes:
            break
    conflict = db.execute("SELECT d.a,d.b,a.e FROM owl_disjoint d JOIN owl_members a ON a.c=d.a JOIN owl_members b ON b.c=d.b AND a.e=b.e LIMIT 1").fetchone()
    if conflict:
        raise HumanReviewRequired(["Disjoint class identity conflict: " + " / ".join(conflict)])
    for field, key, other in (("functional", "s", "o"), ("inverse_functional", "o", "s")):
        for prop in spec[field]:
            bad = db.execute(f"SELECT {key} FROM owl_edges WHERE p=? AND k='entity' GROUP BY {key} HAVING count(DISTINCT {other})>1 LIMIT 1", (prop,)).fetchone()
            if bad:
                raise HumanReviewRequired(["Coupled relationship witnesses violate " + field + " for " + prop + "; an explicit joint relationship method is required"])
    for rule in spec.get("required_references", []):
        missing = db.execute("SELECT m.e FROM owl_members m WHERE m.c=? AND NOT EXISTS "
            "(SELECT 1 FROM owl_edges e WHERE e.s=m.e AND e.p=? AND e.k='entity') LIMIT 1",
            (rule["class_iri"], rule["property_iri"])).fetchone()
        if missing:
            raise HumanReviewRequired(["Mandatory relationship coverage needs a joint membership allocation: " + rule["property_iri"]])
    folder = stage / "relationships"; folder.mkdir()
    files = []
    for name, header, query in (
        ("edges.csv", ["subject_entity", "property_iri", "object", "object_kind"], "SELECT s,p,o,k FROM owl_edges ORDER BY p,s,o,k"),
        ("memberships.csv", ["class_iri", "entity"], "SELECT c,e FROM owl_members ORDER BY c,e")):
        path = folder / name
        count = 0
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle); writer.writerow(header)
            for row in db.execute(query):
                writer.writerow(row); count += 1
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(65536), b""):
                digest.update(block)
        files.append({"path": str(path.relative_to(stage)), "rows": count, "sha256": digest.hexdigest()})
    path = folder / "entity_rows.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["table_id", "column_id", "visible_id", "entity"])
        for tab, n, key in db.execute("SELECT tab,n,e FROM owl_entity_rows ORDER BY tab,n"):
            pk = next(column for column in tables[tab].columns if column.primary_key)
            visible = json.loads(db.execute("SELECT visible FROM rows WHERE tab=? AND ordinal=?", (tab, n)).fetchone()[0])
            writer.writerow([tab, pk.id, to_json(visible[pk.id]), key])
    report = {"status": "complete", "version": spec["version"], "asserted_edges": asserted,
              "closed_edges": db.execute("SELECT count(*) FROM owl_edges").fetchone()[0], "closure_rounds": rounds,
              "semantics": "finite generated interpretation with explicit asserted and entailed views",
              "rule_plan": "relationships/plan.json", "files": files,
              "entity_reference_map": "relationships/entity_rows.csv", "attribute_value_copies": 0}
    atomic_json(folder / "plan.json", spec)
    atomic_json(folder / "report.json", report)
    return report
