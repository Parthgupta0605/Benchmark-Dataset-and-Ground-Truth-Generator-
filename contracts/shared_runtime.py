"""Bounded joint resource generation and independent final-output checks."""
import hashlib
import random

import networkx as nx

from .models import to_json
from .shared_planning import handles, overlap_count, plan_from_proposals, validate_shared
from .vocabularies import capacity, sample_indices, records_at, finite_records


def shared_table_order(bundle, shared):
    """Contract-planning hint, never the shared value-generation schedule."""
    graph = nx.DiGraph()
    graph.add_nodes_from(t.id for t in bundle.tables)
    graph.add_edges_from((c.foreign_table, t.id) for t in bundle.tables for c in t.columns if c.foreign_table)
    return list(nx.lexicographical_topological_sort(graph)) if nx.is_directed_acyclic_graph(graph) else sorted(graph.nodes)


def shared_edges(bundle, proposals):
    shared = plan_from_proposals(list(proposals))
    if shared is None:
        return []
    from .shared_planning import shared_inputs
    return [(key, output) for output, keys in shared_inputs(bundle, shared).items() for key in keys]


class SharedRuntime:
    def __init__(self, bundle, proposals, registry, counts, seed, store):
        self.plan = plan_from_proposals(list(proposals))
        self.registry, self.store, self.seed = registry, store, seed
        self.attrs = handles(bundle)
        self.columns = {c.id: c for _, c in self.attrs.values()}
        self.assignments, self.supports = {}, {}
        self.peak_group_entities = 0
        self.unique_support_cache = {}
        from .generation_groups import generation_groups
        self.members = {m["column_id"]: m for group in generation_groups(bundle, self.plan) for m in group["members"]} if self.plan else {}
        if self.plan is None:
            return
        validate_shared(bundle, self.plan, registry)
        self.assignments = {self.attrs[a.target][1].id: a for a in self.plan.assignments}
        for rel in self.plan.relationships:
            if rel.kind == "keyed_reuse":
                continue
            else:
                a, b = self.attrs[rel.source], self.attrs[rel.target]
                sa, ta = self.assignments[a[1].id], self.assignments[b[1].id]
                resource = registry.vocabulary(sa.resource_id, sa.resource_version)
                n = overlap_count(rel.source_distinct, rel.target_distinct, rel.metric, rel.target_overlap, rel.tolerance)
                rng = random.Random(int(hashlib.sha256(to_json([seed, "shared-support", rel.id]).encode()).hexdigest(), 16))
                eligible_left = {i for i in range(capacity(resource)) if not sa.weights or sa.weights[i] > 0}
                eligible_right = {i for i in range(capacity(resource)) if not ta.weights or ta.weights[i] > 0}
                common, only_left, only_right = [sorted(s) for s in (
                    eligible_left & eligible_right, eligible_left - eligible_right, eligible_right - eligible_left)]
                for values in (common, only_left, only_right):
                    rng.shuffle(values)
                left_need, right_need = rel.source_distinct - n, rel.target_distinct - n
                left = common[:n] + only_left[:left_need]
                right = common[:n] + only_right[:right_need]
                left_gap, right_gap = rel.source_distinct - len(left), rel.target_distinct - len(right)
                left += common[n:n + left_gap]
                right += common[n + left_gap:n + left_gap + right_gap]
                for (table, _), assignment, subset in ((a, sa, left), (b, ta, right)):
                    if len(subset) > counts[table.id]:
                        raise ValueError("Too few entity rows to realize controlled distinct support: " + rel.id)
                    rng.shuffle(subset)
                    self.supports[table.id, assignment.group] = subset

    def group_values(self, group, batches, definitions):
        """Generate one record per logical entity for all available group outputs."""
        from .join_observations import value_token
        coordinates, keys_by_member, integer_coordinates = {}, {}, {}
        integer_keys = True
        for member in group["members"]:
            table = member["table_id"]
            if table not in batches:
                continue
            batch = batches[table]
            key_column = member["key_column"]
            from .entity_alignment import resolved_key
            target = member.get("key_target") or key_column
            raw_keys = [resolved_key(member, row[1], row[2], self.store, self.columns) if key_column else row[0] for row in batch]
            keys = [value_token(key, self.columns[target].dtype) if key_column else key for key in raw_keys]
            if any(key is None for key in keys):
                raise ValueError("Null logical entity key in generation group")
            keys_by_member[member["column_id"]] = keys
            for key in keys:
                coordinates.setdefault(to_json(key), key)
            if key_column is None or self.columns[target].dtype == "integer":
                integer_coordinates.update({to_json(key): raw for key, raw in zip(keys, raw_keys)})
            else:
                integer_keys = False
        parameters = {"resource_id": group["resource_id"], "resource_version": group["resource_version"],
            "field": group["members"][0]["field"], "group": group["id"], "weights": group["weights"]}
        support = next((self.supports[tuple(local)] for local in group["selection_groups"]
            if tuple(local) in self.supports), None)
        logical_keys = list(coordinates.values())
        ordinal_unique = any(m["unique"] for m in group["members"]) and integer_keys
        indices = sample_indices(self.registry, parameters, logical_keys,
            {"seed": self.seed, "unique_support_cache": self.unique_support_cache},
            support=support, cover=support is not None, unique=ordinal_unique,
            unique_keys=[integer_coordinates[token] for token in coordinates] if ordinal_unique else None)
        resource = self.registry.vocabulary(group["resource_id"], group["resource_version"])
        records = dict(zip(coordinates, records_at(resource, indices, self.registry)))
        self.peak_group_entities = max(self.peak_group_entities, len(records))
        outputs = {}
        for member in group["members"]:
            table, column = member["table_id"], member["column_id"]
            if table not in batches:
                continue
            keys = keys_by_member[column]
            values = [records[to_json(key)][member["field"]] for key in keys]
            if member["null_rate"]:
                for i, key in enumerate(keys):
                    token = to_json([self.seed, definitions[column].id, "null", key])
                    if int(hashlib.sha256(token.encode()).hexdigest(), 16) / 2**256 < member["null_rate"]:
                        values[i] = None
            outputs[column] = values, keys
        return outputs

    def _verify_keyed(self, rel):
        """Validate final output by indexed keys, without a canonical lookup copy."""
        import json
        from .join_observations import value_token
        left = self.members[self.attrs[rel.source][1].id]
        right = self.members[self.attrs[rel.target][1].id]
        if len(left.get("key_path", [])) > 1 or len(right.get("key_path", [])) > 1:
            return self._verify_path_keyed(rel, left, right)
        db = self.store.db
        def token(encoded, column, dtype):
            return value_token(json.loads(encoded).get(column), dtype)
        db.create_function("shared_output_token", 3, token, deterministic=True)
        def expr(alias, handle):
            column = self.attrs[handle][1]
            quote = lambda text: "'" + text.replace("'", "''") + "'"
            return "shared_output_token(" + alias + ".canonical," + quote(column.id) + "," + quote(column.dtype) + ")"
        source_table = self.attrs[rel.source][0].id
        target_table = self.attrs[rel.target][0].id
        source_key, target_key = expr("s", rel.source_key), expr("t", rel.target_key)
        source_value, target_value = expr("s", rel.source), expr("t", rel.target)
        index = "shared_keys_" + hashlib.sha256(rel.source_key.encode()).hexdigest()[:20]
        db.execute("CREATE INDEX IF NOT EXISTS " + index + " ON rows(tab," + source_key.replace("s.canonical", "canonical") + ")")
        for alias, table, key, value in (("s", source_table, source_key, source_value), ("t", target_table, target_key, target_value)):
            if db.execute("SELECT 1 FROM rows " + alias + " WHERE " + alias + ".tab=? AND (" + key + " IS NULL OR " + value + " IS NULL) LIMIT 1", (table,)).fetchone():
                raise ValueError("Semantic group population has a null key/value: " + rel.id)
            if db.execute("SELECT 1 FROM rows " + alias + " WHERE " + alias + ".tab=? GROUP BY " + key +
                    " HAVING COUNT(DISTINCT " + value + ")>1 LIMIT 1", (table,)).fetchone():
                raise ValueError("A logical key has conflicting canonical output values: " + rel.id)
        match = "SELECT " + source_value + " FROM rows s WHERE s.tab=? AND " + source_key + "=" + target_key + " LIMIT 1"
        coverage = rel.key_coverage or ("target_subset" if self.plan.version == "1" else "overlap")
        if coverage in ("target_subset", "same_keys") and db.execute("SELECT 1 FROM rows t WHERE t.tab=? AND NOT EXISTS (SELECT 1 FROM rows s WHERE s.tab=? AND " +
                source_key + "=" + target_key + ") LIMIT 1", (target_table, source_table)).fetchone():
            raise ValueError("Target key has no canonical source population: " + rel.id)
        if coverage == "same_keys":
            reverse = "shared_keys_" + hashlib.sha256(rel.target_key.encode()).hexdigest()[:20]
            if reverse != index:
                db.execute("CREATE INDEX IF NOT EXISTS " + reverse + " ON rows(tab," + target_key.replace("t.canonical", "canonical") + ")")
            missing = db.execute("SELECT 1 FROM rows s WHERE s.tab=? AND NOT EXISTS (SELECT 1 FROM rows t WHERE t.tab=? AND " +
                source_key + "=" + target_key + ") LIMIT 1", (source_table, target_table)).fetchone()
            if reverse != index:
                db.execute("DROP INDEX " + reverse)
            if missing:
                raise ValueError("Semantic group requires the same key set on both sides: " + rel.id)
        if db.execute("SELECT 1 FROM rows t WHERE t.tab=? AND EXISTS (SELECT 1 FROM rows s WHERE s.tab=? AND " + source_key + "=" + target_key + ") AND " +
                target_value + " IS NOT (" + match + ") LIMIT 1", (target_table, source_table, source_table)).fetchone():
            raise ValueError("Materialized grouped canonical assignment mismatch: " + rel.id)
        db.execute("DROP INDEX " + index)

    def _verify_path_keyed(self, rel, left, right):
        """Validate resolved structural coordinates using a keys-only disk index.

        Canonical attribute values remain in the ordinary output row store;
        neither generation nor this check builds a canonical-name lookup copy.
        """
        import json
        from .entity_alignment import resolved_key
        from .join_observations import value_token
        db = self.store.db
        db.create_function("shared_output_token", 3,
            lambda encoded, column, dtype: value_token(json.loads(encoded).get(column), dtype), deterministic=True)
        db.execute("CREATE TEMP TABLE shared_alignment_keys(side TEXT, ordinal INTEGER, coordinate TEXT, PRIMARY KEY(side,ordinal))")
        db.execute("CREATE INDEX temp.alignment_coordinate ON shared_alignment_keys(side,coordinate)")
        def view(side, member):
            column = self.columns[member["column_id"]]
            quote = lambda text: "'" + text.replace("'", "''") + "'"
            return "(SELECT k.coordinate,shared_output_token(r.canonical," + quote(column.id) + "," + quote(column.dtype) + ") value FROM shared_alignment_keys k JOIN rows r ON r.tab=" + quote(member["table_id"]) + " AND r.ordinal=k.ordinal WHERE k.side=" + quote(side) + ")"
        try:
            for side, member in (("source", left), ("target", right)):
                dtype = self.columns[member["key_target"]].dtype
                for batch in self.store.scan(member["table_id"], 512):
                    values = []
                    for ordinal, row, parents, _ in batch:
                        key = value_token(resolved_key(member, row, parents, self.store, self.columns), dtype)
                        if key is None or row[member["column_id"]] is None:
                            raise ValueError("Semantic group population has a null key/value: " + rel.id)
                        values.append((side, ordinal, key))
                    db.executemany("INSERT INTO shared_alignment_keys VALUES (?,?,?)", values)
                if db.execute("SELECT 1 FROM " + view(side, member) + " GROUP BY coordinate HAVING COUNT(DISTINCT value)>1 LIMIT 1").fetchone():
                    raise ValueError("A logical key has conflicting canonical output values: " + rel.id)
            coverage = rel.key_coverage or ("target_subset" if self.plan.version == "1" else "overlap")
            for side, other in (("target", "source"), ("source", "target")):
                if (side == "target" and coverage in ("target_subset", "same_keys")) or (side == "source" and coverage == "same_keys"):
                    if db.execute("SELECT 1 FROM shared_alignment_keys a WHERE side=? AND NOT EXISTS (SELECT 1 FROM shared_alignment_keys b WHERE b.side=? AND b.coordinate=a.coordinate) LIMIT 1", (side, other)).fetchone():
                        raise ValueError("Semantic group key coverage failed: " + rel.id)
            if db.execute("SELECT 1 FROM " + view("source", left) + " s JOIN " + view("target", right) + " t ON s.coordinate=t.coordinate WHERE s.value<>t.value LIMIT 1").fetchone():
                raise ValueError("Materialized grouped canonical assignment mismatch: " + rel.id)
        finally:
            db.execute("DROP TABLE shared_alignment_keys")

    def verify(self):
        """Measure stored values independently of the support constructor/sampler."""
        if self.plan is None:
            return []
        checks = []
        groups = {}
        for assignment in self.plan.assignments:
            table, _ = self.attrs[assignment.target]
            groups.setdefault((table.id, assignment.group), []).append(assignment)
        for (table, group), assignments in groups.items():
            resource = self.registry.vocabulary(assignments[0].resource_id, assignments[0].resource_version)
            bank = finite_records(resource, self.registry)
            if bank is None:
                if resource.kind == "generator":
                    checks.append({"kind": "generator_recipe_dependencies", "table_id": table, "group": group,
                                   "passed": True, "basis": "accepted methods and determinant-keyed recipe; no full virtual bank scan"})
                continue
            projections = {}
            for chunk in self.store.scan(table, 512):
                for _, row, _, _ in chunk:
                    observed = {}
                    for assignment in assignments:
                        value = row[self.attrs[assignment.target][1].id]
                        if value is not None:
                            if assignment.field in observed and observed[assignment.field] != value:
                                raise ValueError("Repeated resource field has inconsistent values")
                            observed[assignment.field] = value
                    fields = tuple(sorted(observed))
                    if fields not in projections:
                        if len(projections) >= 64:
                            projections.clear()
                        projections[fields] = {to_json([record[f] for f in fields]) for record in bank}
                    if to_json([observed[f] for f in fields]) not in projections[fields]:
                        raise ValueError("Materialized fields do not belong to one resource record: " + group)
            checks.append({"kind": "resource_record_consistency", "table_id": table, "group": group, "passed": True})
        db = self.store.db
        db.execute("CREATE TABLE shared_observed (side TEXT, value TEXT, PRIMARY KEY(side,value))")
        for rel in self.plan.relationships:
            if rel.kind == "keyed_reuse":
                self._verify_keyed(rel)
                checks.append({"relationship_id": rel.id, "kind": rel.kind, "passed": True,
                    "basis": "equal determinant keys, not row ordinals",
                    "key_coverage": rel.key_coverage or ("target_subset" if self.plan.version == "1" else "overlap"),
                    "execution": "joint_group_generation", "canonical_lookup_copy": False})
                continue
            db.execute("DELETE FROM shared_observed")
            for side, handle in (("source", rel.source), ("target", rel.target)):
                table, column = self.attrs[handle]
                for chunk in self.store.scan(table.id, 512):
                    db.executemany("INSERT OR IGNORE INTO shared_observed VALUES (?,?)",
                        ((side, to_json(row[column.id])) for _, row, _, _ in chunk if row[column.id] is not None))
            left = db.execute("SELECT COUNT(*) FROM shared_observed WHERE side='source'").fetchone()[0]
            right = db.execute("SELECT COUNT(*) FROM shared_observed WHERE side='target'").fetchone()[0]
            intersection = db.execute("SELECT COUNT(*) FROM shared_observed a JOIN shared_observed b ON a.value=b.value WHERE a.side='source' AND b.side='target'").fetchone()[0]
            denominator = left + right - intersection if rel.metric == "jaccard" else left if rel.metric == "source_containment" else right
            observed = intersection / denominator if denominator else None
            if left != rel.source_distinct or right != rel.target_distinct or observed is None or abs(observed - rel.target_overlap) > rel.tolerance + 1e-12:
                raise ValueError("Materialized controlled overlap target failed: " + rel.id)
            checks.append({"relationship_id": rel.id, "kind": rel.kind, "metric": rel.metric,
                "basis": "nonnull_canonical_distinct_values", "source_distinct": left, "target_distinct": right,
                "intersection": intersection, "observed": observed, "target": rel.target_overlap,
                "tolerance": rel.tolerance, "passed": True})
        return checks
