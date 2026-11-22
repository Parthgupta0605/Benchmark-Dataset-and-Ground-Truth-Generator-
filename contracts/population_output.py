"""Render, independently check and stream inspectable population artifacts."""
import csv
import hashlib
import json
import sqlite3
import sys
from dataclasses import asdict
from decimal import Decimal
from itertools import zip_longest

from .expressions import evaluate
from .method_builder import validate_values
from .models import ContractRef, to_json
from .profiles import distribution_sample_report
from .registry import atomic_json
from .variations import render, select


def materialize(stage, store, plans, registry, counts, seed, chunk_size, scenario, plan,
                sources, selected, variation_manifest, relationships, aggregates,
                tables, columns, owners, bindings, definitions):
    from .planner import artifact_name
    pk_checks, fk_checks, semantic_checks, distribution_checks, files = [], [], [], {}, []
    from .population_config import reference_cardinality
    from .join_observations import value_token
    store.db.execute("CREATE TABLE source_key_checks (col TEXT, canonical TEXT, visible TEXT, PRIMARY KEY(col,canonical), UNIQUE(col,visible))")
    store.db.execute("CREATE TABLE source_reference_checks (col TEXT, parent INTEGER, PRIMARY KEY(col,parent))")
    for id in plan["table_order"]:
        samples = {c.id: [] for c in tables[id].columns if c.id not in sources}
        for chunk in store.scan(id, chunk_size):
            for ordinal, canonical, pointers, _ in chunk:
                if set(canonical) != {c.id for c in tables[id].columns}:
                    raise ValueError("Incomplete populated table: " + tables[id].name)
                visible, representations = {}, {}
                for c in tables[id].columns:
                    definition = definitions[c.id]
                    validate_values(definition, [ordinal], [canonical[c.id]])
                    choice = selected[c.id]
                    if definition.variation_scope == "row":
                        choice = select(definition, seed, c.id, row=ordinal, forced=scenario.variations.get(c.id))
                        label = choice.id if choice else "canonical"
                        counter = variation_manifest[c.id]["row_selection_counts"]
                        counter[label] = counter.get(label, 0) + 1
                    visible[c.id] = render(canonical[c.id], choice, definition, registry, seed, ordinal)
                    if any(f.predicate == "owl_key_projection" for f in c.facts):
                        if canonical[c.id] is None or visible[c.id] is None:
                            raise ValueError("Null source scalar-key witness: " + c.id)
                        try:
                            store.db.execute("INSERT INTO source_key_checks VALUES (?,?,?)", (c.id,
                                value_token(canonical[c.id], c.dtype), value_token(visible[c.id], c.dtype)))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError("Source scalar-key value-space collision: " + c.id) from exc
                    representations[c.id] = choice.id if choice else None
                    if choice and (choice.kind in ("mapping", "method") or (choice.kind == "affine" and choice.scale is not None)):
                        store.collision(c.id, canonical[c.id], visible[c.id])
                    if c.id in samples and len(samples[c.id]) < 4096:
                        samples[c.id].append(canonical[c.id])
                store.visible(id, ordinal, visible, representations)
        for c, values in samples.items():
            if len(values) >= 200 and any(v is not None for v in values):
                diagnostic = distribution_sample_report(definitions[c], values)
                diagnostic["sample_scope"] = "first at most 4096 canonical rows; inherited repeats excluded"
                distribution_checks[tables[id].name + "." + columns[c].name] = diagnostic
                diagnostic["assurance"] = "heuristic_diagnostic_only; hard support constraints checked separately"
            else:
                distribution_checks[tables[id].name + "." + columns[c].name] = {
                    "passed": None, "n": len(values), "reason": "not performed: fewer than 200 rows or no nonnull observations"}

    # Materialized PK and FK values are checked independently of generation pointers.
    store.db.execute("CREATE TABLE key_checks (col TEXT, value TEXT, ordinal INTEGER, PRIMARY KEY(col,value))")
    store.db.execute("CREATE INDEX key_row ON key_checks(col,ordinal)")
    normalized_keys = set()
    for id in plan["table_order"]:
        for chunk in store.scan(id, chunk_size):
            for ordinal, _, _, visible in chunk:
                for c in tables[id].columns:
                    if c.primary_key:
                        if visible[c.id] is None:
                            raise ValueError("Null materialized primary key: " + c.id)
                        try:
                            store.db.execute("INSERT INTO key_checks VALUES (?,?,?)", (c.id, to_json(visible[c.id]), ordinal))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError("Duplicate materialized primary key: " + c.id) from exc
        for c in tables[id].columns:
            if c.primary_key:
                pk_checks.append({"table": tables[id].name, "column": c.name, "passed": True})
    # All primary keys are indexed before any FK check; a table-level FK cycle
    # need not be a column-generation cycle.
    for id in plan["table_order"]:
        for chunk in store.scan(id, chunk_size):
            for _, canonical, pointers, visible in chunk:
                for c in tables[id].columns:
                    if c.foreign_table and visible[c.id] is not None:
                        if reference_cardinality(c):
                            try:
                                store.db.execute("INSERT INTO source_reference_checks VALUES (?,?)", (c.id, pointers[c.id]))
                            except sqlite3.IntegrityError as exc:
                                raise ValueError("Source one-to-one reference reused a parent: " + c.id) from exc
                        actual_parent = store.db.execute("SELECT value FROM key_checks WHERE col=? AND ordinal=?", (c.foreign_column, pointers[c.id])).fetchone()
                        if actual_parent is None:
                            raise ValueError("Materialized FK containment failed: " + c.id)
                        if actual_parent[0] != to_json(visible[c.id]):
                            from .join_predicates import normalized_reference_matches
                            if not normalized_reference_matches(visible[c.id], json.loads(actual_parent[0]),
                                    variation_manifest[c.id], variation_manifest[c.foreign_column],
                                    definitions[c.id], definitions[c.foreign_column]):
                                raise ValueError("Materialized FK accepted-normalization mismatch: " + c.id)
                            normalized_keys.add(c.id)
                    if c.id in sources:
                        owner, parents, data = id, pointers, canonical
                        path = bindings[c.id].entity_path
                        if c.foreign_table:
                            data, _ = store.get(c.foreign_table, pointers[c.id])
                        else:
                            for prop in path:
                                matches = [f for f in tables[owner].columns if f.foreign_table and f.entity_path == [prop]]
                                if len(matches) != 1:
                                    raise ValueError("Ambiguous validation path: " + c.id)
                                fk = matches[0]
                                data, parents = store.get(fk.foreign_table, parents[fk.id])
                                owner = fk.foreign_table
                        if to_json(canonical[c.id]) != to_json(data[sources[c.id]]):
                            raise ValueError("Canonical inherited fact mismatch: " + c.id)
                for op in plans[id].dependencies:
                    if op.kind != "formula":
                        continue
                    inputs = {}
                    for c in op.inputs:
                        if op.input_paths.get(c):
                            data, parents = canonical, pointers
                            for fk_id in op.input_paths[c]:
                                fk = columns[fk_id]
                                data, parents = store.get(fk.foreign_table, parents[fk_id])
                            inputs[c] = data[c]
                        elif owners[c] == id:
                            inputs[c] = canonical[c]
                        else:
                            matches = [f for f in tables[id].columns if f.foreign_table == owners[c]]
                            if len(matches) != 1:
                                raise ValueError("Ambiguous formula validation source: " + c)
                            inputs[c] = store.get(matches[0].foreign_table, pointers[matches[0].id])[0][c]
                    expected = None if any(v is None for v in inputs.values()) else evaluate(op.expression, inputs,
                        scale=op.parameters["scale"].value if "scale" in op.parameters else None, rounding=op.rounding or "half_even")
                    actual = canonical[op.outputs[0]]
                    if (expected is None) != (actual is None) or (actual is not None and Decimal(str(actual)) != expected):
                        raise ValueError("Materialized canonical formula mismatch: " + op.id)
        for c in tables[id].columns:
            if c.foreign_table:
                fk_checks.append({"table": tables[id].name, "column": c.name, "passed": True,
                    "check": "canonical_reference_and_accepted_normalization" if c.id in normalized_keys else "raw_key_containment",
                    "raw_sql_fk": c.id not in normalized_keys})
                policy = reference_cardinality(c)
                if policy:
                    actual = store.db.execute("SELECT COUNT(*) FROM source_reference_checks WHERE col=?", (c.id,)).fetchone()[0]
                    if actual != counts[id] or (policy.get("parent_participation_required") and actual != counts[c.foreign_table]):
                        raise ValueError("Materialized one-to-one participation does not satisfy source policy: " + c.id)
                    fk_checks[-1].update(max_children_per_parent=1, distinct_referenced_parents=actual,
                        parent_participation_required=policy["parent_participation_required"], source_cardinality_checked=True)
            if any(f.predicate == "owl_key_projection" for f in c.facts):
                actual = store.db.execute("SELECT COUNT(*) FROM source_key_checks WHERE col=?", (c.id,)).fetchone()[0]
                if actual != counts[id]:
                    raise ValueError("Incomplete scalar-key witness population: " + c.id)
                semantic_checks.append({"column": c.id, "check": "source scalar-key canonical/visible value-space uniqueness and nonnull policy",
                    "rows": actual, "passed": True, "policy": "generation witness, not direct SQL OWL entailment"})
            if c.id in sources:
                semantic_checks.append({"column": c.id, "source": sources[c.id], "check": "canonical inheritance", "passed": True})
        semantic_checks.extend({"operation": op.id, "check": "canonical formula", "passed": True} for op in plans[id].dependencies if op.kind == "formula")
    _verify_aggregates(store, plans, columns, chunk_size)
    overlap = _overlap(store, sources, owners, chunk_size, tables, columns, bindings)
    for column, target in scenario.exact_value_overlap.items():
        if overlap[column]["exact_visible_value_overlap"] != target:
            raise ValueError(f"Infeasible exact visible overlap for {column}: required {target}, observed {overlap[column]['exact_visible_value_overlap']}; selected representations and memberships cannot satisfy it")

    # Stream JSON and CSV without assembling complete tables in RAM.
    with (stage / "rows.json").open("w", encoding="utf-8") as rows_file, (stage / "entity_mappings.json").open("w", encoding="utf-8") as mappings_file:
        rows_file.write("{")
        mappings_file.write('{"seed":' + str(seed) + ',"relationships":{')
        first_mapping = True
        for ti, (id, table) in enumerate(tables.items()):
            path = stage / "tables" / (artifact_name(id) + ".csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            if ti:
                rows_file.write(",")
            rows_file.write(json.dumps(table.name) + ":[")
            first = True
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([c.name for c in table.columns])
                for chunk in store.scan(id, chunk_size):
                    for _, _, _, visible in chunk:
                        row = {c.name: visible[c.id] for c in table.columns}
                        if any(v == "\\N" for v in row.values()):
                            raise ValueError("String value collides with CSV null marker")
                        writer.writerow(["\\N" if v is None else str(v).lower() if type(v) is bool else v for v in row.values()])
                        rows_file.write(("" if first else ",") + to_json(row))
                        first = False
            rows_file.write("]")
            # Validate the actual serialization before hashing/publishing it.
            def expected_rows():
                for chunk in store.scan(id, chunk_size):
                    for _, _, _, values in chunk:
                        yield ["\\N" if values[c.id] is None else str(values[c.id]).lower() if type(values[c.id]) is bool else str(values[c.id]) for c in table.columns]
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                if next(reader, None) != [c.name for c in table.columns]:
                    raise ValueError("Serialized CSV header mismatch: " + id)
                for actual, expected in zip_longest(reader, expected_rows()):
                    if actual != expected:
                        raise ValueError("Serialized CSV row/type/field-count mismatch: " + id)
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(65536), b""):
                    digest.update(block)
            files.append({"table_id": id, "name": table.name, "rows": counts[id], "path": str(path.relative_to(stage)), "sha256": digest.hexdigest(),
                "columns": [{"name": c.name, "dtype": c.dtype, "contract": asdict(bindings[c.id].contract)} for c in table.columns]})
            for c in table.columns:
                if not c.foreign_table:
                    continue
                mappings_file.write(("" if first_mapping else ",") + json.dumps(c.id) + ":{")
                first_mapping = False
                first = True
                for chunk in store.scan(id, chunk_size):
                    for ordinal, _, pointers, _ in chunk:
                        mappings_file.write(("" if first else ",") + json.dumps(str(ordinal)) + ":" + str(pointers[c.id]))
                        first = False
                mappings_file.write("}")
        rows_file.write("}\n")
        mappings_file.write("}}\n")
    refs = [d.method for d in definitions.values() if d.method]
    from .vocabularies import referenced_generator_methods
    refs += referenced_generator_methods(registry, definitions.values())
    refs += [op.method for p in plans.values() for op in p.dependencies if op.method]
    refs += [v.method for d in definitions.values() for v in d.allowed_variations if v.method]
    refs += [r.count_method for r in scenario.memberships.values() if r.count_method]
    refs += [r.count_method for p in plans.values() for r in p.memberships.values() if r.count_method]
    from .registry import execution_sources
    manifest = {"population_version": "parent-scan-1", "seed": seed,
        "execution_sources": execution_sources(),
        "runtime": {"python": sys.version, "sqlite": sqlite3.sqlite_version},
        "random_streams": ["canonical value generators", "membership", "additional-parent", "representation"],
        "variations": variation_manifest, "scenario": asdict(scenario), "contract_memberships": {p.table_id: asdict(p)["memberships"] for p in plans.values()},
        "contracts": sorted({(d.id, d.version) for d in definitions.values()}),
        "generators": [dict(id=m.spec.id, version=m.spec.version, implementation_hash=m.implementation_hash) for m in registry.data.methods if m.state == "accepted" and ContractRef(m.spec.id, m.spec.version) in refs],
        "resources": [dict(**asdict(r), content_hash=hashlib.sha256(to_json(r).encode()).hexdigest()) for p in plans.values() for r in p.resources],
        "execution": {"chunk_size": chunk_size, "sqlite_cache_mib": 8, "additional_parent_cache_rows": 128,
            "additional_parent_reads": store.additional_parent_reads, "parallel_generation": "not implemented; serial execution only",
            "chunk_invariance": "entity-keyed generators and separate selection streams; tested across chunk sizes"},
        "canonical_source": "private/canonical.sqlite3", "canonical_source_visibility": "private evaluation artifact; do not expose to discovery systems"}
    if any(p.planning for p in plans.values()):
        manifest["planning"] = {p.table_id: p.planning for p in plans.values() if p.planning}
    atomic_json(stage / "manifest.json", manifest)
    atomic_json(stage / "plan.json", plan)
    return {"status": "complete", "seed": seed, "tables": files, "total_rows": sum(counts.values()),
        "csv_null_marker": "\\N", "pk_checks": pk_checks, "fk_checks": fk_checks, "semantic_checks": semantic_checks,
        "relationships": relationships, "overlap_checks": overlap, "aggregate_checks": aggregates,
        "distribution_checks": distribution_checks, "contract_value_checks": "passed",
        "materialized_checks": "PK/FK containment, output types, canonical constraints and transformation collisions",
        "not_performed": ["empirical domain realism", "full-distribution goodness of fit",
            "independent domain validation of arbitrary conditional/joint/transformation methods",
            "exhaustive join labels and predicate/quality evaluation"],
        "scenario_ground_truth": "not_certified", "domain_realism": "not_established"}


def _overlap(store, sources, owners, chunk_size, tables, columns, bindings):
    """Disk-backed distinct sets: exact visible overlap is not entity coverage."""
    store.db.execute("CREATE TABLE overlap_values (col TEXT, side TEXT, value TEXT, PRIMARY KEY(col,side,value))")
    report = {}
    for column, source in sources.items():
        for c, side in ((source, "parent"), (column, "child")):
            for chunk in store.scan(owners[c], chunk_size):
                for _, _, pointers, visible in chunk:
                    if visible[c] is not None:
                        store.db.execute("INSERT OR IGNORE INTO overlap_values VALUES (?,?,?)", (column, side, to_json(visible[c])))
                    if side == "child":
                        if columns[c].foreign_table:
                            entity = pointers[c]
                        else:
                            owner, parents = owners[c], pointers
                            for index, prop in enumerate(bindings[c].entity_path):
                                fk = next(f for f in tables[owner].columns if f.foreign_table and f.entity_path == [prop])
                                entity = parents[fk.id]
                                if index + 1 < len(bindings[c].entity_path):
                                    _, parents = store.get(fk.foreign_table, entity)
                                owner = fk.foreign_table
                        store.db.execute("INSERT OR IGNORE INTO overlap_values VALUES (?,?,?)", (column, "entity", to_json(entity)))
        matched = store.db.execute("SELECT count(*) FROM overlap_values a JOIN overlap_values b ON a.col=b.col AND a.value=b.value WHERE a.col=? AND a.side='parent' AND b.side='child'", (column,)).fetchone()[0]
        distinct_child = store.db.execute("SELECT count(*) FROM overlap_values WHERE col=? AND side='child'", (column,)).fetchone()[0]
        shared_entities = store.db.execute("SELECT count(*) FROM overlap_values WHERE col=? AND side='entity'", (column,)).fetchone()[0]
        source_entities = store.db.execute("SELECT count(*) FROM rows WHERE tab=?", (owners[source],)).fetchone()[0]
        report[column] = {"source": source, "distinct_child_visible_values": distinct_child,
            "distinct_shared_entities": shared_entities, "source_entities": source_entities,
            "shared_entity_coverage": shared_entities / source_entities if source_entities else None,
            "exact_visible_value_overlap": matched, "canonical_shared_fact_consistency": "passed"}
    return report


def _verify_aggregates(store, plans, columns, chunk_size):
    """Independent sorted-group reduction of materialized canonical source records."""
    class Stats:
        def __init__(self):
            self.total, self.n, self.low, self.high = Decimal(0), 0, None, None
        def step(self, value):
            x = Decimal(value)
            self.total += x
            self.n += 1
            self.low = x if self.low is None else min(self.low, x)
            self.high = x if self.high is None else max(self.high, x)
        def finalize(self):
            return to_json([str(self.total), self.n, str(self.low), str(self.high)])
    store.db.create_aggregate("decimal_stats", 1, Stats)
    store.db.execute("CREATE TABLE aggregate_check_input (key TEXT, value TEXT)")
    store.db.execute("CREATE TABLE aggregate_expected (key TEXT PRIMARY KEY, stats TEXT)")
    for id, proposal in plans.items():
        for op in proposal.dependencies:
            if op.kind != "aggregate":
                continue
            from .aggregation import selected_key
            target_key = columns[(op.group_path or op.group_keys)[-1]].foreign_column
            function = op.parameters["function"].value
            store.db.execute("DELETE FROM aggregate_check_input")
            store.db.execute("DELETE FROM aggregate_expected")
            for chunk in store.scan(op.source_table, chunk_size):
                checked = []
                for _, data, parents, _ in chunk:
                    key = selected_key(op, data, parents, store, columns)
                    if key is not None and data[op.inputs[0]] is not None:
                        checked.append((to_json(key), "1" if function == "count" else str(data[op.inputs[0]])))
                store.db.executemany("INSERT INTO aggregate_check_input VALUES (?,?)", checked)
            store.db.execute("INSERT INTO aggregate_expected SELECT key,decimal_stats(value) FROM aggregate_check_input GROUP BY key")
            for chunk in store.scan(id, chunk_size):
                for _, data, _, _ in chunk:
                    result = store.db.execute("SELECT stats FROM aggregate_expected WHERE key=?", (to_json(data[target_key]),)).fetchone()
                    if result:
                        total, n, low, high = json.loads(result[0])
                        expected = {"sum": Decimal(total), "count": Decimal(n), "min": Decimal(low), "max": Decimal(high), "mean": Decimal(total) / n}[function]
                    else:
                        expected = Decimal(0) if function in ("sum", "count") else None
                    if expected is not None and "scale" in op.parameters:
                        expected = evaluate({"literal": str(expected)}, {}, scale=op.parameters["scale"].value, rounding=op.rounding or "half_even")
                    actual = data[op.outputs[0]]
                    if (actual is None) != (expected is None) or (actual is not None and Decimal(str(actual)) != expected):
                        raise ValueError("Materialized aggregate mismatch: " + op.id)
