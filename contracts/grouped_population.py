"""Execute a dataset-wide operation DAG with bounded joint generation batches.

Rows are output staging, not a canonical lookup cache. Equivalent columns are
outputs of one generator and never read another occurrence's generated value.
"""
from dataclasses import asdict
import hashlib
from itertools import zip_longest
import json
import math
import networkx as nx

from .expressions import evaluate
from .method_builder import sample_binding, sample_records, validate_values
from .models import MembershipRule, to_json
from .population_config import reference_cardinality, check_reference_counts
from .registry import atomic_json
from .validator import check_feasibility
from .variations import stream


def _prepare_memberships(plans, registry, store, counts, explicit, seed, size,
                         plan, drivers, rules, tables):
    """Allocate row ordinals/pointers without generating any attribute columns."""
    from .population import _selected, _multiplicities
    requested = dict(counts)
    count_graph = nx.DiGraph()
    count_graph.add_nodes_from(tables)
    for table, driver in drivers.items():
        rule = rules.get(driver, MembershipRule())
        if driver and (rule.children_per_parent is not None or rule.count_method is not None):
            fk = next(c for c in tables[table].columns if c.id == driver)
            count_graph.add_edge(fk.foreign_table, table)
    if not nx.is_directed_acyclic_graph(count_graph):
        raise ValueError("Cyclic row-count laws require an explicit cardinality strategy")
    for table in nx.lexicographical_topological_sort(count_graph):
        driver = drivers[table]
        rule = rules.get(driver, MembershipRule())
        if not driver or (rule.children_per_parent is None and rule.count_method is None):
            continue
        fk = next(c for c in tables[table].columns if c.id == driver)
        total, batch = 0, []
        for n, chosen in _selected(rule, counts[fk.foreign_table], requested[table], seed, driver):
            if chosen:
                batch.append(n)
            if len(batch) == size:
                total += sum(_multiplicities(rule, batch, seed, driver, registry))
                batch = []
        total += sum(_multiplicities(rule, batch, seed, driver, registry))
        if table in explicit and total != requested[table]:
            raise ValueError("Count rule conflicts with explicit row target: " + driver)
        counts[table] = total
    reports = []
    for table in plan["membership_order"]:
        driver, target = drivers[table], counts[table]
        natural = False
        if driver:
            fk = next(c for c in tables[table].columns if c.id == driver)
            rule = rules.get(driver, MembershipRule())
            parent_count = counts[fk.foreign_table]
            natural = rule.children_per_parent is not None or rule.count_method is not None
            if not natural:
                check_reference_counts(fk, target, parent_count)
            selected_count = sum(chosen for _, chosen in _selected(rule, parent_count, target, seed, driver))
            cardinality = reference_cardinality(fk)
            if cardinality and not natural and selected_count != target:
                raise ValueError("One-to-one membership needs one parent per child")
            if not natural and (target < selected_count or (target and not selected_count)):
                raise ValueError("Child row count is incompatible with participating parents")

            def selected_batches():
                batch = []
                for n, chosen in _selected(rule, parent_count, target, seed, driver):
                    if chosen:
                        batch.append(n)
                    if len(batch) == size:
                        yield batch
                        batch = []
                if batch:
                    yield batch

            effective = sum(sum(_multiplicities(rule, batch, seed, driver, registry)) for batch in selected_batches()) if natural else target
            if natural and table in explicit and effective != target:
                raise ValueError("Count rule conflicts with explicit row target: " + driver)

            def pointers():
                selected_index = 0
                for batch in selected_batches():
                    multiplicities = _multiplicities(rule, batch, seed, driver, registry) if natural else None
                    for i, parent in enumerate(batch):
                        n = multiplicities[i] if natural else target // selected_count + (selected_index < target % selected_count)
                        if cardinality and n != 1:
                            raise ValueError("One-to-one count rule produced multiple children")
                        selected_index += 1
                        for _ in range(n):
                            yield {driver: parent}
            source = pointers()
        else:
            effective = target
            source = ({} for _ in range(target))
        if check_feasibility(plans[table], registry, effective):
            raise ValueError("Requested unique values exceed contract capacity: " + table)
        for column in tables[table].columns:
            if column.foreign_table:
                check_reference_counts(column, effective, counts[column.foreign_table])
        actual = 0
        for actual, parents in enumerate(source, 1):
            for fk in tables[table].columns:
                if not fk.foreign_table or fk.id in parents:
                    continue
                n = counts[fk.foreign_table]
                if not n:
                    raise ValueError("Additional parent population is empty: " + fk.id)
                if reference_cardinality(fk):
                    rng = stream(seed, "unique_additional_parent", fk.id)
                    multiplier = rng.randrange(1, n + 1)
                    while math.gcd(multiplier, n) != 1:
                        multiplier = multiplier % n + 1
                    parents[fk.id] = (multiplier * (actual - 1) + rng.randrange(n)) % n + 1
                else:
                    parents[fk.id] = stream(seed, "additional-parent", fk.id, actual).randint(1, n)
            store.insert(table, actual, {}, parents)
        counts[table] = actual
        if driver:
            reports.append({"fk": driver, "access": "ordinal membership preparation", "parent_rows": parent_count,
                "child_rows": actual, "distinct_referenced_parents": selected_count,
                "coverage_mode": "exact" if rule.distinct_parents is not None or rule.participation_probability == 1 else "probabilistic",
                "requested_distinct_parents": rule.distinct_parents, "participation_probability": rule.participation_probability,
                "multiplicity": "accepted count method" if rule.count_method else "fixed per parent" if natural else "balanced exact row target"})
        store.db.commit()
    return reports


def execute(bundle, plans, registry, stage, store, counts, explicit_counts, seed, size,
            scenario, plan, sources, operations, drivers, rules, selected, variation_manifest,
            tables, columns, owners, bindings, definitions, assurance=None):
    from .population import _aggregate
    from .population_output import materialize
    from .shared_runtime import SharedRuntime
    relationships = _prepare_memberships(plans, registry, store, counts, explicit_counts,
        seed, size, plan, drivers, rules, tables)
    shared = SharedRuntime(bundle, plans.values(), registry, counts, seed, store)
    groups = {g["id"]: g for g in plan["generation_groups"]}
    aggregates, completed = [], []

    def check(column, keys, values):
        definition = definitions[column]
        validate_values(definition, keys, values)
        if columns[column].primary_key or definition.generation.duplicates.value["policy"] == "unique_per_entity" or (
                definition.constraints.get("unique") and definition.constraints["unique"].value):
            for key, value in zip(keys, values):
                store.unique(column, value, key)

    def read(table, data, parents, column, path=None):
        if path:
            owner, row, pointers = table, data, parents
            for fk in path:
                if owners[fk] != owner or not columns[fk].foreign_table:
                    raise ValueError("Invalid column operation path")
                owner = columns[fk].foreign_table
                row, pointers = store.get(owner, pointers[fk])
            if owner != owners[column]:
                raise ValueError("Operation path does not reach its declared input")
            return row[column]
        if owners[column] == table:
            return data[column]
        paths = [c for c in tables[table].columns if c.foreign_table == owners[column]]
        if len(paths) != 1:
            raise ValueError("Cross-table operation needs an explicit entity path")
        return store.get(paths[0].foreign_table, parents[paths[0].id])[0][column]

    def inherited(table, ordinal, data, parents, column):
        c, binding = columns[column], bindings[column]
        if c.foreign_table:
            n = parents[column]
            return store.get(c.foreign_table, n)[0][c.foreign_column], n
        owner, n, row, pointers = table, ordinal, data, parents
        for prop in binding.entity_path:
            matches = [fk for fk in tables[owner].columns if fk.foreign_table and fk.entity_path == [prop]]
            if len(matches) != 1:
                raise ValueError("Ambiguous inherited column path")
            fk = matches[0]
            n, owner = pointers[fk.id], fk.foreign_table
            row, pointers = store.get(owner, n)
        return row[sources[column]], n

    for unit in plan["execution_units"]:
        if assurance is not None:
            assurance.before_unit(unit)
        if unit["kind"] == "overlap_support":
            if assurance is not None:
                assurance.after_unit(unit, store, counts, shared, {})
            completed.append(unit["id"])
            continue
        if unit["kind"] == "generation_group":
            group = groups[unit["group"]]
            participating = sorted({m["table_id"] for m in group["members"]})
            emitted = {table: 0 for table in participating} if assurance is not None else None
            streams = [store.scan(table, size) for table in participating]
            for chunks in zip_longest(*streams):
                batches = {table: chunk for table, chunk in zip(participating, chunks) if chunk is not None}
                outputs = shared.group_values(group, batches, definitions)
                for column, (values, keys) in outputs.items():
                    check(column, keys, values)
                    for row, value in zip(batches[owners[column]], values):
                        row[1][column] = value
                for table, batch in batches.items():
                    if emitted is not None:
                        emitted[table] += len(batch)
                    for ordinal, row, _, _ in batch:
                        store.update(table, ordinal, row)
            if assurance is not None:
                assurance.after_unit(unit, store, counts, shared, emitted)
            completed.append(unit["id"])
            continue
        table = unit["table_id"]
        op = operations.get((table, unit.get("operation")))
        if op and op.kind == "aggregate":
            _aggregate(op, table, store, size, columns, definitions, check, owners)
            aggregates.append({"operation": op.id, "source_table": op.source_table,
                "target_table": table, "phase": "after_source_population", "passed": True})
            if assurance is not None:
                assurance.after_unit(unit, store, counts, shared, None)
            completed.append(unit["id"])
            continue
        emitted = 0
        for batch in store.scan(table, size):
            if assurance is not None:
                emitted += len(batch)
            keys = [row[0] for row in batch]
            if unit["kind"] in ("inherited", "lookup"):
                for column in unit["outputs"]:
                    resolved = [inherited(table, n, data, parents, column) for n, data, parents, _ in batch]
                    values, entities = [v for v, _ in resolved], [key for _, key in resolved]
                    check(column, entities, values)
                    for row, value in zip(batch, values):
                        row[1][column] = value
            elif op and op.kind == "formula":
                column, values = op.outputs[0], []
                for _, data, parents, _ in batch:
                    inputs = {c: read(table, data, parents, c, op.input_paths.get(c)) for c in op.inputs}
                    value = None if any(v is None for v in inputs.values()) else evaluate(op.expression, inputs,
                        scale=op.parameters["scale"].value if "scale" in op.parameters else None, rounding=op.rounding or "half_even")
                    if value is not None:
                        if columns[column].dtype == "integer":
                            if value != int(value):
                                raise ValueError("Integer formula produced a fractional value")
                            value = int(value)
                        else:
                            value = str(value)
                    values.append(value)
                check(column, keys, values)
                for row, value in zip(batch, values):
                    row[1][column] = value
            elif op:
                records = sample_records(registry, op.method, {k: p.value for k, p in op.parameters.items()}, keys,
                    {"seed": seed, "contract_id": op.id, "inputs": [
                        {role: read(table, data, parents, c, op.input_paths.get(c)) for c, role in op.input_fields.items()}
                        for _, data, parents, _ in batch]})
                for column, field in op.output_fields.items():
                    values = [r[field] for r in records]
                    definition = definitions[column]
                    for i, key in enumerate(keys):
                        token = to_json([seed, definition.joint_group or definition.id, "null", key])
                        if int(hashlib.sha256(token.encode()).hexdigest(), 16) / 2**256 < definition.generation.nulls.value["rate"]:
                            values[i] = None
                    check(column, keys, values)
                    for row, value in zip(batch, values):
                        row[1][column] = value
            else:
                column = unit["outputs"][0]
                values = sample_binding(registry, bindings[column], keys, {}, seed)
                check(column, keys, values)
                for row, value in zip(batch, values):
                    row[1][column] = value
            for ordinal, row, _, _ in batch:
                store.update(table, ordinal, row)
        if assurance is not None:
            assurance.after_unit(unit, store, counts, shared, {table: emitted})
        completed.append(unit["id"])
        store.db.commit()
    shared_checks = shared.verify()
    report = materialize(stage, store, plans, registry, counts, seed, size, scenario, plan,
        sources, selected, variation_manifest, relationships, aggregates,
        tables, columns, owners, bindings, definitions)
    execution = {"engine": "column_group_dag", "completed_units": completed,
        "generation_groups": len(groups), "canonical_lookup_copies": 0,
        "canonical_group_retention": "batch_only", "peak_group_entities": shared.peak_group_entities,
        "output_staging": "disk-backed partial rows for consumers, output assembly and validation"}
    report.update(shared_checks=shared_checks, execution=execution)
    manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
    manifest["population_version"] = "column-group-dag-3"
    manifest["execution"].update(execution)
    manifest["shared_plan"] = asdict(shared.plan)
    manifest["generation_groups"] = plan["generation_groups"]
    manifest["shared_resources"] = [asdict(r) for r in registry.data.vocabularies
        if any((g["resource_id"], g["resource_version"]) == (r.id, r.version) for g in groups.values())]
    manifest["shared_checks"] = shared_checks
    atomic_json(stage / "manifest.json", manifest)
    atomic_json(stage / "private" / "shared_checks.json", shared_checks)
    return report
