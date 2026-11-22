"""Population dispatch: dataset-wide shared groups and legacy parent scans."""
import hashlib
import json
import math
import os
import shutil
import tempfile
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import networkx as nx

from .expressions import evaluate
from .method_builder import sample_binding, sample_records, validate_values
from .models import ContractRef, MembershipRule, decode, to_json, occurrence_definition
from .population_config import PopulationScenario, validate_membership, reference_cardinality, validate_reference_membership, check_reference_counts
from .population_plan import build_plan
from .population_store import RowStore
from .registry import atomic_json
from .validator import check_feasibility, validate
from .variations import select, stream


def table_order(bundle, proposals=()):
    """Membership/assembly order; shared value execution follows operation units."""
    if proposals:
        proposals = list(proposals)
        bindings = {b.column_id: b for p in proposals for b in p.bindings}
        return build_plan(bundle, proposals, bindings)["table_order"]
    graph = nx.DiGraph()
    graph.add_nodes_from(t.id for t in bundle.tables)
    graph.add_edges_from((c.foreign_table, t.id) for t in bundle.tables for c in t.columns if c.foreign_table)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Cyclic table dependencies require an explicit population strategy")
    return list(nx.lexicographical_topological_sort(graph))


def _ready_plans(bundle, results, registry, acceptance_spec=None):
    tables = {t.id: t for t in bundle.tables}
    plans = {r.table_id: deepcopy(r.proposal) for r in results}
    if len(plans) != len(results) or set(plans) != set(tables) or any(p is None for p in plans.values()):
        raise ValueError("Population requires one complete proposal for each table")
    for id, proposal in plans.items():
        new, reused = [], {(r.id, r.version): r for r in proposal.reused}
        for definition in proposal.definitions:
            ref = ContractRef(definition.id, definition.version)
            accepted = registry.get(ref)
            if accepted and asdict(accepted) == asdict(definition):
                reused[ref.id, ref.version] = ref
            else:
                new.append(definition)
        proposal.definitions, proposal.reused = new, list(reused.values())
        report = validate(proposal, bundle, registry, requirements=acceptance_spec)
        if not report.executable:
            raise ValueError("Cannot populate unready contract " + tables[id].name + ": " + "; ".join(i.code + ": " + i.message for i in report.issues if i.severity != "warning"))
        if new:
            raise ValueError("Population needs committed contracts in the registry: " + tables[id].name)
    return plans


def _counts(bundle, row_count, row_counts):
    counts = {t.id: row_count for t in bundle.tables}
    explicit = set()
    for name, count in (row_counts or {}).items():
        matches = [t.id for t in bundle.tables if t.id == name or t.name == name]
        if len(matches) != 1:
            raise ValueError("Unknown/ambiguous row-count table: " + name)
        counts[matches[0]] = count
        explicit.add(matches[0])
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Row counts must be nonnegative integers")
    return counts, explicit


def _selected(rule, parent_count, target, seed, fk):
    """Sequential fixed-size selection or reproducible Bernoulli participation."""
    exact = rule.distinct_parents
    natural = rule.children_per_parent is not None or rule.count_method is not None
    if exact is None and rule.participation_probability == 1:
        exact = parent_count if natural else min(parent_count, target)
    if exact is not None and exact > parent_count:
        raise ValueError(f"{fk}: distinct parent coverage {exact} exceeds {parent_count} parents")
    remaining = exact
    rng = stream(seed, "membership", fk)
    for ordinal in range(1, parent_count + 1):
        probability = remaining / (parent_count - ordinal + 1) if exact is not None else rule.participation_probability
        chosen = rng.random() < probability
        if chosen and exact is not None:
            remaining -= 1
        yield ordinal, chosen


def _multiplicities(rule, ordinals, seed, fk, registry):
    if rule.children_per_parent is not None:
        return [rule.children_per_parent] * len(ordinals)
    if not ordinals:
        return []
    counts = [record["value"] for record in sample_records(registry, rule.count_method,
        {k: p.value for k, p in rule.parameters.items()}, ordinals, {"seed": seed, "contract_id": "membership:" + fk})]
    if any(count < 1 for count in counts):
        raise ValueError(f"{fk}: participating parents need positive child counts; use participation for zero counts")
    return counts


def populate(bundle, results, registry, out, *, row_count=100, row_counts=None, seed=42,
             chunk_size=256, scenario=None, acceptance_spec=None, assurance=None):
    """Fixed/count rules determine child totals unless row_counts constrains them.

    Otherwise row_count is an exact target, allocated evenly among selected parents.
    Visible keys need not be integers: internal row ordinals are not visible IDs.
    """
    if type(chunk_size) is not int or chunk_size < 1 or type(seed) is not int:
        raise ValueError("chunk_size must be positive and seed must be an integer")
    scenario = decode(PopulationScenario, asdict(scenario) if isinstance(scenario, PopulationScenario) else scenario or {})
    plans = _ready_plans(bundle, results, registry, acceptance_spec)
    tables = {t.id: t for t in bundle.tables}
    columns = {c.id: c for t in bundle.tables for c in t.columns}
    owners = {c.id: t.id for t in bundle.tables for c in t.columns}
    bindings = {b.column_id: b for p in plans.values() for b in p.bindings}
    definitions = {c: occurrence_definition(registry.get(b.contract), b) for c, b in bindings.items()}
    counts, explicit_counts = _counts(bundle, row_count, row_counts)
    plan = build_plan(bundle, plans.values(), bindings)
    sources = plan["sources"]
    operations = {(p.table_id, op.id): op for p in plans.values() for op in p.dependencies}
    rules = {c: r for p in plans.values() for c, r in p.memberships.items()}
    rules.update(scenario.memberships)
    for c, rule in rules.items():
        if c not in columns or not columns[c].foreign_table:
            raise ValueError("Membership must name a schema FK: " + c)
        validate_membership(rule, registry)
        validate_reference_membership(columns[c], rule)
    if not set(scenario.driving_relationships) <= set(tables):
        raise ValueError("Unknown driving relationship table")
    if not set(scenario.variations) <= set(columns):
        raise ValueError("Unknown variation-selection column")
    for c, n in scenario.exact_value_overlap.items():
        if c not in sources or type(n) is not int or n < 0:
            raise ValueError("Exact visible overlap requires an inherited column and a nonnegative distinct-value count: " + c)
    drivers, selected, variation_manifest = {}, {}, {}
    choosing = set()
    def choose_column(column_id):
        if column_id in selected:
            return selected[column_id]
        if column_id in choosing:
            raise ValueError("Cyclic key representation inheritance: " + column_id)
        choosing.add(column_id)
        column, definition = columns[column_id], definitions[column_id]
        forced = scenario.variations.get(column_id)
        if column.foreign_table and bindings[column_id].representation is None:
            choice = choose_column(column.foreign_column)
            if forced is not None and forced != (choice.id if choice else None):
                raise ValueError("FK representation must match its referenced key: " + column_id)
        else:
            choice = select(definition, seed, column_id, forced=forced)
        choosing.remove(column_id)
        selected[column_id] = choice
        return choice
    for id in plan["table_order"]:
        fks = sorted(c.id for c in tables[id].columns if c.foreign_table)
        driver = scenario.driving_relationships.get(id, fks[0] if fks else None)
        if driver is not None and driver not in fks:
            raise ValueError("Driving relationship must be a local FK: " + str(driver))
        drivers[id] = driver
        for c in fks:
            if c != driver and c in rules:
                raise ValueError("Coverage/count rules on additional parents need an explicit multi-parent scenario; choose this FK as the driver: " + c)
        for column in tables[id].columns:
            definition = definitions[column.id]
            forced = scenario.variations.get(column.id)
            if (column.primary_key or column.foreign_table) and definition.variation_scope == "row" and len(definition.allowed_variations) > 1:
                raise ValueError("Row-mixture key representations need an explicit key mapping: " + column.id)
            choice = choose_column(column.id)
            variation_manifest[column.id] = {"contract": asdict(bindings[column.id].contract),
                "scope": definition.variation_scope, "canonical_unit": definition.canonical_unit,
                "selected": choice.id if choice and definition.variation_scope == "column" else None,
                "allowed": [v.id for v in definition.allowed_variations],
                "alternatives": [asdict(v) for v in definition.allowed_variations],
                "selection": "accepted FK occurrence rendering" if column.foreign_table and bindings[column.id].representation else "FK key compatibility" if column.foreign_table else "scenario restriction" if forced else "contract weights" if definition.allowed_variations and definition.allowed_variations[0].weight is not None else "uniform",
                "note": "no alternatives declared; canonical representation preserved" if not definition.allowed_variations else None,
                "row_selection_counts": {}}
    if acceptance_spec is not None:
        from .acceptance import check_plan, ScenarioAcceptanceError
        preflight = check_plan(bundle, plans.values(), registry, acceptance_spec,
            scenario=asdict(scenario), seed=seed, choices=selected)
        if any(r["hard"] and r["status"] == "failed" for r in preflight["requirements"]):
            raise ScenarioAcceptanceError(preflight)
    if assurance is not None:
        assurance.before_execution(bundle, plans, registry, plan, counts, seed, scenario)
    out = Path(out)
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".population-", dir=out.parent) as temporary:
        stage = Path(temporary)
        if out.exists():
            owned = {"tables", "private", "rows.json", "report.json", "manifest.json", "plan.json", "canonical.sqlite3", "entity_mappings.json"}
            for item in out.iterdir():
                if item.name not in owned:
                    if item.is_dir():
                        shutil.copytree(item, stage / item.name)
                    else:
                        shutil.copy2(item, stage / item.name)
        store = RowStore(stage / "canonical.sqlite3")
        try:
            if plan.get("engine") == "column_group_dag":
                from .grouped_population import execute
                report = execute(bundle, plans, registry, stage, store, counts, explicit_counts, seed,
                    chunk_size, scenario, plan, sources, operations, drivers, rules, selected, variation_manifest,
                    tables, columns, owners, bindings, definitions, assurance=assurance)
            else:
                report = _execute(plans, registry, stage, store, counts, explicit_counts, seed,
                    chunk_size, scenario, plan, sources, operations, drivers, rules, selected, variation_manifest,
                    tables, columns, owners, bindings, definitions)
            manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
            manifest["ontology"] = asdict(bundle.ontology)
            manifest["planning_provenance"] = [{"table_id": r.table_id, "provider_metadata": r.provider_metadata} for r in results]
            if assurance is not None:
                assurance.finish(stage, store, report, manifest, plans, registry, counts, selected, scenario)
            atomic_json(stage / "manifest.json", manifest)
            from .acceptance import attach_acceptance
            from .join_observations import prepare_observations
            prepare_observations(bundle, plans.values(), registry, stage, store, report, manifest)
            # Acceptance binds all generation metadata, including private observations.
            atomic_json(stage / "manifest.json", manifest)
            attach_acceptance(bundle, plans.values(), registry, stage, acceptance_spec, report, manifest, store.db)
            atomic_json(stage / "manifest.json", manifest)
            from .ground_truth import seal_population
            seal_population(bundle, plans.values(), registry, stage, store, report, manifest)
            from .ground_truth import export_ground_truth
            report["ground_truth"] = export_ground_truth(bundle, plans.values(), registry, stage, report=report, store=store)
            report["scenario_ground_truth"] = "declared_pairs_with_measured_observations"
            store.db.commit()
        finally:
            store.close()
        from .ground_truth import finalize_seal
        finalize_seal(stage)
        private = stage / "private"
        private.mkdir(exist_ok=True)
        os.replace(stage / "canonical.sqlite3", private / "canonical.sqlite3")
        os.replace(stage / "entity_mappings.json", private / "entity_mappings.json")
        atomic_json(stage / "report.json", report)
        from .publication import publish_directory
        publish_directory(stage, out)
    return report


def _execute(plans, registry, stage, store, counts, explicit_counts, seed, chunk_size,
             scenario, plan, sources, operations, drivers, rules, selected, variation_manifest,
             tables, columns, owners, bindings, definitions):
    relationship_reports, deferred_reports = [], []

    def parent_context(table_id, ordinal, canonical, pointers, supplied=None):
        cache = dict(supplied or {})
        def get(fk):
            if fk not in cache:
                c = columns[fk]
                n = pointers[fk]
                data, parents = store.additional_parent(c.foreign_table, n)
                cache[fk] = (n, data, parents)
            return cache[fk]
        def source(column_id, path=None):
            if path:
                owner, data, parents = table_id, canonical, pointers
                for i, fk_id in enumerate(path):
                    fk = columns[fk_id]
                    if owners[fk_id] != owner or not fk.foreign_table:
                        raise ValueError("Invalid operation input path: " + column_id)
                    if i == 0:
                        _, data, parents = get(fk_id)
                    else:
                        data, parents = store.additional_parent(fk.foreign_table, parents[fk_id])
                    owner = fk.foreign_table
                if owner != owners[column_id]:
                    raise ValueError("Operation path does not reach input: " + column_id)
                return data[column_id]
            if owners[column_id] == table_id:
                if column_id not in canonical:
                    raise ValueError("Required canonical input is unavailable: " + column_id)
                return canonical[column_id]
            matches = [c.id for c in tables[table_id].columns if c.foreign_table == owners[column_id]]
            if len(matches) != 1:
                raise ValueError("Cross-table input needs one unambiguous direct relationship: " + column_id)
            return get(matches[0])[1][column_id]
        def inherited(column_id):
            c, b = columns[column_id], bindings[column_id]
            if c.foreign_table:
                n, data, _ = get(column_id)
                return data[c.foreign_column], n
            owner, n, data, parents = table_id, ordinal, canonical, pointers
            for i, prop in enumerate(b.entity_path):
                paths = [f for f in tables[owner].columns if f.foreign_table and f.entity_path == [prop]]
                if len(paths) != 1:
                    raise ValueError("Ambiguous inherited entity path: " + column_id)
                fk = paths[0]
                if i == 0:
                    n, data, parents = get(fk.id)
                else:
                    n = parents[fk.id]
                    data, parents = store.additional_parent(fk.foreign_table, n)
                owner = fk.foreign_table
            return data[sources[column_id]], n
        return source, inherited

    def validate_chunk(column, keys, values):
        definition = definitions[column]
        validate_values(definition, keys, values)
        unique = columns[column].primary_key or definition.generation.duplicates.value["policy"] == "unique_per_entity" or (definition.constraints.get("unique") and definition.constraints["unique"].value)
        if unique:
            for key, value in zip(keys, values):
                store.unique(column, value, key)

    def run_steps(id, batch, phase, only=None):
        keys = [row[0] for row in batch]
        contexts = [parent_context(id, n, data, pointers, supplied) for n, data, pointers, supplied in batch]
        for item in plan["steps"][id]:
            if item["phase"] != phase or (only is not None and not set(item["outputs"]) & set(only)):
                continue
            op = operations.get((id, item.get("operation")))
            if op and op.kind == "aggregate":
                continue
            if item["kind"] in ("inherited", "lookup"):
                for output in item["outputs"]:
                    resolved = [context[1](output) for context in contexts]
                    values, entities = [v for v, _ in resolved], [n for _, n in resolved]
                    validate_chunk(output, entities, values)
                    for row, value in zip(batch, values):
                        row[1][output] = value
            elif op and op.kind == "formula":
                if len(op.outputs) != 1:
                    raise ValueError("Formula needs one output: " + op.id)
                output, values = op.outputs[0], []
                for context in contexts:
                    inputs = {c: context[0](c, op.input_paths.get(c)) for c in op.inputs}
                    value = None if any(v is None for v in inputs.values()) else evaluate(op.expression, inputs,
                        scale=op.parameters["scale"].value if "scale" in op.parameters else None, rounding=op.rounding or "half_even")
                    if value is not None:
                        if columns[output].dtype == "integer":
                            if value != int(value):
                                raise ValueError("Integer formula produced a fractional value: " + op.id)
                            value = int(value)
                        else:
                            value = str(value)
                    values.append(value)
                validate_chunk(output, keys, values)
                for row, value in zip(batch, values):
                    row[1][output] = value
            elif op:
                records = sample_records(registry, op.method, {k: p.value for k, p in op.parameters.items()}, keys,
                    {"seed": seed, "contract_id": op.id, "inputs": [{name: context[0](c, op.input_paths.get(c)) for c, name in op.input_fields.items()} for context in contexts]})
                for output, field in op.output_fields.items():
                    definition = definitions[output]
                    values = [r[field] for r in records]
                    rate = definition.generation.nulls.value["rate"]
                    for i, key in enumerate(keys):
                        token = to_json([seed, definition.joint_group or definition.id, "null", key])
                        if int(hashlib.sha256(token.encode()).hexdigest(), 16) / 2 ** 256 < rate:
                            values[i] = None
                    validate_chunk(output, keys, values)
                    for row, value in zip(batch, values):
                        row[1][output] = value
            else:
                output = item["outputs"][0]
                values = sample_binding(registry, bindings[output], keys, {}, seed)
                validate_chunk(output, keys, values)
                for row, value in zip(batch, values):
                    row[1][output] = value

    for id in plan["table_order"]:
        driver = drivers[id]
        base_batch, ordinal = [], 0
        if driver:
            fk = columns[driver]
            rule = rules.get(driver, MembershipRule())
            parent_count = counts[fk.foreign_table]
            natural = rule.children_per_parent is not None or rule.count_method is not None
            if not natural:
                check_reference_counts(fk, counts[id], parent_count)
            if counts[id] and not parent_count and (not natural or id in explicit_counts):
                raise ValueError("Nonempty child references an empty parent: " + driver)
            selected_count = sum(chosen for _, chosen in _selected(rule, parent_count, counts[id], seed, driver))
            target = counts[id]
            cardinality = reference_cardinality(fk)
            if cardinality and not natural and selected_count != target:
                raise ValueError("One-to-one membership must select one distinct parent per child: " + driver)
            if not natural and (target < selected_count or (target and not selected_count)):
                raise ValueError(f"{driver}: {target} child rows are incompatible with {selected_count} participating parents")
            if natural:
                natural_total, selected_ordinals = 0, []
                for n, chosen in _selected(rule, parent_count, target, seed, driver):
                    if chosen:
                        selected_ordinals.append(n)
                    if len(selected_ordinals) == chunk_size:
                        natural_total += sum(_multiplicities(rule, selected_ordinals, seed, driver, registry))
                        selected_ordinals = []
                natural_total += sum(_multiplicities(rule, selected_ordinals, seed, driver, registry))
                if id in explicit_counts and natural_total != target:
                    raise ValueError(f"{driver}: count rule produced {natural_total} rows, conflicting with explicit target {target}")
            if check_feasibility(plans[id], registry, natural_total if natural else target):
                raise ValueError("Requested unique values exceed contract capacity: " + tables[id].name)
            selection = iter(_selected(rule, parent_count, target, seed, driver))
            def scan_rows():
                selected_index = 0
                for parent_batch in store.scan(fk.foreign_table, chunk_size):
                    participating = [row for row in parent_batch if next(selection)[1]]
                    multiplicities = _multiplicities(rule, [r[0] for r in participating], seed, driver, registry) if natural else None
                    for index, (n, data, pointers, _) in enumerate(participating):
                        count = multiplicities[index] if natural else target // selected_count + (selected_index < target % selected_count)
                        if cardinality and count != 1:
                            raise ValueError("One-to-one count rule produced more than one child: " + driver)
                        selected_index += 1
                        for _ in range(count):
                            yield {driver: (n, data, pointers)}
            row_source = scan_rows()
        else:
            if check_feasibility(plans[id], registry, counts[id]):
                raise ValueError("Requested unique values exceed contract capacity: " + tables[id].name)
            row_source = ({} for _ in range(counts[id]))
        effective_total = natural_total if driver and natural else counts[id]
        for column in tables[id].columns:
            if column.foreign_table:
                check_reference_counts(column, effective_total, counts[column.foreign_table])
        for supplied in row_source:
            ordinal += 1
            pointers = {c: item[0] for c, item in supplied.items()}
            for fk_column in tables[id].columns:
                if not fk_column.foreign_table or fk_column.id in pointers:
                    continue
                n = counts[fk_column.foreign_table]
                if not n:
                    raise ValueError("Additional parent is empty: " + fk_column.id)
                if reference_cardinality(fk_column):
                    if ordinal > n:
                        raise ValueError("One-to-one additional parent has insufficient distinct entities: " + fk_column.id)
                    rng = stream(seed, "unique_additional_parent", fk_column.id)
                    multiplier = rng.randrange(1, n + 1)
                    while math.gcd(multiplier, n) != 1:
                        multiplier = multiplier % n + 1
                    pointers[fk_column.id] = (multiplier * (ordinal - 1) + rng.randrange(n)) % n + 1
                else:
                    pointers[fk_column.id] = stream(seed, "additional-parent", fk_column.id, ordinal).randint(1, n)
            base_batch.append((ordinal, {}, pointers, supplied))
            if len(base_batch) == chunk_size:
                run_steps(id, base_batch, "base")
                for n, data, parents, _ in base_batch:
                    store.insert(id, n, data, parents)
                base_batch = []
        if base_batch:
            run_steps(id, base_batch, "base")
            for n, data, parents, _ in base_batch:
                store.insert(id, n, data, parents)
        if driver:
            if natural and id in explicit_counts and ordinal != counts[id]:
                raise ValueError(f"{driver}: count rule produced {ordinal} rows, conflicting with explicit target {counts[id]}")
            relationship_reports.append({"fk": driver, "access": "sequential parent scan", "parent_rows": parent_count,
                "child_rows": ordinal, "distinct_referenced_parents": selected_count,
                "coverage_mode": "exact" if rule.distinct_parents is not None or rule.participation_probability == 1 else "probabilistic",
                "requested_distinct_parents": rule.distinct_parents, "participation_probability": rule.participation_probability,
                "multiplicity": "accepted count method" if rule.count_method else "fixed per parent" if natural else "balanced exact row target"})
        counts[id] = ordinal
        if check_feasibility(plans[id], registry, ordinal):
            raise ValueError("Requested unique values exceed contract capacity: " + tables[id].name)
        store.db.commit()

    finalized = set()
    for output in plan["column_order"]:
        if output not in plan["deferred_columns"] or output in finalized:
            continue
        id = owners[output]
        item = next(item for item in plan["steps"][id] if output in item["outputs"])
        op = operations.get((id, item.get("operation")))
        if op and op.kind == "aggregate":
            _aggregate(op, id, store, chunk_size, columns, definitions, validate_chunk, owners)
            deferred_reports.append({"operation": op.id, "source_table": op.source_table,
                "target_table": id, "phase": "after_source_population", "passed": True})
        else:
            for chunk in store.scan(id, chunk_size):
                batch = [(n, data, parents, None) for n, data, parents, _ in chunk]
                run_steps(id, batch, "deferred", item["outputs"])
                for n, data, _, _ in batch:
                    store.update(id, n, data)
        finalized.update(item["outputs"])
    from .population_output import materialize
    return materialize(stage, store, plans, registry, counts, seed, chunk_size, scenario, plan,
        sources, selected, variation_manifest, relationship_reports, deferred_reports,
        tables, columns, owners, bindings, definitions)


def _aggregate(op, target_table, store, chunk_size, columns, definitions, validate_chunk, owners):
    """Explicit grouping by a source FK to the target PK; Decimal accumulators on disk."""
    if len(op.outputs) != 1 or len(op.group_keys) != 1 or len(op.inputs) != 1:
        raise ValueError("Aggregate needs one value, one grouping FK and one output: " + op.id)
    from .aggregation import grouping, selected_key
    _, target_key = grouping(op, columns, owners, target_table)
    function = op.parameters["function"].value
    if function in ("min", "max") and columns[op.inputs[0]].dtype not in ("integer", "decimal"):
        raise ValueError("Prototype aggregate min/max requires numeric input: " + op.id)
    token = target_table + ":" + op.id
    for chunk in store.scan(op.source_table, chunk_size):
        for _, data, parents, _ in chunk:
            key, value = to_json(selected_key(op, data, parents, store, columns)), data[op.inputs[0]]
            if key == "null" or value is None:
                continue
            previous = store.db.execute("SELECT total,n,low,high FROM aggregate_values WHERE operation=? AND key=?", (token, key)).fetchone()
            x = Decimal(1) if function == "count" else Decimal(str(value))
            total, n, low, high = (Decimal(previous[0]), previous[1], Decimal(previous[2]), Decimal(previous[3])) if previous else (Decimal(0), 0, x, x)
            store.db.execute("INSERT OR REPLACE INTO aggregate_values VALUES (?,?,?,?,?,?)", (token, key, str(total + x), n + 1, str(min(low, x)), str(max(high, x))))
    for chunk in store.scan(target_table, chunk_size):
        for ordinal, data, _, _ in chunk:
            key = to_json(data[target_key])
            result = store.db.execute("SELECT total,n,low,high FROM aggregate_values WHERE operation=? AND key=?", (token, key)).fetchone()
            if result:
                total, n, low, high = result
                value = {"sum": Decimal(total), "count": Decimal(n), "min": Decimal(low), "max": Decimal(high), "mean": Decimal(total) / n}[function]
            else:
                value = Decimal(0) if function in ("sum", "count") else None
            output = op.outputs[0]
            if value is not None:
                if "scale" in op.parameters:
                    value = evaluate({"literal": str(value)}, {}, scale=op.parameters["scale"].value, rounding=op.rounding or "half_even")
                if definitions[output].dtype == "integer":
                    if value != value.to_integral_value():
                        raise ValueError("Aggregate needs explicit rounding for fractional integer output: " + op.id)
                    value = int(value)
                else:
                    value = str(value)
            validate_chunk(output, [ordinal], [value])
            data[output] = value
            store.update(target_table, ordinal, data)
