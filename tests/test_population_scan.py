"""Behavioral checks for the parent-scan algorithm and its materialized outputs."""
import copy
import json
import sqlite3
from collections import Counter
from dataclasses import asdict
from decimal import Decimal

import pytest

from contracts.demo import reviewed_profile
from contracts.method_builder import accept_method
from contracts.models import (AttributeContract, Binding, ContractRef, Dependency, Expression,
    Identity, InputColumn, InputTable, MembershipRule, MethodSpec, Parameter, Variation,
    PlanResult, Proposal, Relationship)
from contracts.population import populate
from contracts.population_config import PopulationScenario
from contracts.population_store import RowStore
from contracts.registry import contract_id
from contracts.validator import validate
from examples.contracts.population_scan import EV, NS, fixture


def run(tmp_path, *, scenario=None, chunk_size=7, seed=42, row_counts=None, prepared=None):
    bundle, results, registry = prepared or fixture()
    report = populate(bundle, results, registry, tmp_path, row_counts=row_counts or {"Accounts": 12},
        seed=seed, chunk_size=chunk_size, scenario=scenario)
    return report, json.loads((tmp_path / "rows.json").read_text()), json.loads((tmp_path / "manifest.json").read_text())


def canonical(path):
    with sqlite3.connect(path / "private" / "canonical.sqlite3") as db:
        return {t: [json.loads(c) for c, in db.execute("SELECT canonical FROM rows WHERE tab=? ORDER BY ordinal", (t,))]
            for t in ("accounts", "transactions")}


def test_string_keys_parent_scan_repeated_fks_and_deferred_aggregates(tmp_path, monkeypatch):
    # Generation must consume the supplied row directly; no additional-parent lookups.
    def forbidden(*args):
        raise AssertionError("simple scan used an additional-parent lookup")
    monkeypatch.setattr(RowStore, "additional_parent", forbidden)
    report, rows, manifest = run(tmp_path)
    parents = {r["Account ID"] for r in rows["Accounts"]}
    assert all(isinstance(k, str) and k.startswith("acct ") for k in parents)
    frequencies = Counter(r["Account ID"] for r in rows["Transactions"])
    assert set(frequencies) <= parents
    assert len(frequencies) == 8 and set(frequencies.values()) == {4}
    assert report["total_rows"] == 44
    assert all(c["passed"] for c in report["pk_checks"] + report["fk_checks"] + report["semantic_checks"])
    assert report["aggregate_checks"][0]["phase"] == "after_source_population"
    data = canonical(tmp_path)
    weights = {r["account.id"]: r["account.weight"] for r in data["accounts"]}
    for row in data["transactions"]:
        assert row["transaction.weight"] == weights[row["transaction.account"]]
        assert Decimal(row["transaction.total"]) == row["transaction.quantity"] * Decimal(row["transaction.price"])
    for account in data["accounts"]:
        expected = sum((Decimal(r["transaction.total"]) for r in data["transactions"] if r["transaction.account"] == account["account.id"]), Decimal(0))
        assert Decimal(account["account.total"]) == expected
    assert manifest["execution"]["additional_parent_reads"] == 0
    assert manifest["generators"] and manifest["contracts"]
    steps = json.loads((tmp_path / "plan.json").read_text())["steps"]["transactions"]
    order = [c for step in steps for c in step["outputs"]]
    assert order.index("transaction.quantity") < order.index("transaction.total")
    assert order.index("transaction.price") < order.index("transaction.total")


def test_chunk_size_invariance_and_random_variation_reproducibility(tmp_path):
    results = [run(tmp_path / str(n), chunk_size=n) for n in (1, 7, 500)]
    for report, rows, manifest in results[1:]:
        assert rows == results[0][1]
        assert report == results[0][0]
        assert manifest["variations"] == results[0][2]["variations"]
    assert (tmp_path / "1" / "rows.json").read_bytes() == (tmp_path / "500" / "rows.json").read_bytes()
    for column in ("account.weight", "transaction.weight"):
        v = results[0][2]["variations"][column]
        assert v["selected"] in v["allowed"] and v["scope"] == "column"


def test_unit_variation_changes_rendering_without_resampling_values(tmp_path):
    kg = {"account.weight": "kilograms", "transaction.weight": "kilograms"}
    lb = {"account.weight": "kilograms", "transaction.weight": "pounds"}
    _, first, _ = run(tmp_path / "kg", scenario={"variations": kg})
    report, second, manifest = run(tmp_path / "lb", scenario={"variations": lb})
    assert canonical(tmp_path / "kg") == canonical(tmp_path / "lb")
    assert first["Accounts"] == second["Accounts"]
    weights = {r["Account ID"]: Decimal(r["Weight"]) for r in second["Accounts"]}
    for row in second["Transactions"]:
        expected = weights[row["Account ID"]] * Decimal("2.20462262185")
        assert abs(Decimal(row["Account Weight"]) - expected) <= Decimal("0.0005")
    assert report["overlap_checks"]["transaction.weight"]["exact_visible_value_overlap"] == 0
    assert manifest["variations"]["transaction.weight"]["alternatives"][1]["unit"] == "lb"


def test_exact_visible_overlap_is_distinct_from_entity_coverage(tmp_path):
    scenario = {"variations": {"account.weight": "kilograms", "transaction.weight": "kilograms"},
        "exact_value_overlap": {"transaction.weight": 8}}
    report, _, _ = run(tmp_path / "ok", scenario=scenario)
    assert report["relationships"][0]["distinct_referenced_parents"] == 8
    assert report["overlap_checks"]["transaction.weight"]["exact_visible_value_overlap"] == 8
    scenario["variations"]["transaction.weight"] = "pounds"
    with pytest.raises(ValueError, match="Infeasible exact visible overlap"):
        run(tmp_path / "bad", scenario=scenario)
    assert not (tmp_path / "bad" / "report.json").exists()
    assert not (tmp_path / "bad" / "tables").exists()


def test_exact_coverage_and_exact_rows_are_separate(tmp_path):
    scenario = PopulationScenario(memberships={"transaction.account": MembershipRule(distinct_parents=3)})
    report, rows, _ = run(tmp_path, scenario=scenario, row_counts={"Accounts": 12, "Transactions": 31})
    counts = Counter(r["Account ID"] for r in rows["Transactions"])
    assert len(counts) == 3 and sum(counts.values()) == 31
    assert report["relationships"][0]["coverage_mode"] == "exact"


def test_probabilistic_participation_and_count_method(tmp_path):
    probabilistic = MembershipRule(participation_probability=0.25, children_per_parent=2)
    report, rows, _ = run(tmp_path / "prob", scenario=PopulationScenario(memberships={"transaction.account": probabilistic}), row_counts={"Accounts": 200})
    counts = Counter(r["Account ID"] for r in rows["Transactions"])
    assert 25 < len(counts) < 75 and set(counts.values()) == {2}
    assert report["relationships"][0]["coverage_mode"] == "probabilistic"
    random_counts = MembershipRule(distinct_parents=8, count_method=ContractRef("sample_integer", "1"),
        parameters={"min": Parameter(1, EV), "max": Parameter(5, EV)})
    _, rows, _ = run(tmp_path / "count", scenario=PopulationScenario(memberships={"transaction.account": random_counts}))
    frequencies = Counter(r["Account ID"] for r in rows["Transactions"])
    assert len(frequencies) == 8 and all(1 <= n <= 5 for n in frequencies.values())
    assert len(set(frequencies.values())) > 1


def test_row_mixture_scope_and_single_or_no_variation(tmp_path):
    bundle, results, registry = fixture()
    weight = registry.get(results[0].proposal.bindings[1].contract)
    weight.variation_scope = "row"
    with pytest.raises(ValueError, match="Unit variations must use column scope"):
        run(tmp_path / "mixture", prepared=(bundle, results, registry))
    weight.variation_scope = "column"
    weight.allowed_variations = [weight.allowed_variations[1]]
    _, _, manifest = run(tmp_path / "single", prepared=(bundle, results, registry))
    assert manifest["variations"]["account.weight"]["selected"] == "pounds"
    assert "no alternatives" in manifest["variations"]["account.id"]["note"]


@pytest.mark.parametrize("rule,counts,message", [
    (MembershipRule(distinct_parents=13), {"Accounts": 12}, "exceeds"),
    (MembershipRule(distinct_parents=8), {"Accounts": 12, "Transactions": 3}, "incompatible"),
    (MembershipRule(distinct_parents=8, children_per_parent=4), {"Accounts": 12, "Transactions": 20}, "conflicting"),
    (MembershipRule(participation_probability=0), {"Accounts": 12, "Transactions": 20}, "incompatible"),
    (MembershipRule(distinct_parents=2, participation_probability=0.5), {"Accounts": 12}, "not both"),
])
def test_infeasible_memberships_fail_without_publishing(tmp_path, rule, counts, message):
    with pytest.raises(ValueError, match=message):
        run(tmp_path, scenario=PopulationScenario(memberships={"transaction.account": rule}), row_counts=counts)
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("kind", ["missing_method", "missing_mapping", "collision", "rounding", "unknown_selection"])
def test_unavailable_or_invalid_transformations_fail(tmp_path, kind):
    bundle, results, registry = fixture()
    weight = registry.get(results[0].proposal.bindings[1].contract)
    if kind == "unknown_selection":
        scenario = {"variations": {"account.weight": "invented"}}
    else:
        scenario = None
        if kind == "missing_method":
            weight.allowed_variations = [Variation("bad", "method", EV, method=ContractRef("missing", "1"))]
        elif kind == "missing_mapping":
            weight.allowed_variations = [Variation("bad", "mapping", EV, mapping={'"absent"': "3"})]
        elif kind == "collision":
            weight.allowed_variations = [Variation("bad", "affine", EV, factor="0.00001", scale=0, tolerance="1")]
        else:
            weight.allowed_variations = [Variation("bad", "affine", EV, factor="2.20462262185", scale=0, tolerance="0")]
    with pytest.raises(ValueError, match="variation|mapping|collision|rounding"):
        run(tmp_path, prepared=(bundle, results, registry), scenario=scenario)


def add_input_operation(prepared, *, joint=False):
    bundle, results, registry = prepared
    method = MethodSpec("reviewed_inputs", "1", "Test input-aware operation", {"value": "boolean", **({"label": "string"} if joint else {})},
        {"type": "object", "properties": {}, "additionalProperties": False}, inputs={"quantity": "integer"},
        implementation='def generate(context, parameters, entity_keys):\n    inputs = context.get("inputs", [{"quantity": 0}] * len(entity_keys))\n    return [{"value": r["quantity"] > 4' + (', "label": str(r["quantity"])' if joint else '') + '} for r in inputs]\n')
    assert accept_method(registry, method, {}, context={"seed": 17, "inputs": [{"quantity": 2}, {"quantity": 7}, {"quantity": 2}]})["passed"]
    op_id = "input_group" if joint else "input_condition"
    outputs = {}
    for prop, dtype, field in [("large", "boolean", "value")] + ([("quantityLabel", "string", "label")] if joint else []):
        c = InputColumn("transaction." + prop, prop, dtype, Identity(NS + "Transaction", NS + prop))
        bundle.tables[1].columns.append(c)
        profile = reviewed_profile("joint" if joint else "conditional", {}, {"kind": dtype}, "Reviewed input-based fixture.", EV,
            dependencies=[{"kind": "joint" if joint else "conditional", "inputs": [registry.get(results[1].proposal.bindings[3].contract).id]}])
        d = AttributeContract(contract_id(c.identity), "1", c.identity, dtype, "derived", EV, ContractRef(method.id, "1"),
            output_field=field, generation=profile, joint_group=op_id if joint else None)
        registry.add_contract(d)
        ref = ContractRef(d.id, d.version)
        results[1].proposal.reused.append(ref)
        results[1].proposal.bindings.append(Binding(c.id, ref, "conditional"))
        outputs[c.id] = field
    results[1].proposal.dependencies.append(Dependency(op_id, "joint" if joint else "conditional", ["transaction.quantity"], list(outputs), EV,
        scope="entity" if joint else "row", method=ContractRef(method.id, "1"), input_fields={"transaction.quantity": "quantity"}, output_fields=outputs))
    return prepared


@pytest.mark.parametrize("joint", [False, True])
def test_conditional_and_joint_methods_receive_actual_inputs(tmp_path, joint):
    prepared = add_input_operation(fixture(), joint=joint)
    _, rows, _ = run(tmp_path, prepared=prepared)
    assert all(row["large"] == (row["Quantity"] > 4) for row in rows["Transactions"])
    if joint:
        assert all(row["quantityLabel"] == str(row["Quantity"]) for row in rows["Transactions"])


def test_bad_references_shared_context_and_cycles_are_actionable(tmp_path):
    bundle, results, registry = fixture()
    bundle.tables[1].columns[1].foreign_column = "missing"
    with pytest.raises(ValueError, match="foreign_endpoint"):
        run(tmp_path / "reference", prepared=(bundle, results, registry))
    bundle, results, registry = fixture()
    bundle.tables[1].columns[2].identity = Identity(NS + "Account", NS + "weight", {"observation": "different"})
    with pytest.raises(ValueError, match="binding_identity"):
        run(tmp_path / "context", prepared=(bundle, results, registry))
    bundle, results, registry = fixture()
    op = results[1].proposal.dependencies[-1]
    op.inputs.append("transaction.total")
    op.expression = Expression("add", [{"column": c} for c in op.inputs])
    with pytest.raises(ValueError, match="cycle|Cyclic"):
        run(tmp_path / "cycle", prepared=(bundle, results, registry))


def test_additional_parent_uses_bounded_access_without_cross_product(tmp_path):
    bundle, results, registry = fixture()
    identity = Identity(NS + "Region", NS + "regionID")
    c = InputColumn("region.id", "Region ID", "string", identity, primary_key=True)
    bundle.tables.append(InputTable("regions", "Regions", [NS + "Region"], [c]))
    d = copy.deepcopy(registry.get(results[0].proposal.bindings[0].contract))
    d.identity, d.id = identity, contract_id(identity)
    d.parameters = {"prefix": Parameter("region", EV)}
    registry.add_contract(d)
    ref = ContractRef(d.id, d.version)
    p = Proposal("regions", [], [ref], [Binding(c.id, ref, "base")],
        assumptions=["Reviewed synthetic regions"], row_meaning=Parameter("one row per region", EV))
    results.append(PlanResult("regions", p, validate(p, bundle, registry)))
    foreign = InputColumn("transaction.region", "Region ID", "string", identity,
        entity_path=[NS + "region"], foreign_table="regions", foreign_column="region.id")
    bundle.tables[1].columns.append(foreign)
    bundle.relationships.append(Relationship(NS + "region", NS + "Transaction", NS + "Region", EV))
    results[1].proposal.reused.append(ref)
    results[1].proposal.bindings.append(Binding(foreign.id, ref, "reference", foreign.entity_path, "referenced_entity", identity.owner_iri))
    _, rows, manifest = run(tmp_path, prepared=(bundle, results, registry), row_counts={"Accounts": 12, "Regions": 3})
    assert len(rows["Transactions"]) == 32
    assert {r["Region ID"] for r in rows["Transactions"]} <= {r["Region ID"] for r in rows["Regions"]}
    assert manifest["execution"]["additional_parent_reads"] == 32
    assert manifest["execution"]["additional_parent_cache_rows"] == 128


def test_inheritance_of_deferred_aggregate_is_finalized_later(tmp_path):
    bundle, results, registry = fixture()
    source = bundle.tables[0].columns[2]
    c = InputColumn("transaction.accountTotal", "Account Transaction Total", "decimal", source.identity, entity_path=[NS + "account"])
    bundle.tables[1].columns.append(c)
    ref = results[0].proposal.bindings[2].contract
    results[1].proposal.reused.append(ref)
    results[1].proposal.bindings.append(Binding(c.id, ref, "reference", c.entity_path, "referenced_entity", source.identity.owner_iri))
    results[1].proposal.dependencies.append(Dependency("deferred_total_lookup", "lookup", ["transaction.account", "account.total"], [c.id], EV,
        scope="entity", source_table="accounts"))
    _, rows, _ = run(tmp_path, prepared=(bundle, results, registry))
    totals = {r["Account ID"]: r["Transaction Total"] for r in rows["Accounts"]}
    assert all(r["Account Transaction Total"] == totals[r["Account ID"]] for r in rows["Transactions"])


@pytest.mark.parametrize("field,message", [("transaction.total", "formula mismatch"), ("transaction.weight", "inherited fact mismatch")])
def test_independent_materialized_checks_detect_corruption(tmp_path, monkeypatch, field, message):
    insert = RowStore.insert
    def corrupted(self, table, ordinal, data, pointers):
        data = dict(data)
        if table == "transactions":
            data[field] = str(Decimal(data[field]) + 1)
        return insert(self, table, ordinal, data, pointers)
    monkeypatch.setattr(RowStore, "insert", corrupted)
    with pytest.raises(ValueError, match=message):
        run(tmp_path)
    assert not (tmp_path / "report.json").exists()


def test_finite_capacity_and_aggregate_group_scope_fail_explicitly(tmp_path):
    bundle, results, registry = fixture()
    d = registry.get(results[1].proposal.bindings[0].contract)
    d.generation.cardinality.value["capacity"] = 4
    with pytest.raises(ValueError, match="capacity"):
        run(tmp_path / "capacity", prepared=(bundle, results, registry))
    bundle, results, registry = fixture()
    results[0].proposal.dependencies[0].group_keys = ["transaction.quantity"]
    with pytest.raises(ValueError, match="grouping"):
        run(tmp_path / "group", prepared=(bundle, results, registry))


@pytest.mark.parametrize("function", ["count", "min", "max", "mean"])
def test_other_aggregate_functions_and_explicit_grouping(tmp_path, function):
    bundle, results, registry = fixture()
    results[0].proposal.dependencies[0].parameters["function"] = Parameter(function, EV)
    results[1].proposal.memberships["transaction.account"].distinct_parents = 12
    run(tmp_path, prepared=(bundle, results, registry))
    data = canonical(tmp_path)
    for parent in data["accounts"]:
        values = [Decimal(r["transaction.total"]) for r in data["transactions"] if r["transaction.account"] == parent["account.id"]]
        expected = {"count": Decimal(len(values)), "min": min(values), "max": max(values), "mean": sum(values) / len(values)}[function]
        assert Decimal(parent["account.total"]) == expected.quantize(Decimal("0.01"))


def test_mapping_and_accepted_transformation_are_executable(tmp_path):
    run(tmp_path / "baseline")
    original = canonical(tmp_path / "baseline")
    for kind in ("mapping", "method"):
        bundle, results, registry = fixture()
        weight = registry.get(results[0].proposal.bindings[1].contract)
        weight.canonical_unit = None  # Generic numeric encoding test, not a physical unit conversion.
        if kind == "mapping":
            weight.allowed_variations = [Variation("twice", "mapping", EV, mapping={json.dumps(r["account.weight"]): str(Decimal(r["account.weight"]) * 2) for r in original["accounts"]})]
        else:
            spec = MethodSpec("scale_weight", "1", "Reviewed decimal scaling transform", {"value": "decimal"},
                {"type": "object", "properties": {}, "additionalProperties": False}, inputs={"value": "decimal"}, imports=["decimal"],
                implementation='def generate(context, parameters, entity_keys):\n    from decimal import Decimal\n    inputs = context.get("inputs", [{"value": "1"}] * len(entity_keys))\n    return [{"value": str(Decimal(r["value"]) * 2)} for r in inputs]\n')
            assert accept_method(registry, spec, {}, context={"seed": 17, "inputs": [{"value": "1.25"}, {"value": "2.5"}, {"value": "1.25"}]})["passed"]
            weight.allowed_variations = [Variation("twice", "method", EV, method=ContractRef(spec.id, spec.version))]
        _, rows, _ = run(tmp_path / kind, prepared=(bundle, results, registry))
        for source, visible in zip(original["accounts"], rows["Accounts"]):
            assert Decimal(visible["Weight"]) == Decimal(source["account.weight"]) * 2


def test_selection_weights_and_compact_contract_passthrough(tmp_path):
    from contracts import Planner
    from contracts.decisions import GenerationDecision, assemble_proposal
    from contracts.demo import demo_bundle
    bundle, results, registry = fixture()
    weight = registry.get(results[0].proposal.bindings[1].contract)
    weight.allowed_variations[0].weight, weight.allowed_variations[1].weight = 1, 0
    _, _, manifest = run(tmp_path / "weights", prepared=(bundle, results, registry))
    assert all(manifest["variations"][c]["selected"] == "kilograms" for c in ("account.weight", "transaction.weight"))
    bundle = demo_bundle()
    payload = Planner(registry, None, tmp_path / "planning")._payload(bundle, bundle.tables[0])
    d = GenerationDecision("synthetic_name", {"prefix": "Person"}, "Synthetic labels", {}, 0, False,
        allowed_variations=[Variation("canonical_name", "identity", EV)])
    proposal = assemble_proposal(payload, {"persons.name": asdict(d)}, "test-provider")
    assert proposal.definitions[1].allowed_variations[0].id == "canonical_name"
    assert validate(proposal, bundle, registry).executable


def test_aggregate_check_detects_materialized_corruption(tmp_path, monkeypatch):
    update = RowStore.update
    def corrupted(self, table, ordinal, data):
        data = dict(data)
        if table == "accounts":
            data["account.total"] = str(Decimal(data["account.total"]) + 1)
        return update(self, table, ordinal, data)
    monkeypatch.setattr(RowStore, "update", corrupted)
    with pytest.raises(ValueError, match="aggregate mismatch"):
        run(tmp_path)


def test_example_cli_writes_reviewable_contracts_and_resource_measurement(tmp_path, monkeypatch):
    from scripts import run_population_example
    monkeypatch.setattr("sys.argv", ["run_population_example", "--out", str(tmp_path), "--chunk-size", "3", "--measure-memory"])
    assert run_population_example.main() == 0
    assert json.loads((tmp_path / "contracts.json").read_text())["authorship"] == "reviewed offline fixture"
    assert json.loads((tmp_path / "population" / "report.json").read_text())["total_rows"] == 44
    measurement = json.loads((tmp_path / "execution_measurements.json").read_text())
    assert measurement["python_traced_peak_bytes"] > 0 and measurement["rows"] == 44


def test_derived_arithmetic_uses_precise_canonical_parent_not_rendered_units(tmp_path):
    bundle, results, registry = fixture()
    op = results[1].proposal.dependencies[-1]
    op.inputs = ["transaction.quantity", "transaction.weight"]
    op.expression = Expression("multiply", [{"column": c} for c in op.inputs])
    total = registry.get(results[1].proposal.bindings[-1].contract)
    total.generation.dependencies.value = [{"kind": "formula", "inputs": [registry.get(results[1].proposal.bindings[i].contract).id for i in (3, 2)]}]
    _, rows, _ = run(tmp_path, prepared=(bundle, results, registry),
        scenario={"variations": {"account.weight": "pounds", "transaction.weight": "pounds"}})
    data = canonical(tmp_path)
    for source, visible in zip(data["transactions"], rows["Transactions"]):
        expected = (Decimal(source["transaction.weight"]) * source["transaction.quantity"]).quantize(Decimal("0.01"))
        assert Decimal(visible["Total"]) == expected
        assert Decimal(visible["Account Weight"]) != Decimal(source["transaction.weight"])
