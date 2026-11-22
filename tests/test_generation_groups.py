"""Operation/group DAG regressions; these are not ontology or scale experiments."""
from copy import deepcopy
from dataclasses import asdict
import json
import sqlite3

import pytest

from contracts import FakeAdapter, Planner
from contracts.models import Identity, InputBundle, InputColumn, InputTable, OntologyContext, to_json
from contracts.population import populate
from contracts.shared_models import ColumnRelationship, ResourceAssignment, SharedPlan, SharedRendering
from contracts.shared_planning import validate_shared
from tests.test_shared_resources import keyed_fixture, plan_and_run, registry


def test_three_equivalent_columns_are_one_generator_without_source_value_cache(tmp_path):
    data, shared = keyed_fixture()
    data.tables.append(InputTable("Gamma", "Gamma", ["urn:Gamma"], [
        InputColumn("Gamma.id", "id", "integer", Identity("urn:Gamma", "urn:Gamma:id"), primary_key=True),
        InputColumn("Gamma.key", "key", "string", Identity("urn:Gamma", "urn:key")),
        InputColumn("Gamma.label", "label", "string", Identity("urn:Gamma", "urn:label"))]))
    shared.assignments.append(ResourceAssignment("Gamma.key", "keys", "1", "key", "A repeated key from the declared domain",
        group="keys", anchor=True, weights=[1, 0, 0, 0]))
    # A -> B -> C is normalized to one operation, not a chain of copies.
    shared.relationships.append(ColumnRelationship("third-label", "keyed_reuse", "Beta.label", "Gamma.label",
        "Third occurrence of the same key-owned value", source_key="Beta.key", target_key="Gamma.key",
        rendering=SharedRendering("case", case="lower")))
    _, _, _, report, rows = plan_and_run(tmp_path, data, shared, rows={"Alpha": 12, "Beta": 18, "Gamma": 5}, chunk=2)
    canonical = {row["key"]: row["label"] for row in rows["Alpha"]}
    assert all(row["label"] == canonical[row["key"]].upper() for row in rows["Beta"])
    assert all(row["label"] == canonical[row["key"]].lower() for row in rows["Gamma"])
    plan = json.loads((tmp_path / "population/plan.json").read_text())
    group = next(g for g in plan["generation_groups"] if g["kind"] == "equivalent_values")
    assert set(group["outputs"]) == {"Alpha.label", "Beta.label", "Gamma.label"}
    assert set(group["inputs"]) == {"Alpha.key", "Beta.key", "Gamma.key"}
    assert report["execution"]["canonical_lookup_copies"] == 0
    assert report["execution"]["peak_group_entities"] <= 3 * 2
    with sqlite3.connect(tmp_path / "population/private/canonical.sqlite3") as db:
        names = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "shared_key_values" not in names


def test_symmetric_equivalence_is_collapsed_instead_of_reported_as_a_cycle(tmp_path):
    data, shared = keyed_fixture()
    shared.relationships.append(ColumnRelationship("reverse-equivalence", "keyed_reuse", "Beta.label", "Alpha.label",
        "The same semantic relationship in reverse", source_key="Beta.key", target_key="Alpha.key"))
    _, _, _, report, rows = plan_and_run(tmp_path, data, shared)
    assert all(c["passed"] for c in report["shared_checks"])
    plan = json.loads((tmp_path / "population/plan.json").read_text())
    assert len([g for g in plan["generation_groups"] if g["kind"] == "equivalent_values"]) == 1


def test_one_table_can_have_different_entity_roles_in_the_same_semantic_group(tmp_path):
    data, shared = keyed_fixture()
    data.tables[1].columns.extend([
        InputColumn("Beta.other_key", "other_key", "string", Identity("urn:Beta", "urn:other_key")),
        InputColumn("Beta.other_label", "other_label", "string", Identity("urn:Beta", "urn:other_label"))])
    shared.assignments.append(ResourceAssignment("Beta.other_key", "keys", "1", "key", "A different entity role in the same row",
        group="other_key", anchor=True, weights=[1, 0, 0, 0]))
    shared.relationships.append(ColumnRelationship("other-role", "keyed_reuse", "Alpha.label", "Beta.other_label",
        "Equivalent attribute for another independently keyed entity role", source_key="Alpha.key", target_key="Beta.other_key",
        rendering=SharedRendering("case", case="lower")))
    _, _, _, _, rows = plan_and_run(tmp_path, data, shared)
    names = {r["key"]: r["label"] for r in rows["Alpha"]}
    assert all(r["other_label"] == names[r["other_key"]].lower() for r in rows["Beta"])
    assert any(r["other_key"] != r["key"] and r["other_label"].upper() != r["label"] for r in rows["Beta"])


def test_opposite_table_directions_execute_as_ordered_groups(tmp_path):
    data, shared = keyed_fixture()
    for table in data.tables:
        table.columns.append(InputColumn(table.id + ".second", "second", "string", Identity("urn:" + table.id, "urn:second")))
    shared.assignments.append(ResourceAssignment("Beta.second", "labels", "1", "label", "A second law conditioned on the first group's value", group="second", anchor=True))
    shared.relationships.append(ColumnRelationship("second-group", "keyed_reuse", "Beta.second", "Alpha.second",
        "An independent generation group in the opposite table direction", source_key="Beta.label", target_key="Alpha.label"))
    _, _, _, _, rows = plan_and_run(tmp_path, data, shared)
    plan = json.loads((tmp_path / "population/plan.json").read_text())
    units = plan["execution_units"]
    first = next(i for i, unit in enumerate(units) if "Alpha.label" in unit["outputs"])
    second = next(i for i, unit in enumerate(units) if "Beta.second" in unit["outputs"])
    assert first < second
    assert set(units[first]["outputs"]) == {"Alpha.label", "Beta.label"}
    assert set(units[second]["outputs"]) == {"Alpha.second", "Beta.second"}
    assert not {"Alpha.label", "Beta.label"} & set(units[first]["inputs"])
    expected = {row["key"]: row["second"] for row in rows["Beta"]}
    assert all(row["second"] == expected[row["key"]] for row in rows["Alpha"])


def test_true_cycle_between_two_group_generators_is_rejected(tmp_path):
    data, shared = keyed_fixture()
    for table in data.tables:
        table.columns.append(InputColumn(table.id + ".second", "second", "string", Identity("urn:" + table.id, "urn:second")))
    shared.assignments.append(ResourceAssignment("Beta.second", "labels", "1", "label", "Second group's seed", group="second", anchor=True))
    shared.relationships[-1].source_key = "Alpha.second"
    shared.relationships[-1].target_key = "Beta.second"
    shared.relationships.append(ColumnRelationship("actual-cycle", "keyed_reuse", "Beta.second", "Alpha.second",
        "Second group consumes the first group's outputs", source_key="Beta.label", target_key="Alpha.label"))
    with pytest.raises(ValueError, match="cyclic generation-group"):
        validate_shared(data, shared, registry(tmp_path))


def test_equivalent_member_can_supply_the_same_compatible_seed_law(tmp_path):
    data, shared = keyed_fixture()
    shared.assignments.append(ResourceAssignment("Beta.label", "labels", "1", "label", "Same compatible group law", group="labels", anchor=True))
    _, _, _, report, _ = plan_and_run(tmp_path, data, shared)
    assert all(c["passed"] for c in report["shared_checks"])


def test_conflicting_renderings_are_not_hidden_by_group_collapse(tmp_path):
    data, shared = keyed_fixture()
    other = deepcopy(shared.relationships[-1])
    other.id = "conflicting-rendering"
    other.rendering = SharedRendering("case", case="lower")
    shared.relationships.append(other)
    with pytest.raises(ValueError, match="Conflicting semantic renderings"):
        validate_shared(data, shared, registry(tmp_path))


def test_cross_table_formula_can_follow_a_group_before_its_table_is_complete(tmp_path):
    data, shared = keyed_fixture()
    for table in data.tables:
        next(c for c in table.columns if c.name == "label").dtype = "integer"
    resource = shared.resources[1]
    resource.kind, resource.fields = "records", {"label": "integer"}
    resource.records = [{"label": n} for n in range(1, 5)]
    resource.components, resource.template, resource.suffix_capacity = {}, None, 1
    shared.relationships[-1].rendering = None
    data.tables[0].columns.extend([
        InputColumn("Alpha.parent", "parent", "integer", Identity("urn:Beta", "urn:Beta:id"),
            entity_path=["urn:parent"], foreign_table="Beta", foreign_column="Beta.id"),
        InputColumn("Alpha.total", "total", "integer", Identity("urn:Alpha", "urn:total"))])

    def respond(request):
        if "attribute_handles" in request.payload:
            return to_json(shared)
        path = next(ref for ref, description in request.payload["relations"].items() if description == "Alpha.parent")
        return to_json({"decisions": [{"target": "Alpha.total", "kind": "formula", "rationale": "An explicit synthetic arithmetic dependency",
            "sources": [{"attribute_ref": "Beta.label", "relation_ref": path}],
            "expression": {"op": "add", "args": [{"column": "Beta.label"}, {"literal": 1}]}}]})
    _, _, _, _, rows = plan_and_run(tmp_path, data, shared, provider=FakeAdapter(respond))
    parents = {row["id"]: int(row["label"]) for row in rows["Beta"]}
    assert all(int(row["total"]) == parents[row["parent"]] + 1 for row in rows["Alpha"])
    plan = json.loads((tmp_path / "population/plan.json").read_text())
    assert plan["membership_order"] == ["Beta", "Alpha"]
    units = plan["execution_units"]
    label = next(i for i, u in enumerate(units) if "Alpha.label" in u["outputs"])
    total = next(i for i, u in enumerate(units) if "Alpha.total" in u["outputs"])
    assert label < total and "Beta.label" in units[label]["outputs"]


def test_aggregates_and_memberships_execute_in_the_group_dag(tmp_path):
    from examples.contracts.population_scan import fixture
    data, results, reg = fixture()
    for result in results:
        result.proposal.planning["shared_plan"] = asdict(SharedPlan())
    report = populate(data, results, reg, tmp_path / "population", row_counts={"Accounts": 12}, chunk_size=3)
    assert report["execution"]["engine"] == "column_group_dag"
    assert report["aggregate_checks"] and all(c["passed"] for c in report["aggregate_checks"])
    assert report["total_rows"] == 44


def cyclic_fk_inputs():
    tables = []
    for name, parent in (("Alpha", "Beta"), ("Beta", "Alpha")):
        tables.append(InputTable(name, name, ["urn:" + name], [
            InputColumn(name + ".id", "id", "integer", Identity("urn:" + name, "urn:" + name + ":id"), primary_key=True),
            InputColumn(name + ".peer", "peer", "integer", Identity("urn:" + parent, "urn:" + parent + ":id"),
                entity_path=["urn:peer:" + parent], foreign_table=parent, foreign_column=parent + ".id")]))
    return InputBundle(OntologyContext("normalized:cyclic-fk", "cycle-fixture"), tables)


def test_cyclic_tables_with_acyclic_column_dependencies_are_executable(tmp_path):
    data = cyclic_fk_inputs()
    reg = registry(tmp_path)
    planner = Planner(reg, None, tmp_path / "planning", shared_plan=SharedPlan())
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results)
    compiled = json.loads((tmp_path / "planning/generation_plan.json").read_text())
    position = {c: i for i, unit in enumerate(compiled["execution_units"]) for c in unit["outputs"]}
    assert position["Alpha.id"] < position["Beta.peer"]
    assert position["Beta.id"] < position["Alpha.peer"]
    report = populate(data, results, reg, tmp_path / "population", row_count=4, chunk_size=2)
    assert len(report["fk_checks"]) == 2 and all(c["passed"] for c in report["fk_checks"])
    assert report["total_rows"] == 8


def test_true_cyclic_row_count_rules_fail_before_publication(tmp_path):
    data = cyclic_fk_inputs()
    reg = registry(tmp_path)
    results = Planner(reg, None, tmp_path / "planning", shared_plan=SharedPlan()).plan_bundle(data)
    scenario = {"memberships": {"Alpha.peer": {"children_per_parent": 2}, "Beta.peer": {"children_per_parent": 2}}}
    with pytest.raises(ValueError, match="Cyclic row-count laws"):
        populate(data, results, reg, tmp_path / "population", row_count=4, scenario=scenario)
    assert not (tmp_path / "population").exists()


def test_shared_contract_reuse_does_not_force_a_shared_population_group(tmp_path):
    from tests.test_shared_resources import overlap_fixture
    data, shared = overlap_fixture()
    for table in data.tables:
        column = next(c for c in table.columns if c.name == "code")
        column.identity = Identity("urn:shared", "urn:common_code", {"scope": "shared_property"})
        column.semantic_owner_iri = "urn:" + table.id
    reg, _, results, report, _ = plan_and_run(tmp_path, data, shared)
    left = next(b for b in results[0].proposal.bindings if b.column_id == "Alpha.code")
    right = next(b for b in results[1].proposal.bindings if b.column_id == "Beta.code")
    assert left.contract == right.contract
    assert next(c for c in report["shared_checks"] if c["kind"] == "value_overlap")["observed"] == 0.25
    plan = json.loads((tmp_path / "population/plan.json").read_text())
    assert len([g for g in plan["generation_groups"] if "Alpha.code" in g["outputs"] or "Beta.code" in g["outputs"]]) == 2


@pytest.mark.parametrize("historical", [False, True])
def test_semantic_groups_do_not_require_equal_or_contained_populations_unless_declared(tmp_path, historical):
    data, shared = keyed_fixture()
    shared.relationships.pop(0)
    shared.assignments[0].weights = [1, 0, 0, 0]
    shared.assignments[1].weights = [0, 1, 0, 0]
    if historical:
        shared.version = "1"
        reg = registry(tmp_path)
        results = Planner(reg, None, tmp_path / "planning", shared_plan=shared).plan_bundle(data)
        with pytest.raises(ValueError, match="no canonical source"):
            populate(data, results, reg, tmp_path / "population", row_count=3)
    else:
        _, _, _, report, rows = plan_and_run(tmp_path, data, shared)
        assert {r["key"] for r in rows["Alpha"]}.isdisjoint({r["key"] for r in rows["Beta"]})
        assert all(c["passed"] for c in report["shared_checks"])
