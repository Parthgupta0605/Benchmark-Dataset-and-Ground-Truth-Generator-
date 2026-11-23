"""Exercise the model-facing response through the actual shared planner."""
import json
from copy import deepcopy
from decimal import Decimal

import pytest

from contracts import FakeAdapter, Planner
from contracts.models import Evidence, Fact, GenerationPolicy, Identity, InputColumn
from contracts.population import populate
from contracts.shared_intent import _overlap_sizes
from tests.test_shared_resources import bundle, overlap_fixture, registry


def live_response(intent):
    provider = FakeAdapter([intent])
    provider.allow_legacy_shared_plans = False
    return provider


def test_user_overlap_and_joint_vocabulary_compile_without_model_wiring(tmp_path):
    data, old = overlap_fixture()
    resource = old.resources[0]
    intent = {
        "resources": [{"id": resource.id, "fields": resource.fields, "rationale": "One location vocabulary",
                       "examples": resource.records, "examples_complete": True, "dependencies": resource.dependencies}],
        "columns": {a.target: {"kind": "vocabulary", "resource_id": a.resource_id, "field": a.field,
                               "rationale": a.rationale} for a in old.assignments},
        "relationships": [], "unresolved": [],
    }
    provider = live_response(intent)
    reg = registry(tmp_path)
    hints = {"default_rows": 10, "required_value_overlaps": [
        {"source": "Alpha.code", "target": "Beta.code", "metric": "jaccard", "target_overlap": 0.25, "tolerance": 0}]}
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared", population_hints=hints)
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert len(provider.requests) == 1
    assert len({a.resource_version for a in planner.shared_plan.assignments}) == 1
    assert all(a.anchor == (a.field == "code") for a in planner.shared_plan.assignments)
    assert len(planner.shared_plan.column_reviews) == 6
    assert planner.shared_plan.relationships[0].evidence.origin == "schema_explicit"
    inventory = json.loads((tmp_path / "planning/relationship_inventory.json").read_text())
    assert {entry["dependent_field"]: entry["determinant_fields"]
            for entry in inventory["vocabulary_dependencies"]} == resource.dependencies
    populate(data, results, reg, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    codes = [{r["code"] for r in rows[table]} for table in ("Alpha", "Beta")]
    assert len(codes[0] & codes[1]) / len(codes[0] | codes[1]) == 0.25
    observed = {}
    for row in rows["Alpha"] + rows["Beta"]:
        assert observed.setdefault(row["code"], row["locality"]) == row["locality"]
    assert json.loads((tmp_path / "planning/shared_intent.json").read_text()) == intent


def test_model_chooses_overlap_target_and_vocabulary_generator(tmp_path):
    data = bundle(["category"])
    intent = {
        "resources": [{"id": "categories", "fields": {"value": "string"},
                       "generators": {"value": {"method_id": "sample_categorical",
                                                "parameters": {"values": list("ABCDEF"), "weights": [4, 3, 2, 1, 1, 0]}}},
                       "rationale": "One category domain shared by two independent populations."}],
        "columns": {name: {"kind": "vocabulary", "resource_id": "categories", "field": "value",
                           "rationale": "Sample the shared categories."}
                    for name in ("Alpha.category", "Beta.category")},
        "relationships": [{"kind": "value_overlap", "source": "Alpha.category", "target": "Beta.category",
                           "metric": "jaccard", "target_overlap": 0.5, "tolerance": 0,
                           "rationale": "Each population uses some of the same categories."}],
        "unresolved": [],
    }
    reg = registry(tmp_path)
    provider = live_response(intent)
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared",
                      population_hints={"default_rows": 10})
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    relationship, = planner.shared_plan.relationships
    assert relationship.target_overlap == 0.5 and relationship.evidence.origin == "llm_proposed"
    assert all(binding.weights == [4, 3, 2, 1, 1] for binding in planner.shared_plan.assignments)
    populate(data, results, reg, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    left, right = ({row["category"] for row in rows[table]} for table in ("Alpha", "Beta"))
    assert left | right <= set("ABCDE")
    assert len(left & right) / len(left | right) == 0.5


def test_identifier_and_quantity_stay_generators_while_label_depends_on_code(tmp_path):
    data = bundle(["code", "label", "quantity", "label_copy", "optional_label"])
    for table in data.tables:
        next(c for c in table.columns if c.name == "quantity").dtype = "integer"
    intent = {
        "resources": [{"id": "labels", "fields": {"label": "string"}, "rationale": "Four valid classes",
                       "examples_complete": True, "examples": [{"label": label} for label in "ABCD"]}],
        "columns": {}, "relationships": [], "unresolved": [],
    }
    for table in ("Alpha", "Beta"):
        intent["columns"].update({
            f"{table}.code": {"kind": "independent", "method_id": "formatted_identifier",
                "parameters": {"alphabet": "0123456789", "width": 4, "prefix": "", "suffix": "", "start": 0},
                "rationale": "Generate an identifier"},
            f"{table}.quantity": {"kind": "independent", "method_id": "sample_integer",
                "parameters": {"min": 1, "max": 20}, "rationale": "Generate a count"},
            f"{table}.label": {"kind": "vocabulary", "resource_id": "labels", "field": "label",
                "sources": [{"attribute_ref": f"{table}.code"}], "rationale": "Code determines class"},
            f"{table}.label_copy": {"kind": "copy", "source": {"attribute_ref": f"{table}.label"},
                                    "rationale": "Repeat the canonical label"},
            f"{table}.optional_label": {"kind": "vocabulary", "resource_id": "labels", "field": "label",
                "null_rate": 0.5, "sources": [{"attribute_ref": f"{table}.code"}],
                "rationale": "The code fixes both the label and whether it is known"},
        })
    provider = live_response(intent)
    reg = registry(tmp_path)
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared", population_hints={"default_rows": 10})
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    resource = planner.shared_plan.resources[0]
    assert resource.field_intents == {"label": "categorical"}
    assert not planner.shared_plan.assignments
    assert all(any(op.kind == "determinant_sample" for op in result.proposal.dependencies) for result in results)
    inventory = json.loads((tmp_path / "planning/relationship_inventory.json").read_text())
    fixed = {entry["target"]: entry["sources"][0]["attribute_ref"]
             for entry in inventory["relationships"] if entry.get("dependency_type") == "functional"}
    assert fixed == {f"{table}.{field}": f"{table}.code"
                     for table in ("Alpha", "Beta") for field in ("label", "optional_label")}
    populate(data, results, reg, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    observed, optional = {}, {}
    for row in rows["Alpha"] + rows["Beta"]:
        assert observed.setdefault(row["code"], row["label"]) == row["label"]
        assert optional.setdefault(row["code"], row["optional_label"]) == row["optional_label"]
        assert row["optional_label"] in (None, row["label"])
        assert row["label_copy"] == row["label"]
        assert 1 <= row["quantity"] <= 20
    assert len(set(observed.values())) > 1
    assert None in optional.values() and any(value is not None for value in optional.values())
    truth = json.loads((tmp_path / "population/private/ground_truth.json").read_text())
    dependencies = [entry for entry in truth["accepted_value_dependencies"]
                    if entry["operation"]["kind"] == "determinant_sample"]
    assert len(dependencies) == 4
    assert all(entry["relationship_strength"] == "deterministic_declared_function" for entry in dependencies)


def test_overlap_sizes_respect_unique_count_and_finite_support():
    assert _overlap_sizes(10, 10, 16, "jaccard", 0.25, 0, minimum_left=10) == (10, 10)
    with pytest.raises(ValueError, match="infeasible"):
        _overlap_sizes(10, 10, 15, "jaccard", 0.25, 0, minimum_left=10, minimum_right=10)
    assert _overlap_sizes(10, 10, 8, "target_containment", 0.25, 0) == (2, 8)


def test_unique_aggregate_path_is_compiled(tmp_path):
    from tests.test_shared_executable_interface import example
    data, intent = example()
    intent.pop("version")
    intent.pop("column_reviews")
    intent.pop("assignments")
    intent["columns"] = {item.pop("target"): item for item in intent.pop("decisions")}
    aggregate = next(item for item in intent["columns"].values() if item["kind"] == "aggregate")
    expected_path = aggregate.pop("group_path")
    provider = live_response(intent)
    planner = Planner(registry(tmp_path), provider, tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    decision = next(d for d in planner.shared_plan.decisions if d.kind == "aggregate")
    assert decision.group_path == expected_path
    assert len(provider.requests) == 1


def test_formula_and_aggregate_are_distinct_model_laws(tmp_path):
    from copy import deepcopy
    from jsonschema import Draft202012Validator
    from contracts.models import Identity, InputColumn
    from contracts.shared_intent import intent_schema
    from tests.test_shared_executable_interface import example

    data, _ = example()
    data.tables[0].columns.append(InputColumn("Readings.extended", "extended", "decimal",
                                             Identity("urn:Readings", "urn:extended")))
    routes = {"direct": {"from_table": "Readings", "to_table": "Links", "fk_handles": ["Readings.link"]},
              "summary": {"from_table": "Readings", "to_table": "Summaries", "fk_handles": ["Readings.link", "Links.summary"]}}
    schema = intent_schema(registry(tmp_path), data, routes)
    check = Draft202012Validator(schema)
    payload = {"resources": [], "columns": {}, "relationships": [], "unresolved": []}
    source = [{"attribute_ref": "Readings.quantity"}]
    valid = {"kind": "formula", "rationale": "Arithmetic on one row.", "sources": source,
             "expression": {"op": "multiply", "args": [{"column": "Readings.quantity"},
                 {"op": "add", "args": [1, {"literal": "2"}]}]}}
    payload["columns"]["Readings.extended"] = valid
    assert check.is_valid(payload)
    for expr in ({"op": "*", "args": []}, {"op": "aggregate", "args": [{"op": "sum", "args": []}]},
                 {"op": "multiply", "args": []}):
        payload["columns"]["Readings.extended"] = {**valid, "expression": expr}
        assert not check.is_valid(payload)
    payload["columns"] = {"Summaries.result": valid}
    assert not check.is_valid(payload)  # A summary row cannot read a child as a scalar.
    aggregate = {"kind": "aggregate", "rationale": "Summarize related source rows.", "sources": source,
                 "parameters": {"function": "sum"}, "group_path": ["Readings.link", "Links.summary"]}
    payload["columns"]["Summaries.result"] = aggregate
    assert check.is_valid(payload)
    payload["columns"]["Summaries.result"] = deepcopy(aggregate)
    payload["columns"]["Summaries.result"]["group_path"] = ["Links.summary"]
    assert not check.is_valid(payload)


def test_model_cannot_assign_a_structural_column_repeat_a_law_or_copy_itself(tmp_path):
    data = bundle(["label", "other_label"])
    raw = '{"resources":[],"columns":{"Alpha.id":{}},"relationships":[],"unresolved":[]}'
    policy = GenerationPolicy(allow_model_defaults=False)
    planner = Planner(registry(tmp_path), live_response(raw), tmp_path / "planning", policy, planning_mode="shared")
    with pytest.raises(ValueError, match="Alpha.id"):
        planner.plan_shared(data)
    duplicate = '{"resources":[],"columns":{"Alpha.label":{},"Alpha.label":{}},"relationships":[],"unresolved":[]}'
    planner = Planner(registry(tmp_path), live_response(duplicate), tmp_path / "duplicate", planning_mode="shared")
    with pytest.raises(ValueError, match="Duplicate key.*Alpha.label"):
        planner.plan_shared(data)
    intent = {"resources": [], "columns": {"Alpha.label": {
        "kind": "copy", "source": {"attribute_ref": "Alpha.label"}, "rationale": "Attempt to copy itself."}},
        "relationships": [], "unresolved": []}
    planner = Planner(registry(tmp_path), live_response(intent), tmp_path / "self_copy", policy, planning_mode="shared")
    with pytest.raises(ValueError, match="Alpha.label"):
        planner.plan_shared(data)


def test_partial_shared_proposal_retains_executable_rules_and_marks_defaults(tmp_path):
    data = bundle(["amount", "doubled", "label"])
    for table in data.tables:
        for column in table.columns:
            if column.name in ("amount", "doubled"):
                column.dtype = "integer"
    intent = {
        "resources": [], "relationships": [{"kind": "value_overlap", "source": "Alpha.label",
            "target": "Beta.label", "metric": "jaccard", "target_overlap": 0.5, "tolerance": 0,
            "rationale": "Missing vocabulary wiring."}],
        "unresolved": ["The label dependency is unclear."],
        "columns": {
            "Alpha.amount": {"kind": "independent", "method_id": "sample_integer",
                             "parameters": {"min": 7, "max": 7}, "rationale": "Fixed input amount."},
            "Alpha.doubled": {"kind": "formula", "sources": [{"attribute_ref": "Alpha.amount"}],
                              "expression": {"op": "multiply", "args": [{"column": "Alpha.amount"}, {"literal": 2}]},
                              "rationale": "Derive from the selected amount."},
            "Alpha.label": {"kind": "copy", "source": {"attribute_ref": "Alpha.label"},
                            "rationale": "Unusable self-copy."},
            "Beta.amount": {"kind": "independent", "method_id": "sample_integer",
                            "parameters": {"min": 9, "max": 2}, "rationale": "Inverted bounds."},
        },
    }
    reg = registry(tmp_path)
    provider = live_response(intent)
    out = tmp_path / "planning"
    planner = Planner(reg, provider, out, planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert len(provider.requests) == 1
    provenance = json.loads((out / "shared_plan_provenance.json").read_text())["model_fallback"]
    assert set(provenance["defaulted_columns"]) == {"Alpha.label", "Beta.amount", "Beta.doubled", "Beta.label"}
    assert provenance["defaulted_columns"]["Alpha.label"] == "self-copy"
    assert any(item["section"] == "relationships" for item in provenance["omitted_model_items"])
    assert json.loads((out / "shared_intent.json").read_text()) == intent
    alpha = results[0].proposal
    by_column = {b.column_id: reg.get(b.contract) for b in alpha.bindings}
    assert by_column["Alpha.label"].evidence.origin == "policy_default"
    assert by_column["Alpha.amount"].evidence.origin == "llm_proposed"
    populate(data, results, reg, tmp_path / "population", row_count=5)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    assert all(row["amount"] == 7 and row["doubled"] == 14 for row in rows["Alpha"])


@pytest.mark.parametrize("names", [
    ("Wells", "Inspections", "Depth", "Recorded", "Depth cm", "Follow-up"),
    ("R", "S", "v1", "v2", "v3", "v4"),
])
def test_shared_dependency_rules_use_units_and_date_paths_under_renaming(tmp_path, names):
    first, second, depth, when, converted, followup = names
    data = bundle([])
    parent, child = data.tables
    parent.name, child.name = first, second
    unit_evidence = Evidence("schema_explicit", "test measurement units")
    parent.columns += [
        InputColumn("depth", depth, "decimal", Identity("urn:well", "urn:depth"),
                    facts=[Fact("unit", "m", unit_evidence)]),
        InputColumn("when", when, "date", Identity("urn:well", "urn:recorded")),
    ]
    child.columns += [
        InputColumn("parent", "related", "integer", parent.columns[0].identity, entity_path=["urn:link"],
                    foreign_table=parent.id, foreign_column=parent.columns[0].id),
        InputColumn("converted", converted, "decimal", Identity("urn:inspection", "urn:depth_cm"),
                    facts=[Fact("unit", "cm", unit_evidence)]),
        InputColumn("followup", followup, "date", Identity("urn:inspection", "urn:follow_up")),
    ]
    source = first + "." + depth
    target = second + "." + converted
    intent = {"resources": [], "relationships": [], "unresolved": [], "columns": {
        source: {"kind": "independent", "method_id": "sample_decimal",
                 "parameters": {"min": 1.25, "max": 1.25, "scale": 2}, "rationale": "Synthetic measurement."},
        first + "." + when: {"kind": "independent", "method_id": "sample_date",
            "parameters": {"start": "2023-02-01", "end": "2023-02-01"}, "rationale": "Observation date."},
        target: {"kind": "formula", "sources": [{"attribute_ref": source}],
                 "expression": {"op": "multiply", "args": [{"column": source}, {"literal": 100}]},
                 "rationale": "Express the linked measurement in centimeters."},
        second + "." + followup: {"kind": "dependent_date", "sources": [{"attribute_ref": first + "." + when}],
            "parameters": {"start": "2023-02-01", "end": "2023-02-02", "min_days": 1},
            "rationale": "The follow-up occurs after the observation."},
    }}
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(intent), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    populate(data, results, reg, tmp_path / "population", row_count=3)
    rows = json.loads((tmp_path / "population/rows.json").read_text())[second]
    assert all(Decimal(row[converted]) == 125 and row[followup] == "2023-02-02" for row in rows)

    wrong = deepcopy(intent)
    wrong["columns"][target] = {"kind": "copy", "source": {"attribute_ref": source},
                                "rationale": "An invalid raw copy of a different unit."}
    isolated = tmp_path / "rejected"
    planner = Planner(registry(isolated), live_response(wrong), isolated, GenerationPolicy(allow_model_defaults=False),
                      planning_mode="shared")
    last = planner.plan_bundle(data)[-1]
    assert not last.validation.executable and any(issue.code == "copy_unit_mismatch" for issue in last.validation.issues)


def test_ranked_rules_use_exact_then_conditional_then_model_backup(tmp_path):
    data = bundle(["start", "exact", "conditional", "backup"])
    columns = {}
    for table in data.tables:
        for column in table.columns[1:]:
            column.dtype = "date"
            day = "2023-01-01" if column.name == "start" else "2023-02-01"
            columns[table.name + "." + column.name] = {
                "kind": "independent", "method_id": "sample_date",
                "parameters": {"start": day, "end": day}, "rationale": "Backup generator."}
    conditional = {"kind": "dependent_date", "sources": [{"attribute_ref": "Alpha.start"}],
                   "parameters": {"start": "2023-01-02", "end": "2023-01-02", "min_days": 1},
                   "rationale": "Sample after the source."}
    exact = {"kind": "copy", "source": {"attribute_ref": "Alpha.start"}, "rationale": "Copy the same event date."}
    unreachable = {"kind": "copy", "source": {"attribute_ref": "Beta.start"},
                   "rationale": "This value has no source relationship path."}
    raw = {"resources": [], "relationships": [], "unresolved": [], "columns": columns,
           "preferred_rules": {"Alpha.exact": [conditional, exact], "Alpha.conditional": [unreachable, conditional],
                               "Alpha.backup": [unreachable]}}
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(raw), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    selection = planner.shared_rule_selection
    assert selection["missing_independent_backups"] == []
    assert selection["targets"]["Alpha.exact"]["law"]["kind"] == "copy"
    assert selection["targets"]["Alpha.conditional"]["law"]["kind"] == "dependent_date"
    assert selection["targets"]["Alpha.backup"]["selected"] == "model_backup"
    assert not planner.shared_fallback["defaulted_columns"]
    populate(data, results, reg, tmp_path / "population", row_count=3)
    rows = json.loads((tmp_path / "population/rows.json").read_text())["Alpha"]
    assert all(row["exact"] == "2023-01-01" and row["conditional"] == "2023-01-02"
               and row["backup"] == "2023-02-01" for row in rows)
