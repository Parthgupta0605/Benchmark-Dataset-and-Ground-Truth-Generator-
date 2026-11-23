"""Model-selected laws use the runtime's typed signatures and complete FK routes."""
from copy import deepcopy
from dataclasses import asdict
import json

from jsonschema import Draft202012Validator
import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.models import Identity, InputBundle, InputColumn, InputTable, OntologyContext
from contracts.population import populate


def example():
    def col(table, name, dtype="integer", foreign=None):
        return InputColumn(table + "." + name, name, dtype, Identity("urn:" + (foreign or table), "urn:" + ("id" if foreign else name)),
            primary_key=name == "id", foreign_table=foreign,
            foreign_column=foreign + ".id" if foreign else None,
            entity_path=["urn:" + table + ":" + name] if foreign else [])
    bundle = InputBundle(OntologyContext("synthetic:interface-test", "interface-v1"), [
        InputTable("Readings", "Readings", ["urn:Readings"], [col("Readings", "id"),
            col("Readings", "link", foreign="Links"), col("Readings", "quantity"),
            col("Readings", "enabled", "boolean"), col("Readings", "observed", "datetime"),
            col("Readings", "opened", "date")]),
        InputTable("Links", "Links", ["urn:Links"], [col("Links", "id"), col("Links", "summary", foreign="Summaries")]),
        InputTable("Summaries", "Summaries", ["urn:Summaries"], [col("Summaries", "id"), col("Summaries", "result", "decimal")])])
    decisions = [
        {"target": "Readings.quantity", "kind": "independent", "method_id": "sample_integer",
         "parameters": {"min": 2, "max": 7}, "rationale": "Model fixture chooses a bounded synthetic count."},
        {"target": "Readings.enabled", "kind": "independent", "method_id": "sample_boolean",
         "parameters": {"probability_true": 0.81}, "rationale": "Model fixture chooses a synthetic probability."},
        {"target": "Readings.observed", "kind": "independent", "method_id": "sample_datetime",
         "parameters": {"start": "2022-02-01T10:00:00+02:00", "end": "2022-02-03T10:00:00+02:00", "step_seconds": 60},
         "rationale": "Model fixture chooses an explicit timestamp window and resolution."},
        {"target": "Readings.opened", "kind": "independent", "method_id": "sample_date",
         "parameters": {"start": "2021-01-01", "end": "2021-01-10"}, "rationale": "Model fixture chooses a synthetic date window."},
        {"target": "Summaries.result", "kind": "aggregate", "sources": [{"attribute_ref": "Readings.quantity"}],
         "group_path": ["Readings.link", "Links.summary"], "parameters": {"function": "sum", "scale": 2},
         "rationale": "Sum this generated population along the selected complete declared route."}]
    plan = {"version": "4", "resources": [], "assignments": [], "relationships": [],
            "assumptions": ["All generation settings are explicit synthetic test choices."], "unresolved": [],
            "decisions": decisions, "correspondences": [], "representations": {},
            "column_reviews": [{"target": d["target"], "disposition": "decision", "rationale": d["rationale"]} for d in decisions]}
    return bundle, plan


def request_for(tmp_path):
    bundle, plan = example()
    registry = Registry(); install_builtins(registry)
    provider = FakeAdapter([plan])
    planner = Planner(registry, provider, tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(bundle)
    assert all(r.validation.executable for r in results), [asdict(r.validation) for r in results]
    return bundle, plan, registry, provider.requests[0], results


def test_model_selected_boolean_timestamp_date_and_multihop_aggregate_execute(tmp_path):
    bundle, plan, registry, request, results = request_for(tmp_path)
    Draft202012Validator.check_schema(request.response_schema)
    Draft202012Validator(request.response_schema).validate(plan)
    assert {r["target"] for r in request.payload["column_requirements"]} == {d["target"] for d in plan["decisions"]}
    assert {"source_table": "Readings", "output_table": "Summaries",
            "group_path": ["Readings.link", "Links.summary"]} in request.payload["aggregate_routes"]
    populate(bundle, results, registry, tmp_path / "population", row_count=5, seed=17, chunk_size=2)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    links = {r["id"]: r["summary"] for r in rows["Links"]}
    for summary in rows["Summaries"]:
        assert float(summary["result"]) == sum(r["quantity"] for r in rows["Readings"] if links[r["link"]] == summary["id"])
    assert all(type(r["enabled"]) is bool and r["observed"].endswith("Z") for r in rows["Readings"])
    definition = registry.find(bundle.tables[0].columns[3].identity)
    assert definition.parameters["probability_true"].value == 0.81


@pytest.mark.parametrize("mutation", [
    lambda p: p["decisions"][1]["parameters"].clear(),
    lambda p: p["decisions"][1].update(method_id="sample_decimal", parameters={"min": 0, "max": 1, "scale": 2}),
    lambda p: p["decisions"][2]["parameters"].pop("step_seconds"),
    lambda p: p["decisions"][-1].update(group_path=["Links.summary"]),
    lambda p: p["decisions"][-1]["sources"][0].update(attribute_ref="Summaries.result"),
])
def test_shared_output_schema_rejects_incomplete_or_mismatched_runtime_choices(tmp_path, mutation):
    _, plan, _, request, _ = request_for(tmp_path)
    value = deepcopy(plan); mutation(value)
    assert not Draft202012Validator(request.response_schema).is_valid(value)
