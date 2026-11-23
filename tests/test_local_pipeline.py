import copy
import csv
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from contracts import FakeAdapter, Planner, Registry, adapt_schema, install_builtins
from contracts.decisions import GenerationDecision, assemble_proposal, decision_context, decision_schema
from contracts.demo import demo_bundle, reviewed_response
from contracts.llm import build_request
from contracts.models import GenerationPolicy, decode
from contracts.population import populate, table_order
from contracts.providers.ollama import OllamaAdapter
from contracts.validator import validate
from ontology.parser import parse_ontology
from ontology.schema_builder import build_schemata

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def registry():
    registry = Registry()
    install_builtins(registry)
    return registry


def decision(method="synthetic_name", parameters=None):
    return asdict(GenerationDecision(method, parameters or {"prefix": "Person"}, "Reviewed synthetic test choice.", {}, 0, False))


def test_compact_decisions_compile_and_reuse(registry, tmp_path):
    bundle = demo_bundle()
    planner = Planner(registry, None, tmp_path)
    payload = planner._payload(bundle, bundle.tables[0])
    proposal = assemble_proposal(payload, {"persons.name": decision()}, "test-local-model")
    assert validate(proposal, bundle, registry).executable
    assert proposal.definitions[1].parameters["prefix"].evidence.origin == "llm_proposed"
    assert proposal.definitions[1].generation.domain_rationale.evidence.source == "test-local-model"
    result = Planner(registry, FakeAdapter([proposal]), tmp_path).plan(bundle, "persons")
    assert result.validation.executable
    payload = planner._payload(bundle, bundle.tables[0])
    reused = assemble_proposal(payload, {}, "other-model")
    assert not reused.definitions and len(reused.reused) == 2
    assert validate(reused, bundle, registry).executable


def test_compact_context_retains_comments_and_siblings(registry, tmp_path):
    path = ROOT / "ontologies" / "toy_local_pipeline.ttl"
    bundle = adapt_schema(build_schemata(parse_ontology(path)), path)
    table = next(t for t in bundle.tables if t.name == "Reading")
    payload = Planner(registry, None, tmp_path)._payload(bundle, table)
    column = next(c for c in payload["table"]["columns"] if c["name"] == "Temperature Celsius")
    context = decision_context(payload, column)
    assert any("22 Celsius" in str(f["value"]) for f in context["facts"])
    assert any(c["name"] == "Recorded At" for c in context["siblings"])
    assert {m["id"] for m in context["generators"]} == {"sample_normal", "sample_lognormal", "sample_decimal"}
    assert len(json.dumps(context)) < 12000


class StubOllama(OllamaAdapter):
    def __init__(self, outputs, **kwargs):
        super().__init__(**kwargs)
        self.outputs, self.requests = iter(outputs), []

    def api(self, path, data=None):
        self.requests.append((path, data))
        return {"model": "test-qwen", "message": {"content": json.dumps(next(self.outputs))},
                "prompt_eval_count": 100, "eval_count": 25, "eval_duration": 1000000, "done_reason": "stop"}


def test_ollama_transport_uses_structured_output_and_persists_wire_evidence(registry, tmp_path):
    bundle = demo_bundle()
    request = build_request(Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0]))
    provider = StubOllama([decision()], trace_dir=tmp_path / "calls")
    response = provider.complete(request)
    assert response.usage["api_calls"] == 1 and response.usage["input_tokens"] == 100
    assert response.model == "test-qwen"
    proposal = json.loads(response.text)
    assert proposal["format_version"] == "0.2" and len(proposal["definitions"]) == 2
    body = provider.requests[0][1]
    assert body["format"]["type"] == "object" and body["stream"] is False and body["think"] is False
    assert body["options"]["num_ctx"] == 4096
    assert list((tmp_path / "calls").glob("*.json"))


def test_compact_bad_decision_uses_bounded_planner_repair(registry, tmp_path):
    provider = StubOllama([decision("sample_normal", {"mean": 1}), decision()])
    result = Planner(registry, provider, tmp_path, GenerationPolicy(repair_budget=1)).plan(demo_bundle(), "persons")
    assert result.validation.executable and result.repairs == 1
    repair = json.loads(provider.requests[1][1]["messages"][1]["content"])
    assert repair["repair_errors"] and ("previous_error" in repair or "previous_definition" in repair)


def test_full_provider_mode_keeps_the_original_proposal_format(registry, tmp_path):
    request = build_request(Planner(registry, None, tmp_path)._payload(demo_bundle(), demo_bundle().tables[0]))
    provider = StubOllama([asdict(reviewed_response(request))], mode="full")
    response = provider.complete(request)
    assert json.loads(response.text)["table_id"] == "persons"
    assert provider.requests[0][1]["format"] == request.response_schema


def test_new_ontology_compiles_all_six_types_and_shared_attributes(registry, tmp_path):
    path = ROOT / "ontologies" / "toy_local_pipeline.ttl"
    bundle = adapt_schema(build_schemata(parse_ontology(path)), path)
    planner = Planner(registry, None, tmp_path / "planning")
    results = []
    for id in table_order(bundle):
        table = next(t for t in bundle.tables if t.id == id)
        payload = planner._payload(bundle, table)
        choices = {}
        for c in table.columns:
            if c.primary_key or c.foreign_table:
                continue
            if c.dtype == "boolean":
                d = decision("sample_boolean", {"probability_true": 0.8})
            elif c.dtype == "date":
                d = decision("sample_date", {"start": "2020-01-01", "end": "2023-12-31"})
            elif c.dtype == "datetime":
                d = decision("sample_datetime", {"start": "2024-01-01T00:00:00Z", "end": "2024-01-31T23:59:59Z", "step_seconds": 60})
            elif c.dtype == "integer":
                d = decision("sample_integer", {"min": 1, "max": 50})
            elif c.dtype == "decimal":
                d = decision("sample_normal", {"mean": 22, "stddev": 3, "min": 5, "max": 40, "scale": 2})
            elif c.name == "Site Category":
                d = decision("sample_categorical", {"values": ["Lab", "Office", "Warehouse"], "weights": [0.5, 0.3, 0.2]})
            else:
                d = decision()
            choices[c.id] = d
        proposal = assemble_proposal(payload, choices, "reviewed-test-provider")
        result = Planner(registry, FakeAdapter([proposal]), tmp_path / "planning").plan(bundle, id)
        assert result.validation.executable, result.validation
        results.append(result)
    assert {c.dtype for t in bundle.tables for c in t.columns} == {"string", "integer", "decimal", "boolean", "date", "datetime"}
    sites = [b.contract for r in results for b in r.proposal.bindings if next(c for t in bundle.tables for c in t.columns if c.id == b.column_id).name == "Site Category"]
    assert len(sites) == 2 and sites[0] == sites[1]
    report = populate(bundle, results, registry, tmp_path / "population", row_count=250, seed=42)
    assert report["total_rows"] == 500
    assert all(c.get("passed") is not False for c in report["distribution_checks"].values())
    truth = json.loads((tmp_path / "population" / "private" / "ground_truth.json").read_text())
    site_pairs = [p for p in truth["pairs"] if p["source"]["column_names"] == ["Site Category"]]
    assert not site_pairs  # Same property/vocabulary is not an identifying row join.
    assert any(p["kind"] == "same_property_iri" for p in truth["semantic_correspondences"])


def test_sample_pattern_mismatch_repairs_before_registry_commit(registry, tmp_path):
    wrong = decision()
    wrong["pattern"] = {"regex": "[0-9]{12}"}
    provider = StubOllama([wrong, decision()])
    result = Planner(registry, provider, tmp_path, GenerationPolicy(repair_budget=1)).plan(demo_bundle(), "persons")
    assert result.validation.executable and result.repairs == 1
    repair = json.loads(provider.requests[1][1]["messages"][1]["content"])
    assert any(i["code"] == "sample_check" for i in repair["repair_errors"])


def test_unknown_generator_reference_requires_specification(registry, tmp_path):
    payload = Planner(registry, None, tmp_path)._payload(demo_bundle(), demo_bundle().tables[0])
    with pytest.raises(ValueError, match="Unknown generator"):
        assemble_proposal(payload, {"persons.name": decision("imaginary_generator")}, "test-model")


def test_compact_schema_uses_generator_parameter_types_and_extensible_branch(registry, tmp_path):
    bundle = demo_bundle()
    payload = Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0])
    schema = decision_schema(payload, payload["table"]["columns"][1])
    names = next(s for s in schema["oneOf"] if s["properties"]["method_id"]["enum"] == ["synthetic_name"])
    assert names["properties"]["parameters"]["properties"]["prefix"] == {"type": "string"}
    assert names["properties"]["pattern"]["properties"]["regex"] == {"type": "string"}
    custom = next(s for s in schema["oneOf"] if s["properties"]["method_id"]["enum"] == ["NEW"])
    assert {"new_method", "family", "parameter_bindings"} <= set(custom["required"])


def test_timestamp_decision_schema_requires_time_and_zone_without_mutating_catalog(registry, tmp_path):
    import re
    path = ROOT / "ontologies" / "toy_local_pipeline.ttl"
    bundle = adapt_schema(build_schemata(parse_ontology(path)), path)
    table = next(t for t in bundle.tables if t.name == "Reading")
    payload = Planner(registry, None, tmp_path)._payload(bundle, table)
    column = next(c for c in payload["table"]["columns"] if c["dtype"] == "datetime")
    schema = decision_schema(payload, column)
    timestamp = next(s for s in schema["oneOf"] if s["properties"]["method_id"]["enum"] == ["sample_datetime"])
    pattern = timestamp["properties"]["parameters"]["properties"]["start"]["pattern"]
    assert re.fullmatch(pattern, "2024-01-01T00:00:00Z")
    assert not re.fullmatch(pattern, "2024-01-01")
    assert not re.fullmatch(pattern, "2024-01-01T00:00:00")
    catalog = next(m for m in payload["generator_catalog"]["generators"] if m["id"] == "sample_datetime")
    assert "pattern" not in catalog["parameter_schema"]["properties"]["start"]


def test_compact_new_generator_stays_pending_until_checked(registry, tmp_path):
    from contracts.models import MethodSpec
    bundle = demo_bundle()
    payload = Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0])
    d = decision("NEW")
    d.update(family="algorithmic", parameter_bindings={"prefix": "prefix"}, capacity=None,
        new_method=asdict(MethodSpec("new_label", "1", "An explicit new synthetic label method", {"value": "string"},
            {"type": "object", "properties": {"prefix": {"type": "string"}}, "required": ["prefix"]},
            implementation='def generate(context, parameters, entity_keys):\n    return [{"value": parameters["prefix"] + str(key)} for key in entity_keys]\n')))
    proposal = assemble_proposal(payload, {"persons.name": d}, "test-model")
    assert proposal.definitions[1].method.id == "new_label"
    assert validate(proposal, bundle, registry).status == "needs_resolution"
    from contracts.method_builder import accept_method
    assert accept_method(registry, proposal.methods[0], {"prefix": "Person"})["passed"]
    payload = Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0])
    schema = decision_schema(payload, payload["table"]["columns"][1])
    accepted = next(s for s in schema["oneOf"] if s["properties"]["method_id"]["enum"] == ["new_label"])
    assert {"family", "parameter_bindings", "capacity"} <= set(accepted["required"])


def test_complete_cli_with_a_test_provider(monkeypatch, tmp_path):
    from scripts import run_pipeline
    from contracts import demo
    def factory():
        def respond(request):
            choices = {}
            for c in request.payload["table"]["columns"]:
                if c["primary_key"] or c["foreign_table"]:
                    continue
                dtype = c["dtype"]
                if dtype == "boolean":
                    choices[c["id"]] = decision("sample_boolean", {"probability_true": 0.8})
                elif dtype == "date":
                    choices[c["id"]] = decision("sample_date", {"start": "2020-01-01", "end": "2023-12-31"})
                elif dtype == "datetime":
                    choices[c["id"]] = decision("sample_datetime", {"start": "2024-01-01T00:00:00Z", "end": "2024-01-31T23:59:59Z", "step_seconds": 60})
                elif dtype == "integer":
                    choices[c["id"]] = decision("sample_integer", {"min": 1, "max": 10})
                elif dtype == "decimal":
                    choices[c["id"]] = decision("sample_normal", {"mean": 22, "stddev": 3, "scale": 2})
                else:
                    choices[c["id"]] = decision()
            return assemble_proposal(request.payload, choices, "explicit-test-provider")
        return FakeAdapter(respond)
    monkeypatch.setattr(demo, "test_pipeline_provider", factory, raising=False)
    monkeypatch.setattr("sys.argv", ["run_pipeline", "--ontology", str(ROOT / "ontologies" / "toy_local_pipeline.ttl"),
        "--out", str(tmp_path), "--provider", "contracts.demo:test_pipeline_provider", "--rows", "5"])
    assert run_pipeline.main() == 0
    report = json.loads((tmp_path / "pipeline_report.json").read_text())
    assert report["status"] == "complete" and report["population"]["total_rows"] == 10
    assert len(json.loads((tmp_path / "planning_results.json").read_text())) == 2
    assert (tmp_path / "RESULTS.md").exists()


def test_population_references_lookup_formula_and_reproducibility(registry, tmp_path):
    bundle = demo_bundle()
    results = Planner(registry, FakeAdapter(reviewed_response), tmp_path / "planning").plan_bundle(bundle)
    first = populate(bundle, results, registry, tmp_path / "one", row_count=250, row_counts={"Persons": 20}, seed=71)
    second = populate(bundle, results, registry, tmp_path / "two", row_count=250, row_counts={"Persons": 20}, seed=71)
    rows = json.loads((tmp_path / "one" / "rows.json").read_text())
    people = {r["ID"]: r["Full Name"] for r in rows["Persons"]}
    assert all(r["Holder ID"] in people and r["Holder Name"] == people[r["Holder ID"]] for r in rows["Accounts"])
    from decimal import Decimal
    assert all(Decimal(r["Subtotal"]) == Decimal(r["Quantity"]) * Decimal(r["Unit Price"]) for r in rows["Order Lines"])
    assert first == second
    assert (tmp_path / "one" / "rows.json").read_bytes() == (tmp_path / "two" / "rows.json").read_bytes()
    assert all(c["passed"] for c in first["pk_checks"] + first["fk_checks"])
    assert first["total_rows"] == 770
    assert all(c.get("passed") is not False for c in first["distribution_checks"].values())
    for table in first["tables"]:
        with (tmp_path / "one" / table["path"]).open(newline="") as handle:
            assert len(list(csv.DictReader(handle))) == table["rows"]


@pytest.mark.parametrize("counts", [{"Persons": 0}, {"Persons": -1}, {"missing": 10}, {"Persons": True}])
def test_population_rejects_invalid_counts_and_empty_parents(registry, tmp_path, counts):
    bundle = demo_bundle()
    results = Planner(registry, FakeAdapter(reviewed_response), tmp_path / "planning").plan_bundle(bundle)
    with pytest.raises(ValueError):
        populate(bundle, results, registry, tmp_path / "population", row_counts=counts)
    assert not (tmp_path / "population" / "report.json").exists()


def test_population_revalidates_contracts(registry, tmp_path):
    bundle = demo_bundle()
    results = Planner(registry, FakeAdapter(reviewed_response), tmp_path / "planning").plan_bundle(bundle)
    results[0].proposal.bindings.pop()
    with pytest.raises(ValueError, match="unready"):
        populate(bundle, results, registry, tmp_path / "population")


def test_table_cycles_are_never_silently_populated():
    bundle = demo_bundle()
    bundle.tables[0].columns[1].foreign_table = "accounts"
    with pytest.raises(ValueError, match="Cyclic"):
        table_order(bundle)


def test_population_handles_joint_methods_in_figure1(registry, tmp_path):
    from examples.contracts.paper_fig1_offline import CHECKS, expand_decisions
    from contracts.method_builder import accept_method
    path = ROOT / "ontologies" / "toy_paper_fig1.ttl"
    bundle = adapt_schema(build_schemata(parse_ontology(path)), path)
    decisions = json.loads((ROOT / "examples" / "contracts" / "paper_fig1_assistant_decisions.json").read_text())
    results = []
    for id in table_order(bundle):
        table = next(t for t in bundle.tables if t.id == id)
        proposal = expand_decisions(table, bundle, decisions, registry)
        for method in proposal.methods:
            definition = next(d for d in proposal.definitions if d.method.id == method.id)
            report = accept_method(registry, method, {k: v.value for k, v in definition.parameters.items()}, checks=CHECKS)
            assert report["passed"]
        result = Planner(registry, FakeAdapter([proposal]), tmp_path / "planning").plan(bundle, id)
        assert result.validation.executable, result.validation
        results.append(result)
    report = populate(bundle, results, registry, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population" / "rows.json").read_text())
    assert all(r["Legal Name"].startswith(r["Ticker Symbol"] + " ") for r in rows["Listed Security"])
    assert report["total_rows"] == 30 and all(c["passed"] for c in report["fk_checks"])
    truth = json.loads((tmp_path / "population" / "private" / "ground_truth.json").read_text())
    sector_pairs = [p for p in truth["pairs"] if p["source"]["column_names"] == ["Sector"]]
    assert not sector_pairs
    assert any(p["kind"] == "same_property_iri" for p in truth["semantic_correspondences"])
