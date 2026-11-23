"""Compiler behavior, strict negatives and offline end-to-end coverage; no LLM calls."""
import copy
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path

import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.llm import LLMResponse
from contracts.models import (Evidence, Expression, Fact, GenerationPolicy, InputBundle, PlanResult,
    Proposal, Identity, InputColumn, InputTable, MethodSpec, OntologyContext, Relationship,
    decode, occurrence_definition, to_json)
from contracts.population import populate, table_order
from contracts.registry import atomic_json
from contracts.semantic import (RenderingDecision, SemanticDecision, SemanticError,
    SemanticPlan, SourceRef, compile_semantic, semantic_context, trusted_inventory)
from contracts.unit_rules import conversion
from contracts.validator import validate
from examples.dry_runs.reporting import inspect
from examples.dry_runs.scenarios import (SCENARIOS, acceptance_specification, ontology_text,
    prepare_bundle, reference_contracts, scenario_settings)
from scripts.run_pipeline import load_pipeline_inputs

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "contract_runs/qwen38_hpc_20261116/runs/qwen38_grounded_full_20261116"


def case(tmp_path, key):
    source = tmp_path / (key + ".ttl")
    source.write_text(ontology_text(key), encoding="utf-8")
    _, raw, _, _ = load_pipeline_inputs(source)
    bundle, _ = prepare_bundle(key, raw)
    spec = acceptance_specification(key, bundle, {"ontology": source})
    refs, reference, _ = reference_contracts(key, bundle, tmp_path / "reference_registry.json")
    return bundle, spec, refs, reference


def reviewed_decisions(key, bundle, reference, *, include_source_laws=True):
    """Explicit reviewed fixtures, not a claim about fresh Qwen inference."""
    result = {}
    for table in bundle.tables:
        decisions = []
        for column in table.columns:
            if column.primary_key or column.foreign_table or column.entity_path:
                continue
            definition = reference.find(column.identity)
            method = definition.method.id
            params = {k: p.value for k, p in definition.parameters.items()}
            h = table.name + "." + column.name
            kind, sources = "independent", []
            if method == "sample_conditional_date":
                kind = "dependent_date"
                sources = [SourceRef("Student.admission_date")]
            elif method == "dry_run_department_code":
                kind, method = "mapping", "lookup_mapping"
                sources = [SourceRef("Department.department_name")]
            if not include_source_laws and kind != "independent":
                continue
            decisions.append(SemanticDecision(h, kind, "Reviewed synthetic law for compiler execution testing.",
                method_id=method, parameters=params, sources=sources,
                canonical_unit=definition.canonical_unit,
                constraints={k: p.value for k, p in definition.constraints.items() if k not in ("unit", "min", "max")}))
        result[table.id] = decisions
    return result


def fixture_provider(bundle, decisions, *, corrupt=None):
    def response(request):
        table = next(t for t in bundle.tables if t.name == request.payload["table"])
        selected = copy.deepcopy(decisions[table.id])
        relations = request.payload["relations"]
        for d in selected:
            if d.sources and d.sources[0].attribute_ref.startswith("Student."):
                d.sources[0].relation_ref = next(r for r, description in relations.items() if description == "Enrollment.student_id")
        if corrupt:
            corrupt(request, selected)
        return to_json(SemanticPlan(selected))
    return FakeAdapter(response)


def compiled_case(tmp_path, key, *, chunk_size=3, include_source_laws=True):
    bundle, spec, _, reference = case(tmp_path, key)
    decisions = reviewed_decisions(key, bundle, reference, include_source_laws=include_source_laws)
    provider = fixture_provider(bundle, decisions)
    registry = Registry(tmp_path / "registry.json")
    install_builtins(registry)
    folder = tmp_path / "compiled"
    planner = Planner(registry, provider, folder, planning_mode="semantic", acceptance_spec=spec)
    results = planner.plan_bundle(bundle)
    assert all(r.validation.executable for r in results), [(r.table_id, asdict(r.validation)) for r in results]
    atomic_json(folder / "registry.json", registry.data)
    atomic_json(folder / "planning_results.json", [asdict(r) for r in results])
    scenario = scenario_settings(key, bundle, reference=False)
    # Hard unit choices are single per-occurrence alternatives, not mutable canonical laws.
    counts = {t: data[0] for t, data in SCENARIOS[key]["tables"].items()}
    report = populate(bundle, results, registry, folder / "population", row_counts=counts,
        seed=42, chunk_size=chunk_size, scenario=scenario, acceptance_spec=spec)
    return bundle, spec, results, registry, folder, report, provider


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_compiled_reviewed_decisions_end_to_end(tmp_path, key):
    bundle, spec, results, registry, folder, report, provider = compiled_case(tmp_path, key)
    assert report["total_rows"] == sum(v[0] for v in SCENARIOS[key]["tables"].values())
    inspection = inspect(key, folder, bundle)
    assert inspection["status"] == "passed", inspection
    assert (folder / "population/private/ground_truth.json").exists()
    assert all("scope" not in d for request in provider.requests for d in request.payload["targets"])
    if key == "industrial":
        cols = {(t.name, c.name): c for t in bundle.tables for c in t.columns}
        machine = registry.find(cols["Machine", "operating_temperature_c"].identity)
        assert machine.allowed_variations == [] and machine.canonical_unit == "C"
        bindings = {b.column_id: b for r in results for b in r.proposal.bindings}
        reading = occurrence_definition(machine, bindings[cols["SensorReading", "temperature_f"].id])
        assert reading.allowed_variations[0].unit == "F"


@pytest.mark.parametrize("key", ["university", "healthcare"])
def test_hard_source_dependencies_are_compiled_even_when_model_omits_them(tmp_path, key):
    compiled_case(tmp_path, key, include_source_laws=False)


def test_unknown_evidence_and_comment_claims_fail(tmp_path):
    bundle, spec, _, reference = case(tmp_path, "healthcare")
    registry = Registry(); install_builtins(registry)
    planner = Planner(registry, None, tmp_path, planning_mode="semantic", acceptance_spec=spec)
    table = next(t for t in bundle.tables if t.name == "Hospital")
    payload = planner._payload(bundle, table)
    decisions = reviewed_decisions("healthcare", bundle, reference)[table.id]
    decisions[0].evidence_ids = ["forged"]
    with pytest.raises(SemanticError, match="forged"):
        compile_semantic(payload, SemanticPlan(decisions), "fixture")
    inventory = trusted_inventory(payload)
    ref = next(k for k, e in inventory["evidence"].items() if e["owner"] == table.columns[1].id and not e["machine_enforced"])
    decisions[0].target = inventory["column_handles"][table.columns[1].id]
    decisions[0].evidence_ids, decisions[0].provenance_class = [ref], "source_fact"
    with pytest.raises(SemanticError, match="Comments"):
        compile_semantic(payload, SemanticPlan(decisions), "fixture")


def test_infeasible_parent_lag_is_reported_before_population(tmp_path):
    bundle, spec, _, reference = case(tmp_path, "university")
    decisions = reviewed_decisions("university", bundle, reference)
    enrollment = next(t for t in bundle.tables if t.name == "Enrollment")
    decisions[enrollment.id][0].parameters["max_days"] = 365
    registry = Registry(); install_builtins(registry)
    planner = Planner(registry, fixture_provider(bundle, decisions), tmp_path / "run", planning_mode="semantic", acceptance_spec=spec)
    results = planner.plan_bundle(bundle)
    result = next(r for r in results if r.table_id == enrollment.id)
    assert not result.validation.executable
    assert "infeasible_bounds" in {i.code for i in result.validation.issues}
    assert not (tmp_path / "run/population").exists()


def test_missing_map_and_upstream_diagnostic(tmp_path):
    bundle, spec, _, reference = case(tmp_path, "healthcare")
    decisions = reviewed_decisions("healthcare", bundle, reference)
    dep = next(t for t in bundle.tables if t.name == "Department")
    code = next(d for d in decisions[dep.id] if d.kind == "mapping")
    code.parameters["mapping"].pop("Cardiology")
    provider = fixture_provider(bundle, decisions)
    registry = Registry(); install_builtins(registry)
    results = Planner(registry, provider, tmp_path / "run", planning_mode="semantic", acceptance_spec=spec).plan_bundle(bundle)
    assert not results[-1].validation.executable
    assert all(next(t.name for t in bundle.tables if t.id == r.table_id) != "Doctor" for r in results)
    assert (tmp_path / "run/pending_review.json").exists()
    assert all(r.payload["table"] != "Doctor" for r in provider.requests)


@pytest.mark.parametrize("unit", ["Celsius", "celsius", "°C", "C"])
def test_reviewed_unit_aliases(unit):
    assert conversion(unit, "Fahrenheit") == (Decimal("1.8"), Decimal("32"))
    with pytest.raises(ValueError):
        conversion(unit, "kg")
    with pytest.raises(ValueError):
        conversion("invented_unit", "invented_unit")


@pytest.mark.parametrize("key,table_name", [("university", "Enrollment"), ("industrial", "MachineSnapshot"), ("healthcare", "Department")])
def test_original_saved_malformed_full_proposals_still_fail(key, table_name):
    if not ARCHIVE.exists():
        pytest.skip("Local private HPC artifacts unavailable")
    bundle = decode(InputBundle, json.loads((ARCHIVE / key / "input.json").read_text()))
    plans = json.loads((ARCHIVE / key / "model/planning_results.json").read_text())
    table = next(t for t in bundle.tables if t.name == table_name)
    raw = next(p for p in plans if p["table_id"] == table.id)["proposal"]
    registry = Registry(ARCHIVE / key / "model/registry.json")
    report = validate(decode(Proposal, raw), bundle, registry)
    assert not report.executable
    assert {i.code for i in report.issues} & {"provenance", "lookup_role", "operation_scope", "method_pending"}


def chain_bundle():
    def col(table, name, dtype="integer", **kw):
        return InputColumn(table + "." + name, name, dtype, Identity("urn:" + table, "urn:" + table + ":" + name), **kw)
    aid, bid, cid = [col(t, "id", primary_key=True) for t in "ABC"]
    ba = col("B", "a_id", foreign_table="A", foreign_column="A.id", entity_path=["urn:ba"])
    cb = col("C", "b_id", foreign_table="B", foreign_column="B.id", entity_path=["urn:cb"])
    ba.identity, cb.identity = aid.identity, bid.identity
    ev = Evidence("schema_conversion", "fixture")
    return InputBundle(OntologyContext("reviewed-chain", "a" * 64), [
        InputTable("A", "A", ["urn:A"], [aid, col("A", "date", "date"), col("A", "value"), col("A", "sum")]),
        InputTable("B", "B", ["urn:B"], [bid, ba, col("B", "value")]),
        InputTable("C", "C", ["urn:C"], [cid, cb, col("C", "date", "date"), col("C", "double")])],
        [Relationship("urn:ba", "urn:B", "urn:A", ev), Relationship("urn:cb", "urn:C", "urn:B", ev)])


def chain_provider(bundle, *, missing_path=False, custom=False):
    def response(request):
        table = request.payload["table"]
        rationale = "Reviewed synthetic dependency test, not empirical data."
        if table == "A":
            values = [SemanticDecision("A.date", "independent", rationale, "sample_date", parameters={"start": "2020-01-01", "end": "2020-01-31"}),
                SemanticDecision("A.value", "independent", rationale, "sample_integer", parameters={"min": 1, "max": 9}),
                SemanticDecision("A.sum", "aggregate", rationale, parameters={"function": "sum"}, sources=[SourceRef("B.value")], group_ref="B.a_id")]
        elif table == "B":
            values = [SemanticDecision("B.value", "independent", rationale, "sample_integer", parameters={"min": 1, "max": 4})]
        else:
            path = next(r for r, d in request.payload["relations"].items() if d == "C.b_id -> B.a_id")
            values = [SemanticDecision("C.date", "dependent_date", rationale, parameters={"start": "2020-01-01", "end": "2021-01-01", "min_days": 1}, sources=[SourceRef("A.date", None if missing_path else path)]),
                SemanticDecision("C.double", "formula", rationale, sources=[SourceRef("A.value", path)],
                    expression=Expression("multiply", [{"column": "A.value"}, {"literal": 2}]))]
        return to_json(SemanticPlan(values))
    return FakeAdapter(response)


def test_two_hop_temporal_formula_and_supported_aggregate(tmp_path):
    bundle = chain_bundle()
    registry = Registry(); install_builtins(registry)
    planner = Planner(registry, chain_provider(bundle), tmp_path / "plan", planning_mode="semantic")
    results = planner.plan_bundle(bundle)
    assert all(r.validation.executable for r in results), [(r.table_id, asdict(r.validation)) for r in results]
    for size in (1, 4):
        report = populate(bundle, results, registry, tmp_path / str(size), row_counts={"A": 3, "B": 6, "C": 7}, seed=23, chunk_size=size)
        assert report["total_rows"] == 16
    one = json.loads((tmp_path / "1/rows.json").read_text())
    assert one == json.loads((tmp_path / "4/rows.json").read_text())
    a, b = {r["id"]: r for r in one["A"]}, {r["id"]: r for r in one["B"]}
    for r in one["C"]:
        parent = a[b[r["b_id"]]["a_id"]]
        assert r["date"] > parent["date"]
        assert r["double"] == 2 * parent["value"]
    for k, row in a.items():
        assert row["sum"] == sum(r["value"] for r in one["B"] if r["a_id"] == k)


def test_cross_table_dependency_requires_explicit_path(tmp_path):
    bundle = chain_bundle()
    registry = Registry(); install_builtins(registry)
    results = Planner(registry, chain_provider(bundle, missing_path=True), tmp_path,
        planning_mode="semantic").plan_bundle(bundle)
    c = next(r for r in results if r.table_id == "C")
    assert not c.validation.executable
    assert c.validation.issues[0].code == "ambiguous_entity_path"


def test_pending_custom_code_is_not_executed(tmp_path):
    col = InputColumn("x", "label", "string", Identity("urn:T", "urn:label"))
    bundle = InputBundle(OntologyContext("fixture", "a" * 64), [InputTable("T", "T", ["urn:T"], [col])])
    spec = MethodSpec("not_accepted", "1", "Pending test", {"value": "string"},
        {"type": "object", "additionalProperties": False}, implementation="def generate(context, parameters, entity_keys):\n    raise ValueError('MUST NOT RUN')\n",
        validation_conditions=["trusted_domain_validator"])
    decision = SemanticDecision("T.label", "independent", "A proposed unsupported domain algorithm.",
        new_method=spec, family="algorithmic")
    provider = FakeAdapter([to_json(SemanticPlan([decision]))])
    registry = Registry(); install_builtins(registry)
    result = Planner(registry, provider, tmp_path, planning_mode="semantic").plan_bundle(bundle)[0]
    assert result.validation.status == "needs_resolution"
    assert {i.code for i in result.validation.issues} >= {"method_pending", "runtime_validator_missing"}
    assert not any(m.spec.id == "not_accepted" for m in registry.data.methods)
    assert len(provider.requests) == 1


def test_targeted_repair_retains_valid_domain_decisions(tmp_path):
    columns = [InputColumn(name, name, "integer", Identity("urn:T", "urn:" + name)) for name in ("x", "y")]
    bundle = InputBundle(OntologyContext("fixture", "a" * 64), [InputTable("T", "T", ["urn:T"], columns)])
    requests = []
    def response(request):
        requests.append(request)
        if len(requests) == 1:
            ds = [SemanticDecision("T.x", "independent", "A bounded synthetic integer.", "sample_integer", parameters={"min": 1, "max": 4}),
                SemanticDecision("T.y", "independent", "A bounded synthetic integer.", "sample_integer", parameters={"min": 10, "max": 1})]
        else:
            assert request.payload["repair"]["targets"] == ["T.y"]
            ds = [SemanticDecision("T.y", "independent", "A corrected synthetic interval.", "sample_integer", parameters={"min": 1, "max": 5})]
        return to_json(SemanticPlan(ds))
    registry = Registry(); install_builtins(registry)
    result = Planner(registry, FakeAdapter(response), tmp_path, GenerationPolicy(repair_budget=1), planning_mode="semantic").plan_bundle(bundle)[0]
    assert result.validation.executable and result.repairs == 1
    assert registry.find(columns[0].identity).parameters["max"].value == 4


def test_same_generator_and_equal_keys_do_not_create_inheritance(tmp_path):
    bundle = InputBundle(OntologyContext("fixture", "a" * 64), [InputTable(t, t, ["urn:" + t], [
        InputColumn(t + ".id", "id", "integer", Identity("urn:" + t, "urn:id"), primary_key=True),
        InputColumn(t + ".value", "value", "integer", Identity("urn:" + t, "urn:value"))]) for t in ("A", "B")])
    def response(request):
        return to_json(SemanticPlan([SemanticDecision(request.payload["table"] + ".value", "independent", "Independent synthetic observation.",
            "sample_integer", parameters={"min": 1, "max": 4})]))
    registry = Registry(); install_builtins(registry)
    results = Planner(registry, FakeAdapter(response), tmp_path / "plan", planning_mode="semantic").plan_bundle(bundle)
    populate(bundle, results, registry, tmp_path / "pop", row_count=3)
    truth = json.loads((tmp_path / "pop/private/ground_truth.json").read_text())
    assert truth["pairs"] == []


def test_all_six_datatypes_compile_and_populate(tmp_path):
    laws = {"string": ("sample_categorical", {"values": ["a", "b"], "weights": [0.2, 0.8]}),
        "integer": ("sample_integer", {"min": 1, "max": 5}), "decimal": ("sample_decimal", {"min": 0, "max": 10, "scale": 2}),
        "boolean": ("sample_boolean", {"probability_true": 0.7}), "date": ("sample_date", {"start": "2020-01-01", "end": "2020-02-01"}),
        "datetime": ("sample_datetime", {"start": "2020-01-01T00:00:00Z", "end": "2020-01-02T00:00:00Z", "step_seconds": 60})}
    cols = [InputColumn("id", "id", "integer", Identity("urn:T", "urn:id"), primary_key=True)]
    cols += [InputColumn(k, k, k, Identity("urn:T", "urn:" + k)) for k in laws]
    bundle = InputBundle(OntologyContext("fixture", "a" * 64), [InputTable("T", "T", ["urn:T"], cols)])
    decisions = [SemanticDecision("T." + kind, "independent", "Explicit synthetic test law.", method, parameters=params) for kind, (method, params) in laws.items()]
    registry = Registry(); install_builtins(registry)
    results = Planner(registry, FakeAdapter([to_json(SemanticPlan(decisions))]), tmp_path / "plan", planning_mode="semantic").plan_bundle(bundle)
    assert all(r.validation.executable for r in results)
    assert populate(bundle, results, registry, tmp_path / "pop", row_count=3)["total_rows"] == 3


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_optional_fields_preserve_old_generation_snapshots(key):
    if not ARCHIVE.exists():
        pytest.skip("Private saved HPC artifacts unavailable")
    from contracts.ground_truth import generation_snapshot
    root = ARCHIVE / key
    expected = json.loads((root / "reference/population/private/generation_inputs.json").read_text())
    bundle = decode(InputBundle, json.loads((root / "input.json").read_text()))
    proposals = [decode(Proposal, r["proposal"]) for r in json.loads((root / "reference/planning_results.json").read_text())]
    assert generation_snapshot(bundle, proposals, Registry(root / "reference/registry.json")) == expected


def test_semantic_ollama_sends_one_table_request_and_preserves_provider_metadata(tmp_path):
    from contracts.providers.ollama import OllamaAdapter
    col = InputColumn("x", "name", "string", Identity("urn:T", "urn:name"))
    bundle = InputBundle(OntologyContext("fixture", "a" * 64), [InputTable("T", "T", ["urn:T"], [col])])
    decision = SemanticDecision("T.name", "independent", "Fictional labels for an offline protocol test.", "synthetic_name", parameters={"prefix": "Test"})
    adapter = OllamaAdapter(mode="semantic", trace_dir=tmp_path / "wire")
    calls = []
    def api(path, body):
        calls.append(body)
        return {"model": "mock-local-model", "message": {"content": to_json(SemanticPlan([decision]))}, "eval_count": 73, "prompt_eval_count": 120}
    adapter.api = api
    registry = Registry(); install_builtins(registry)
    result = Planner(registry, adapter, tmp_path / "plan").plan_bundle(bundle)[0]
    assert result.validation.executable and len(calls) == 1
    assert "definitions" not in calls[0]["format"]["properties"]
    assert result.proposal.planning["provider"]["usage"]["output_tokens"] == 73
    assert len(result.proposal.planning["semantic_plan_sha256"]) == 64


def test_unknown_hard_requirement_is_not_silently_dropped(tmp_path):
    from contracts.acceptance import Requirement
    bundle, spec, _, reference = case(tmp_path, "healthcare")
    hospital = next(t for t in bundle.tables if t.name == "Hospital")
    col = next(c for c in hospital.columns if c.name == "hospital_name")
    spec.requirements.append(Requirement("unknown-rule", "unknown_capability", col.id,
        Evidence("schema_explicit", "reviewed-external-requirement")))
    provider = fixture_provider(bundle, reviewed_decisions("healthcare", bundle, reference))
    registry = Registry(); install_builtins(registry)
    result = Planner(registry, provider, tmp_path / "plan", planning_mode="semantic", acceptance_spec=spec).plan(bundle, hospital.id)
    assert result.validation.status == "needs_resolution"
    assert result.validation.issues[0].code == "unrepresented_requirement"


def test_unsupported_distribution_is_not_silently_replaced(tmp_path):
    col = InputColumn("d", "date", "date", Identity("urn:T", "urn:date"))
    bundle = InputBundle(OntologyContext("fixture", "a" * 64), [InputTable("T", "T", ["urn:T"], [col])])
    d = SemanticDecision("T.date", "independent", "Seasonal admissions need a nonuniform law.", "sample_date",
        parameters={"start": "2020-01-01", "end": "2020-12-31"}, family="seasonal")
    registry = Registry(); install_builtins(registry)
    result = Planner(registry, FakeAdapter([to_json(SemanticPlan([d]))] * 3), tmp_path, planning_mode="semantic").plan_bundle(bundle)[0]
    assert not result.validation.executable
    assert result.validation.issues[0].code == "unsupported_law"


def test_semantic_cycles_remain_unresolved(tmp_path):
    columns = [InputColumn(name, name, "integer", Identity("urn:T", "urn:" + name)) for name in ("x", "y")]
    bundle = InputBundle(OntologyContext("fixture", "a" * 64), [InputTable("T", "T", ["urn:T"], columns)])
    decisions = [SemanticDecision("T." + a, "formula", "A deliberately cyclic negative test.",
        sources=[SourceRef("T." + b)], expression=Expression("multiply", [{"column": "T." + b}, {"literal": 2}])) for a, b in (("x", "y"), ("y", "x"))]
    registry = Registry(); install_builtins(registry)
    result = Planner(registry, FakeAdapter([to_json(SemanticPlan(decisions))]), tmp_path, planning_mode="semantic").plan_bundle(bundle)[0]
    assert not result.validation.executable and any(i.code == "cycle" for i in result.validation.issues)


def test_mapping_primitive_fails_on_unmapped_inputs():
    from contracts.method_builder import sample_records
    from contracts.models import ContractRef
    registry = Registry(); install_builtins(registry)
    with pytest.raises(ValueError, match="Unmapped"):
        sample_records(registry, ContractRef("lookup_mapping", "1"), {"mapping": {"A": "AA"}}, [1],
            {"seed": 42, "inputs": [{"source": "B"}]})
    with pytest.raises(ValueError):
        sample_records(registry, ContractRef("lookup_mapping", "1"), {"mapping": {"A": 10}}, [1],
            {"seed": 42, "inputs": [{"source": "A"}]})


def test_cited_evidence_preserves_original_statement_and_normalizes_id_whitespace(tmp_path):
    bundle, spec, _, reference = case(tmp_path, "healthcare")
    table = next(t for t in bundle.tables if t.name == "Hospital")
    registry = Registry(); install_builtins(registry)
    payload = Planner(registry, None, tmp_path, planning_mode="semantic", acceptance_spec=spec)._payload(bundle, table)
    decisions = reviewed_decisions("healthcare", bundle, reference)[table.id]
    inventory = trusted_inventory(payload)
    owner = inventory["attributes"][decisions[0].target]["id"]
    key = next(k for k, f in inventory["evidence"].items() if f["owner"] == owner)
    decisions[0].evidence_ids = ["  " + key + "  "]
    _, record = compile_semantic(payload, SemanticPlan(decisions), "fixture")
    assert record["decisions"][0]["evidence"][0] == inventory["evidence"][key]


def test_unit_occurrence_rejects_row_scope_and_wrong_raw_coefficient(tmp_path):
    bundle, spec, refs, reference = case(tmp_path, "industrial")
    table = next(t for t in bundle.tables if t.name == "Machine")
    decisions = reviewed_decisions("industrial", bundle, reference)[table.id]
    temp = next(d for d in decisions if d.canonical_unit == "C")
    temp.rendering = RenderingDecision("unit", "Fahrenheit", scope="row")
    registry = Registry(); install_builtins(registry)
    payload = Planner(registry, None, tmp_path, planning_mode="semantic", acceptance_spec=spec)._payload(bundle, table)
    # Use no forced visible-C requirement so the row-scope violation is isolated.
    payload["hard_requirements"] = []
    with pytest.raises(SemanticError, match="fixed per column"):
        compile_semantic(payload, SemanticPlan(decisions), "fixture")
    from contracts.variations import variation_errors
    definition = copy.deepcopy(next(d for d in reference.data.contracts if d.canonical_unit == "C"))
    next(v for v in definition.allowed_variations if v.kind == "affine").factor = "2"
    assert any("registered units" in msg for msg in variation_errors(definition, reference))


def test_entire_offline_replay_reports_hard_results_and_preserves_raw_history(tmp_path, monkeypatch):
    if not ARCHIVE.exists():
        pytest.skip("Private saved HPC artifacts unavailable")
    from scripts.replay_semantic_planning import main
    folder = tmp_path / "replay"
    monkeypatch.setattr("sys.argv", ["replay_semantic_planning.py", "--out", str(folder)])
    assert main() == 0
    verified = json.loads((folder / "verification.json").read_text())
    assert verified["fresh_model_calls"] == 0 and verified["historical_files_unchanged"] > 0
    rows = json.loads((folder / "stage_matrix.json").read_text())
    assert all(r["hard_semantic_checks"] == "passed" for r in rows if r["population"] == "complete")
    assert (folder / "INDEX.html").exists()
    assert (folder / "healthcare/extracted/DECISION_REVIEW.html").exists()
    review = (folder / "healthcare/extracted/DRY_RUN_REVIEW.md").read_text()
    assert "offline compiled semantic fixture" in review
    assert "Qwen semantic proposal" not in review


def test_custom_parameter_names_are_not_assumed_to_prove_support(tmp_path):
    from contracts.semantic import _preflight_laws
    from contracts.models import Dependency, Parameter, ContractRef
    from contracts.registry import contract_id
    bundle, spec, _, reference = case(tmp_path, "healthcare")
    table = next(t for t in bundle.tables if t.name == "Department")
    source = next(c for c in table.columns if c.name == "department_name")
    output = next(c for c in table.columns if c.name == "department_code")
    registry = Registry(); install_builtins(registry)
    payload = Planner(registry, None, tmp_path, planning_mode="semantic", acceptance_spec=spec)._payload(bundle, table)
    inventory = trusted_inventory(payload)
    definition = copy.deepcopy(reference.find(source.identity))
    definition.method = ContractRef("opaque_custom_law", "1")
    definition.constraints.pop("enum", None)
    ev = Evidence("llm_proposed", "fixture")
    op = Dependency("map", "conditional", [source.id], [output.id], ev,
        method=ContractRef("lookup_mapping", "1"), parameters={"mapping": Parameter({"A": "AA"}, ev)})
    proposal = Proposal(table.id, [], [], [], dependencies=[op])
    with pytest.raises(SemanticError) as exc:
        _preflight_laws(payload, proposal, {contract_id(source.identity): definition}, inventory)
    assert exc.value.code == "unverified_mapping_domain"
