"""Optional construction assurance, bounded audits and explicit review routing.

Offline programmatic fixtures, not evidence about model discovery or scale.
"""
from copy import deepcopy
from dataclasses import asdict
import json

import pytest

pytest.importorskip("contracts.assurance")  # Physical removal leaves core suites usable.

from contracts import FakeAdapter, Planner
from contracts.assurance import AssuranceError, AssuranceSession, MethodRule
from contracts.assurance.checks import check_construction, digest
from contracts.models import ContractRef
from contracts.population import populate
from contracts.population_store import RowStore
from contracts.shared_runtime import SharedRuntime
from tests.test_shared_resources import keyed_fixture, overlap_fixture, registry


def setup(tmp_path, fixture=keyed_fixture, *, mode="enforce", samples=3):
    bundle, shared = fixture()
    reg = registry(tmp_path)
    session = AssuranceSession(tmp_path / "assurance", mode=mode, sample_rows=samples)
    original = Planner(reg, FakeAdapter([]), tmp_path / "planning", shared_plan=shared)
    planner = session.wrap_planner(original)
    results = planner.plan_bundle(bundle)
    return bundle, shared, reg, session, original, results


def run(tmp_path, fixture=keyed_fixture, *, mode="enforce", samples=3, **kwargs):
    bundle, shared, reg, session, original, results = setup(tmp_path, fixture, mode=mode, samples=samples)
    report = session.populate(bundle, results, reg, tmp_path / "population",
        row_counts={"Alpha": 12, "Beta": 18}, seed=93, chunk_size=3, **kwargs)
    return bundle, shared, reg, session, original, results, report


@pytest.mark.parametrize("fixture", [overlap_fixture, keyed_fixture])
def test_assurance_is_bounded_and_does_not_change_generated_values(tmp_path, fixture):
    bundle, _, reg, session, _, results, report = run(tmp_path, fixture)
    assert report["contract_assurance"]["status"] == "verified_with_existing_runtime_checks"
    assert report["contract_assurance"]["population_scan"] is False
    assert session.certificate["construction_status"] == "verified"
    receipt = json.loads((tmp_path / "population/private/contract_assurance.json").read_text())
    units = json.loads((tmp_path / "population/plan.json").read_text())["execution_units"]
    # At most B point reads per participating table/group, plus B/table rendering.
    assert receipt["sample_point_reads"] <= 3 * len(bundle.tables) * (len(units) + 1)
    assert len([e for e in receipt["events"] if e["kind"] == "unit_completed"]) == len(units)
    assert all(c["status"] not in ("violated", "unsupported") for c in receipt["claims"])
    assert not session.reviews
    # A separate baseline population using the exact same accepted contract.
    populate(bundle, results, reg, tmp_path / "baseline", row_counts={"Alpha": 12, "Beta": 18}, seed=93, chunk_size=7)
    for table in bundle.tables:
        name = "tables/" + table.id + ".csv"
        assert (tmp_path / "population" / name).read_bytes() == (tmp_path / "baseline" / name).read_bytes()


def test_off_returns_original_planner_and_adds_no_artifacts(tmp_path):
    bundle, _, reg, session, original, results = setup(tmp_path, mode="off")
    assert session.wrap_planner(original) is original
    report = session.populate(bundle, results, reg, tmp_path / "population", row_counts={"Alpha": 12, "Beta": 18})
    assert "contract_assurance" not in report
    assert not (tmp_path / "assurance").exists()
    assert not (tmp_path / "population/private/contract_assurance.json").exists()


@pytest.mark.parametrize("tamper", ["edge", "key", "assignment", "rendering"])
def test_compiler_misinterpretations_are_rejected_from_metadata(tmp_path, tamper):
    bundle, shared, reg, session, planner, results = setup(tmp_path)
    plan = json.loads((tmp_path / "planning/generation_plan.json").read_text())
    if tamper == "edge":
        plan["dependency_edges"].pop()
    elif tamper == "key":
        group = next(g for g in plan["generation_groups"] if g["kind"] == "equivalent_values")
        group["members"][0]["key_column"] = "Alpha.id"
    elif tamper == "assignment":
        plan["generation_groups"][0]["members"][0]["field"] = "wrong_field"
    else:
        binding = next(b for p in results for b in p.proposal.bindings if b.column_id == "Beta.label")
        binding.representation.allowed_variations[0].parameters["case"].value = "lower"
    with pytest.raises(AssuranceError, match="human review"):
        session.certify(bundle, results, reg, plan, planner.policy)
    assert session.certificate is None
    assert list((tmp_path / "assurance/review_requests").glob("*.json"))


@pytest.mark.parametrize("tamper", ["resource", "method", "plan", "policy"])
def test_frozen_spec_drift_stops_before_output_publication(tmp_path, monkeypatch, tamper):
    bundle, _, reg, session, planner, results = setup(tmp_path)
    if tamper == "resource":
        reg.vocabulary("labels", "1").components["first"].append("Other")
    elif tamper == "method":
        method = reg.method(ContractRef("render_case", "1"))
        method.spec.purpose += " changed"
    elif tamper == "policy":
        planner.policy.locale = "different"
    else:
        import contracts.population as population
        build = population.build_plan
        def changed(*args):
            plan = build(*args)
            plan["execution_units"][0]["phase"] = "changed"
            return plan
        monkeypatch.setattr(population, "build_plan", changed)
    with pytest.raises((AssuranceError, ValueError), match="changed|unready"):
        session.populate(bundle, results, reg, tmp_path / "population", row_counts={"Alpha": 12, "Beta": 18})
    assert not (tmp_path / "population").exists()
    assert session.reviews


def test_runtime_canonical_corruption_is_caught_by_bounded_audit(tmp_path, monkeypatch):
    bundle, _, reg, session, _, results = setup(tmp_path, overlap_fixture, samples=2)
    original = SharedRuntime.group_values
    def corrupt(self, group, batches, definitions):
        outputs = original(self, group, batches, definitions)
        for column, (values, _) in outputs.items():
            if column.endswith(".code"):
                values[:] = ["WRONG"] * len(values)
        return outputs
    monkeypatch.setattr(SharedRuntime, "group_values", corrupt)
    with pytest.raises(AssuranceError, match="Sampled tuple"):
        session.populate(bundle, results, reg, tmp_path / "population", row_counts={"Alpha": 12, "Beta": 18})
    assert not (tmp_path / "population").exists()


def test_audit_mode_records_unsupported_guarantees_without_blocking(tmp_path, monkeypatch):
    import contracts.assurance.session as module
    original = module.check_construction
    def uncertain(*args, **kwargs):
        return original(*args, **kwargs) + [{"id": "new_requirement", "status": "unsupported", "guarantee": "Needs independent review", "operations": []}]
    monkeypatch.setattr(module, "check_construction", uncertain)
    *_, report = run(tmp_path, mode="audit", samples=0)
    assert report["contract_assurance"]["status"] == "needs_review"
    assert report["contract_assurance"]["sample_point_reads"] == 0
    assert report["contract_assurance"]["bounded_audits"] == "not_performed"
    assert list((tmp_path / "assurance/review_requests").glob("*.json"))


def test_unresolved_model_requirement_routes_to_human_without_substitution(tmp_path):
    bundle, shared = keyed_fixture()
    shared.unresolved.append("Unclear whether these keys identify the same entity")
    reg = registry(tmp_path)
    session = AssuranceSession(tmp_path / "assurance")
    provider = FakeAdapter([])
    planner = session.wrap_planner(Planner(reg, provider, tmp_path / "planning", shared_plan=shared))
    with pytest.raises(ValueError, match="Unclear whether"):
        planner.plan_shared(bundle)
    request = json.loads(next((tmp_path / "assurance/review_requests").glob("*.json")).read_text())
    assert request["status"] == "awaiting_human_review"
    assert request["resolution"] is None
    assert request["planning_context"]["shared_plan_proposal"]["unresolved"] == shared.unresolved
    assert provider.requests == []


def test_pending_review_cannot_be_bypassed_with_an_old_certificate(tmp_path):
    bundle, _, reg, session, _, results = setup(tmp_path)
    session.exception("uncertain_contract", ValueError("Human clarification required"))
    with pytest.raises(AssuranceError, match="Unresolved human-review requests"):
        session.populate(bundle, results, reg, tmp_path / "population", row_counts={"Alpha": 12, "Beta": 18})
    assert not (tmp_path / "population").exists()


@pytest.mark.parametrize("mode", ["enforce", "audit"])
def test_explicit_model_uncertainty_is_not_silently_repaired_away(tmp_path, mode):
    from contracts.models import to_json
    bundle, shared = keyed_fixture()
    uncertain = deepcopy(shared)
    uncertain.unresolved.append("Human clarification: are these business keys comparable?")
    provider = FakeAdapter([to_json(uncertain), to_json(shared)])
    reg = registry(tmp_path)
    session = AssuranceSession(tmp_path / "assurance", mode=mode)
    original = Planner(reg, provider, tmp_path / "planning", planning_mode="shared")
    planner = session.wrap_planner(original)
    if mode == "enforce":
        with pytest.raises(AssuranceError, match="Human clarification"):
            planner.plan_bundle(bundle)
        assert len(provider.requests) == 1
    else:
        with pytest.raises(ValueError, match="unresolved|Human clarification"):
            planner.plan_bundle(bundle)
        assert len(provider.requests) == 1
        assert session.certificate is None  # Planning stopped before a certificate could be issued.
    assert original.provider is provider
    requests = [json.loads(p.read_text()) for p in (tmp_path / "assurance/review_requests").glob("*.json")]
    assert any(r["category"] == "semantic_clarification" and r["planning_context"]["model_proposal"]["unresolved"] for r in requests)


def test_infeasible_model_requirement_goes_to_human_before_target_is_changed(tmp_path):
    from contracts.models import to_json
    bundle, shared = overlap_fixture()
    infeasible = deepcopy(shared)
    infeasible.relationships[0].target_overlap = 0.123
    provider = FakeAdapter([to_json(infeasible), to_json(shared)])
    session = AssuranceSession(tmp_path / "assurance")
    planner = session.wrap_planner(Planner(registry(tmp_path), provider, tmp_path / "planning", planning_mode="shared"))
    with pytest.raises(AssuranceError, match="infeasible"):
        planner.plan_bundle(bundle)
    assert len(provider.requests) == 1
    request = json.loads(next((tmp_path / "assurance/review_requests").glob("*.json")).read_text())
    assert request["planning_context"]["model_proposal"]["relationships"][0]["target_overlap"] == 0.123


def test_unit_monitor_rejects_out_of_order_or_duplicate_execution(tmp_path):
    bundle, _, reg, session, _, results = setup(tmp_path)
    from contracts.models import decode
    from contracts.population_config import PopulationScenario
    plans = {r.table_id: r.proposal for r in results}
    plan = json.loads((tmp_path / "planning/generation_plan.json").read_text())
    session.before_execution(bundle, plans, reg, plan, {"Alpha": 12, "Beta": 18}, 93, decode(PopulationScenario, {}))
    dependent = next(u for u in plan["execution_units"] if any(b == u["id"] for _, b in plan["dependency_edges"]))
    with pytest.raises(AssuranceError, match="before its producers"):
        session.before_unit(dependent)


def test_resource_checks_do_not_touch_population_store(tmp_path, monkeypatch):
    bundle, _, reg, session, _, results = setup(tmp_path)
    plan = json.loads((tmp_path / "planning/generation_plan.json").read_text())
    def no_scan(*args, **kwargs):
        raise AssertionError("Assurance construction must not inspect population rows")
    monkeypatch.setattr(RowStore, "scan", no_scan)
    claims = check_construction(bundle, [r.proposal for r in results], reg, plan)
    assert all(c["status"] not in ("violated", "unsupported") for c in claims)


def test_runtime_assurance_never_uses_full_store_scans(tmp_path, monkeypatch):
    from unittest.mock import patch
    after, finish = AssuranceSession.after_unit, AssuranceSession.finish
    def bounded_after(self, unit, store, *args):
        with patch.object(store, "scan", side_effect=AssertionError("Assurance must use bounded point reads")):
            return after(self, unit, store, *args)
    def bounded_finish(self, stage, store, *args):
        with patch.object(store, "scan", side_effect=AssertionError("Assurance must use bounded point reads")):
            return finish(self, stage, store, *args)
    monkeypatch.setattr(AssuranceSession, "after_unit", bounded_after)
    monkeypatch.setattr(AssuranceSession, "finish", bounded_finish)
    *_, report = run(tmp_path, overlap_fixture)
    assert report["contract_assurance"]["status"] == "verified_with_existing_runtime_checks"


def test_audit_point_read_budget_does_not_grow_with_population(tmp_path):
    bundle, _, reg, session, _, results, first = run(tmp_path, overlap_fixture, samples=2)
    second = session.populate(bundle, results, reg, tmp_path / "larger",
                              row_counts={"Alpha": 40, "Beta": 60}, seed=93, chunk_size=7)
    assert first["total_rows"] == 30 and second["total_rows"] == 100
    assert first["contract_assurance"]["sample_point_reads"] == second["contract_assurance"]["sample_point_reads"] == 8


def test_human_method_rule_is_exact_spec_bound(tmp_path):
    bundle, _, reg, session, planner, results = setup(tmp_path)
    plan = json.loads((tmp_path / "planning/generation_plan.json").read_text())
    binding = next(b for p in results for b in p.proposal.bindings if b.column_id == "Alpha.id")
    definition = reg.get(binding.contract)
    spec = deepcopy(reg.method(definition.method).spec)
    spec.id = "reviewed_custom_identifier"
    reg.add_method(spec, "accepted", {"passed": True, "kind": "reviewed_test_fixture"})
    definition.method = ContractRef(spec.id, spec.version)
    rule = MethodRule(spec.id, spec.version, digest(asdict(spec)), "independent-test-reviewer",
                      "Integer logical-key identity", lambda parameters: parameters == {})
    without = check_construction(bundle, [r.proposal for r in results], reg, plan)
    assert next(c for c in without if c["id"] == "generator:Alpha.id")["status"] == "unsupported"
    with_rule = check_construction(bundle, [r.proposal for r in results], reg, plan, [rule])
    assert next(c for c in with_rule if c["id"] == "generator:Alpha.id")["status"] == "construction_verified"
    spec.purpose += " different"
    reg.method(definition.method).spec = spec
    changed = check_construction(bundle, [r.proposal for r in results], reg, plan, [rule])
    assert next(c for c in changed if c["id"] == "generator:Alpha.id")["status"] == "unsupported"


def test_empty_populations_are_not_reported_as_exercised(tmp_path):
    bundle, shared = keyed_fixture()
    shared.relationships = [r for r in shared.relationships if r.kind == "keyed_reuse"]
    reg = registry(tmp_path)
    session = AssuranceSession(tmp_path / "assurance")
    planner = session.wrap_planner(Planner(reg, FakeAdapter([]), tmp_path / "planning", shared_plan=shared))
    results = planner.plan_bundle(bundle)
    report = session.populate(bundle, results, reg, tmp_path / "population", row_counts={"Alpha": 0, "Beta": 0})
    receipt = json.loads((tmp_path / "population/private/contract_assurance.json").read_text())
    assert receipt["bounded_audits"] == "not_performed"
    assert set(receipt["not_exercised_empty_tables"]) == {"Alpha", "Beta"}
    assert report["contract_assurance"]["sample_point_reads"] == 0


def test_planning_cli_can_opt_in_without_a_model(tmp_path):
    from scripts.plan_contracts import main
    from contracts.models import to_json
    import sys
    from unittest.mock import patch
    bundle, shared = overlap_fixture()
    (tmp_path / "input.json").write_text(to_json(bundle))
    (tmp_path / "shared.json").write_text(to_json(shared))
    arguments = ["plan_contracts", "--bundle", str(tmp_path / "input.json"), "--shared-plan", str(tmp_path / "shared.json"),
                 "--out", str(tmp_path / "cli"), "--assurance", "enforce"]
    with patch.object(sys, "argv", arguments):
        assert main() == 0
    assert (tmp_path / "cli/assurance/certificate.json").exists()


def test_structural_fk_cycles_retain_construction_coverage(tmp_path):
    def fixture():
        from tests.test_generation_groups import cyclic_fk_inputs
        from contracts.shared_models import SharedPlan
        return cyclic_fk_inputs(), SharedPlan()
    *_, report = run(tmp_path, fixture, samples=2)
    assert report["contract_assurance"]["status"] == "verified_with_existing_runtime_checks"
    receipt = json.loads((tmp_path / "population/private/contract_assurance.json").read_text())
    structural = [c for c in receipt["claims"] if c["id"].startswith("structural:")]
    assert len(structural) == 2
    assert all(c["status"] == "construction_verified" for c in structural)


def test_core_can_run_when_assurance_import_is_unavailable(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    code = '''
import sys, tempfile
from pathlib import Path
class RejectAssurance:
    def find_spec(self, fullname, *args):
        if fullname == "contracts.assurance" or fullname.startswith("contracts.assurance."):
            raise AssertionError("Disabled core attempted to import optional assurance")
sys.meta_path.insert(0, RejectAssurance())
from contracts import Planner, Registry, install_builtins, FakeAdapter
from contracts.population import populate
from examples.contracts.shared_resources_offline import fixtures
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    _, bundle, shared = fixtures()[0]
    registry = Registry()
    install_builtins(registry)
    planner = Planner(registry, FakeAdapter([]), root, shared_plan=shared)
    results = planner.plan_bundle(bundle)
    report = populate(bundle, results, registry, root / "population", row_counts={"Alpha": 12, "Beta": 18})
    assert "contract_assurance" not in report
assert "contracts.assurance" not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_pipeline_opt_in_and_failed_rerun_preserve_review_artifacts(tmp_path, monkeypatch):
    from scripts import run_pipeline
    from contracts.models import to_json
    from types import SimpleNamespace
    import sys
    bundle, shared = overlap_fixture()
    bundle.ontology_evidence = {"format_version": "1", "graph_sha256": "offline-empty-evidence",
        "scope": "offline-fixture", "reasoning": "none", "sources": {}, "statements": [],
        "constructs": [], "mappings": [], "correspondences": [], "coverage": {}}
    schema = SimpleNamespace(save=lambda path: path.write_text("{}"))
    monkeypatch.setattr(run_pipeline, "load_pipeline_inputs", lambda *args: (schema, bundle, {}, {}))
    monkeypatch.setattr(run_pipeline, "OllamaAdapter", lambda *args, **kwargs: FakeAdapter([]))
    shared_file = tmp_path / "shared.json"
    shared_file.write_text(to_json(shared))
    output = tmp_path / "pipeline"
    arguments = ["run_pipeline", "--ontology", str(tmp_path / "example.ttl"), "--out", str(output),
                 "--mode", "shared", "--shared-plan", str(shared_file), "--rows", "12", "--assurance", "enforce",
                 "--assurance-sample-rows", "2"]
    monkeypatch.setattr(sys, "argv", arguments)
    assert run_pipeline.main() == 0
    receipt = json.loads((output / "population/private/contract_assurance.json").read_text())
    assert receipt["status"] == "verified_with_existing_runtime_checks"
    assert (output / "assurance/certificate.json").exists()
    previous = (output / "population/tables/Alpha.csv").read_bytes()
    shared.unresolved.append("Human must resolve the intended area relationship")
    shared_file.write_text(to_json(shared))
    assert run_pipeline.main() == 1
    assert previous == (output / "population/tables/Alpha.csv").read_bytes()
    assert list((tmp_path / "pipeline.last_failure/assurance/review_requests").glob("*.json"))
