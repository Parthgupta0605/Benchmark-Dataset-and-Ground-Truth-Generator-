from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.capabilities import (extension_request, persist_request, review_runtime_extension, validate_request)
from contracts.models import ContractRef, GenerationPolicy, to_json
from contracts.population import populate
from contracts.semantic import SemanticDecision, SemanticPlan
from examples.generalization.checked_codes import (request_for, review_fixtures, unrelated_bundle, validate_codes)


def test_gap_review_acceptance_reuse_and_population_on_unrelated_schemas(tmp_path, monkeypatch):
    registry = Registry(tmp_path / "registry.json"); install_builtins(registry)
    gap = request_for()
    bundle = unrelated_bundle()
    decision = SemanticDecision("Museum.asset_code", "unsupported_capability", gap.intent.description, capability=gap)
    result = Planner(registry, FakeAdapter([to_json(SemanticPlan([decision]))]), tmp_path / "gap",
        planning_mode="semantic").plan_bundle(bundle)[0]
    assert not result.validation.executable
    artifacts = list((tmp_path / "gap").rglob("capability_request.json"))
    assert len(artifacts) == 1
    assert json.loads(artifacts[0].read_text())["disposition"] == "pending_review"
    assert registry.method(ContractRef("weighted_mod10_code", "1")) is None
    # Normal planning is incapable of executing a proposed method.
    decision = SemanticDecision("Museum.asset_code", "independent", "Reviewed fictional bounded code law",
        new_method=gap.proposal.method, parameters={"prefix": "M-", "width": 3}, family="algorithmic", unique=True)
    from contracts import method_builder
    original = method_builder._generated_sample
    monkeypatch.setattr(method_builder, "_generated_sample", lambda *a: pytest.fail("Pending method executed"))
    pending = Planner(registry, FakeAdapter([to_json(SemanticPlan([decision]))]), tmp_path / "pending",
        planning_mode="semantic").plan_bundle(bundle)[0]
    assert not pending.validation.executable
    with pytest.raises(ValueError, match="unready"):
        populate(bundle, [pending], registry, tmp_path / "blocked", row_count=4)
    assert not (tmp_path / "blocked").exists()
    monkeypatch.setattr(method_builder, "_generated_sample", original)
    checks = {"checked_code": validate_codes}
    accepted = review_runtime_extension(registry, gap, review_fixtures(), checks, reviewer="trusted-local-test", artifact_dir=tmp_path / "review")
    assert accepted["disposition"] == "accepted", accepted
    prior = deepcopy(asdict(registry.method(ContractRef("weighted_mod10_code", "1"))))
    reused = review_runtime_extension(registry, request_for("WaterGrid.asset_code"), [], checks,
        reviewer="trusted-local-test", artifact_dir=tmp_path / "reuse")
    assert reused["disposition"] == "reused"
    assert asdict(registry.method(ContractRef("weighted_mod10_code", "1"))) == prior
    for name, prefix in (("Museum", "M-"), ("WaterGrid", "W-")):
        bundle = unrelated_bundle(name)
        raw = SemanticDecision(name + ".asset_code", "independent", "Reviewed fictional bounded code law",
            "weighted_mod10_code", parameters={"prefix": prefix, "width": 3}, family="algorithmic", unique=True)
        results = Planner(registry, FakeAdapter([to_json(SemanticPlan([raw]))]), tmp_path / name / "plan", planning_mode="semantic").plan_bundle(bundle)
        assert all(r.validation.executable for r in results), [asdict(r.validation) for r in results]
        for chunk in (1, 4):
            out = tmp_path / name / str(chunk)
            report = populate(bundle, results, registry, out, row_count=4, seed=91, chunk_size=chunk)
            assert report["total_rows"] == 4 and all(c["passed"] for c in report["pk_checks"])
            assert (out / "private/canonical.sqlite3").exists()
            truth = json.loads((out / "private/ground_truth.json").read_text())
            assert truth["pairs"] == []  # A shared implementation establishes no relationship.
        assert (tmp_path / name / "1/rows.json").read_bytes() == (tmp_path / name / "4/rows.json").read_bytes()


@pytest.mark.parametrize("code", [
    'def generate(context, parameters, entity_keys):\n    return [{"value": "invalid"} for key in entity_keys]\n',
    'import random\ndef generate(context, parameters, entity_keys):\n    return [{"value": str(random.random())} for key in entity_keys]\n'])
def test_invalid_and_nondeterministic_extensions_are_not_adopted(tmp_path, code):
    registry = Registry(); gap = request_for()
    gap.proposal.method.implementation = code
    gap.proposal.method.imports = ["random"] if "random" in code else []
    result = review_runtime_extension(registry, gap, review_fixtures(), {"checked_code": validate_codes},
        reviewer="trusted-local-test", artifact_dir=tmp_path)
    assert result["disposition"] == "rejected"
    assert registry.data.methods == []


def test_core_proposal_is_text_and_never_applied(tmp_path):
    gap = request_for()
    marker = tmp_path / "SHOULD_NOT_EXIST"
    gap.proposal = replace(gap.proposal, scope="core_system", method=None,
        design_patch=f'from pathlib import Path; Path({str(marker)!r}).write_text("bad")')
    result = review_runtime_extension(Registry(), gap, [], {}, reviewer="trusted-local-test", artifact_dir=tmp_path)
    assert result["disposition"] == "pending_review" and not marker.exists()
    assert not result["core_modified"]
    request = extension_request(gap, Registry())
    assert "development-time" in request.system


def test_gap_cannot_fabricate_types_evidence_or_output_interfaces():
    gap = request_for()
    inventory = {"attributes": {"Museum.asset_code": {"dtype": "integer"}}, "evidence": {}, "relations": {}}
    with pytest.raises(ValueError, match="attribute/type"):
        validate_request(gap, inventory)
    gap.proposal.method.outputs = {"value": "integer"}
    with pytest.raises(ValueError, match="output types"):
        persist_request("unused", gap)
