"""Stage boundaries and saved-plan execution, without a live model service."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest

from contracts import FakeAdapter
from contracts.models import InputBundle, decode
from contracts.registry import atomic_json
from examples.contracts.shared_resources_offline import fixtures
from scripts import build_schema, plan_contracts, populate_tables, run_pipeline

ROOT = Path(__file__).resolve().parents[1]


def invoke(monkeypatch, module, *arguments):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, arguments)])
    return module.main()


def test_schema_stage_uses_full_pipeline_conversion(monkeypatch, tmp_path):
    source = ROOT / "ontologies/toy_local_pipeline.ttl"
    out = tmp_path / "schema"
    assert invoke(monkeypatch, build_schema, "--ontology", source, "--out", out) == 0
    bundle = decode(InputBundle, json.loads((out / "input.json").read_text()))
    assert {t.name for t in bundle.tables} == {"Device", "Reading"}
    assert json.loads((out / "schema_report.json").read_text())["status"] == "complete"
    _, expected, _, _ = run_pipeline.load_pipeline_inputs(source)
    assert asdict(bundle) == asdict(expected)
    assert (out / "schema.json").exists() and (out / "ontology_evidence_audit.json").exists()


def test_schema_failure_preserves_diagnostics(monkeypatch, tmp_path):
    assert invoke(monkeypatch, build_schema, "--ontology", tmp_path / "missing.owl", "--out", tmp_path / "out") == 1
    assert json.loads((tmp_path / "out/schema_report.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("case", fixtures(), ids=lambda case: case[0])
@pytest.mark.parametrize("assurance", ["off", "enforce"])
def test_planning_and_population_round_trip(monkeypatch, tmp_path, case, assurance):
    name, bundle, shared = case
    atomic_json(tmp_path / "input.json", bundle)
    atomic_json(tmp_path / "shared.json", shared)
    plan_dir, out = tmp_path / "planning", tmp_path / "tables"

    def no_network(*args, **kwargs):
        raise AssertionError("Supplied fully covered plan must not contact Ollama")

    monkeypatch.setattr(plan_contracts.OllamaAdapter, "api", no_network)
    assert invoke(monkeypatch, plan_contracts, "--bundle", tmp_path / "input.json", "--out", plan_dir,
        "--mode", "shared", "--shared-plan", tmp_path / "shared.json", "--rows", 12,
        "--max-resources", 40, "--assurance", assurance) == 0
    contract = json.loads((plan_dir / "generated_contract.json").read_text())
    assert contract["shared_plan"] and len(contract["tables"]) == 2
    assert json.loads((plan_dir / "policy.json").read_text())["max_resources"] == 40
    assert json.loads((plan_dir / "generation_plan.json").read_text())["engine"] == "column_group_dag"
    original_registry = (plan_dir / "registry.json").read_bytes()
    assert invoke(monkeypatch, populate_tables, "--input", tmp_path / "input.json", "--plans", plan_dir / "planning_results.json",
        "--registry", plan_dir / "registry.json", "--out", out, "--rows", 12, "--seed", 93,
        "--chunk-size", 3, "--assurance", assurance, "--assurance-sample-rows", 2) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "complete" and report["total_rows"] == 24
    if assurance != "off":
        assert report["contract_assurance"]["status"] == "verified_with_existing_runtime_checks"
    else:
        assert not out.with_name(out.name + ".assurance").exists()
    assert (plan_dir / "registry.json").read_bytes() == original_registry
    # Population can be repeated in a fresh process, with no provider configuration.
    rerun = tmp_path / "rerun"
    completed = subprocess.run([sys.executable, str(ROOT / "scripts/populate_tables.py"),
        "--input", str(tmp_path / "input.json"), "--plans", str(plan_dir / "planning_results.json"),
        "--registry", str(plan_dir / "registry.json"), "--out", str(rerun), "--rows", "12", "--seed", "93"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert (out / "rows.json").read_bytes() == (rerun / "rows.json").read_bytes()


def test_planning_profile_flags_override_profile(monkeypatch, tmp_path):
    _, bundle, shared = fixtures()[0]
    atomic_json(tmp_path / "input.json", bundle)
    atomic_json(tmp_path / "shared.json", shared)
    atomic_json(tmp_path / "profile.json", {"model": "profile-model", "mode": "shared", "max_tokens": 4000, "thinking": True})
    observed = {}

    def adapter(model, base_url, **kwargs):
        observed.update(model=model, base_url=base_url, **kwargs)
        return FakeAdapter([])

    monkeypatch.setattr(plan_contracts, "OllamaAdapter", adapter)
    assert invoke(monkeypatch, plan_contracts, "--bundle", tmp_path / "input.json", "--out", tmp_path / "planning",
        "--shared-plan", tmp_path / "shared.json", "--profile", tmp_path / "profile.json", "--model", "override-model",
        "--base-url", "http://127.0.0.1:9999", "--no-thinking") == 0
    assert observed["model"] == "override-model" and observed["max_tokens"] == 4000
    assert observed["base_url"] == "http://127.0.0.1:9999" and observed["thinking"] is False
    assert observed["mode"] == "semantic"


def test_population_rejects_missing_registry_and_does_not_replace_output(monkeypatch, tmp_path):
    out = tmp_path / "tables"
    out.mkdir()
    (out / "sentinel.csv").write_text("previous successful output")
    assert invoke(monkeypatch, populate_tables, "--input", tmp_path / "input.json", "--plans", tmp_path / "plans.json",
        "--registry", tmp_path / "missing_registry.json", "--out", out) == 1
    assert (out / "sentinel.csv").read_text() == "previous successful output"
    assert "registry" in json.loads((tmp_path / "tables.last_failure.json").read_text())["error"]


def test_population_output_cannot_contain_inputs(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, populate_tables, "--input", tmp_path / "input.json", "--plans", tmp_path / "plans.json",
               "--registry", tmp_path / "registry.json", "--out", tmp_path)
    assert error.value.code == 2
