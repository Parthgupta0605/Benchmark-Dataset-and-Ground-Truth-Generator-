"""Bounded live semantic pilot, independent CSV checks, and gated small-case run.

Inference occurs only in the externally allocated PBS GPU job. Fixture injection
exists for offline tests and is explicitly labelled, never accepted by the gate.
"""
import argparse
import csv
import hashlib
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contracts import Planner, Registry, install_builtins
from contracts.acceptance import AcceptanceSpec
from contracts.models import GenerationPolicy, InputBundle, decode
from contracts.population import populate
from contracts.providers.ollama import OllamaAdapter
from contracts.providers.profile import ModelProfile
from contracts.registry import atomic_json
from examples.dry_runs.reporting import Document, build_reports, inspect
from examples.dry_runs.scenarios import (SCENARIOS, acceptance_specification, ontology_text,
    prepare_bundle, scenario_settings)
from scripts.run_pipeline import load_pipeline_inputs
from scripts.run_three_scenario_dry_run import contracts_export, prepare, read, run_pass, source_hashes


def now():
    return datetime.now(timezone.utc).isoformat()


def settings(profile, repair_budget=0):
    p = decode(ModelProfile, read(profile))
    if p.mode != "semantic":
        raise ValueError("This experiment requires the semantic protocol")
    return SimpleNamespace(**asdict(p), profile=Path(profile), seed=42, chunk_size=3, repair_budget=repair_budget)


def pilot_gate(report):
    return (report.get("status") == "complete" and report.get("live_model_used") is True
        and report.get("independent_checks", {}).get("status") == "passed"
        and report.get("hard_semantic_checks") == "passed"
        and report.get("total_rows") == 11 and report.get("executable_tables") == 2)


def independent_pilot_checks(folder, bundle, spec):
    report = read(folder / "population/report.json")
    values = {}
    for table in report["tables"]:
        with (folder / "population" / table["path"]).open(newline="", encoding="utf-8") as handle:
            values[table["name"]] = list(csv.DictReader(handle))
    cols = {c.id: c.name for t in bundle.tables for c in t.columns}
    rule = next(r for r in spec.requirements if r.kind == "functional_mapping")
    mapping = rule.parameters["mapping"]
    target, source = cols[rule.column_id], cols[rule.parameters["source_column"]]
    pk = next(c.name for t in bundle.tables if t.name == "Hospital" for c in t.columns if c.primary_key)
    dept = next(t for t in bundle.tables if t.name == "Department")
    fk = next(c.name for c in dept.columns if c.foreign_table)
    parent_keys = {r[pk] for r in values["Hospital"]}
    checks = [
        {"check": "Hospital row count", "passed": len(values["Hospital"]) == 4},
        {"check": "Department row count", "passed": len(values["Department"]) == 7},
        {"check": "Hospital PK uniqueness", "passed": len(parent_keys) == 4},
        {"check": "Department FK containment", "passed": all(r[fk] in parent_keys for r in values["Department"])},
        {"check": "Department name -> code", "passed": all(mapping.get(r[source]) == r[target] for r in values["Department"])},
    ]
    return {"status": "passed" if all(c["passed"] for c in checks) else "failed", "checks": checks,
        "method": "Independent CSV counts, set containment and source-declared mapping; no producer execution helpers",
        "empirical_realism": "not_verified"}, values


def pilot_review(out, report, bundle, results, registry, rows):
    names = {c.id: t.name + "." + c.name for t in bundle.tables for c in t.columns}
    doc = Document("Fresh Qwen semantic pilot: Hospital and Department")
    doc.paragraph("Status: " + report["status"] + ". " + report["provenance"])
    doc.paragraph("This is a two-table subgraph of the healthcare example: 4 hospitals and 7 departments. Source-required mapping/wiring is compiled by code, not credited as model inference. Empirical realism and benchmark certification are not established.")
    doc.table(["Item", "Observed"], [[k, report.get(k)] for k in (
        "live_model_used", "executable_tables", "total_rows", "hard_semantic_checks", "elapsed_seconds", "usage", "error")])
    doc.table(["Table", "Strict status", "Issues"], [[next(t.name for t in bundle.tables if t.id == r.table_id), r.validation.status,
        [asdict(i) for i in r.validation.issues if i.severity != "warning"]] for r in results])
    doc.heading("Actual model domain decisions")
    decisions = []
    for path in sorted((out / "runs").rglob("response-*.txt")):
        try:
            parsed = json.loads(path.read_text())
        except ValueError:
            continue
        for d in parsed.get("decisions", []) if isinstance(parsed, dict) else []:
            if isinstance(d, dict):
                decisions.append([path.name, d.get("target"), d.get("kind"), d.get("method_id"), d.get("parameters"), d.get("sources"), d.get("rationale")])
    doc.paragraph("Every response attempt is shown, including rejected choices. Only the strict results above determine acceptance.")
    doc.table(["Attempt", "Target", "Kind", "Generator", "Parameters", "Sources", "Rationale"], decisions)
    doc.heading("Compiled executable operations")
    doc.table(["Kind", "Inputs", "Outputs", "Scope", "Ports"], [[op.kind, [names[c] for c in op.inputs], [names[c] for c in op.outputs],
        op.scope, {"inputs": op.input_fields, "outputs": op.output_fields}] for r in results if r.proposal for op in r.proposal.dependencies])
    for table in bundle.tables:
        doc.heading(table.name + " generated rows")
        if rows.get(table.name):
            headers = list(rows[table.name][0])
            doc.table(headers, [[r[h] for h in headers] for r in rows[table.name]])
        else:
            doc.paragraph("NOT GENERATED")
    doc.heading("Independent checks")
    doc.table(["Check", "Passed"], [[c["check"], c["passed"]] for c in report.get("independent_checks", {}).get("checks", [])])
    doc.link("Actual wire requests/responses", "model_calls/") if (out / "model_calls").exists() else None
    doc.link("Strict planning results", "planning_results.json")
    doc.link("Run metadata", "pass_report.json")
    doc.save(out, "PILOT_REVIEW")


def run_pilot(out, args, provider=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Pilot requires a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    live = provider is None
    started = time.monotonic()
    report = {"status": "running", "started_utc": now(), "live_model_used": live,
        "provenance": "Fresh live Qwen semantic decisions plus trusted source requirements" if live else "offline protocol fixture; not live inference",
        "seed": args.seed, "chunk_size": args.chunk_size, "repair_budget": args.repair_budget,
        "profile": asdict(decode(ModelProfile, read(args.profile))), "population_model_calls": 0,
        "source_sha256": source_hashes(), "hard_semantic_checks": "not_performed"}
    report["hpc_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    atomic_json(out / "pass_report.json", report)
    (out / "source.ttl").write_text(ontology_text("healthcare"), encoding="utf-8")
    schema, raw, audit, loaded = load_pipeline_inputs(out / "source.ttl")
    schema.save(out / "full_schema.json")
    full, changes = prepare_bundle("healthcare", raw)
    atomic_json(out / "full_input.json", full)
    atomic_json(out / "upstream_changes.json", changes)
    atomic_json(out / "schema_audit.json", audit)
    atomic_json(out / "scenario_spec.json", SCENARIOS["healthcare"])
    bundle = decode(InputBundle, asdict(full))
    bundle.tables = [t for t in bundle.tables if t.name in ("Hospital", "Department")]
    columns = {c.id for t in bundle.tables for c in t.columns}
    original = acceptance_specification("healthcare", full,
        {"source.ttl": out / "source.ttl", "scenario_spec.json": out / "scenario_spec.json"})
    spec = AcceptanceSpec("healthcare-two-table-live-pilot-v1", [r for r in original.requirements if r.column_id in columns], original.source_sha256)
    atomic_json(out / "input.json", bundle)
    atomic_json(out / "acceptance_spec.json", spec)
    registry = Registry(out / "registry.json")
    install_builtins(registry)
    results, rows = [], {}
    try:
        if provider is None:
            profile = asdict(decode(ModelProfile, read(args.profile)))
            evidence_transport = profile.pop("evidence_transport")
            provider = OllamaAdapter(**profile, seed=args.seed, trace_dir=out / "model_calls")
            models = provider.api("/api/tags")["models"]
            selected = next((m for m in models if m.get("name") == args.model or m.get("model") == args.model), None)
            if selected is None:
                raise ValueError("Pinned model not installed")
            atomic_json(out / "model.json", {"server": provider.api("/api/version"), "model": selected, "mode": "semantic", "fresh_inference": True, "settings": profile})
            if evidence_transport == "lossless":
                from contracts.providers.complete_evidence import CompleteEvidenceAdapter
                provider = CompleteEvidenceAdapter(provider, out / "prompt_projection")
        planner = Planner(registry, provider, out, GenerationPolicy(repair_budget=args.repair_budget),
            planning_mode="semantic", acceptance_spec=spec)
        results = []
        from contracts.population import table_order
        for tid in table_order(bundle):
            table = next(t for t in bundle.tables if t.id == tid)
            print("PILOT planning " + table.name, flush=True)
            result = planner.plan(bundle, tid)
            results.append(result)
            contracts_export(out, results, registry, bundle)
            report["executable_tables"] = sum(r.validation.executable for r in results)
            atomic_json(out / "pass_report.json", report)
            print("PILOT " + table.name + " -> " + result.validation.status, flush=True)
            if not result.validation.executable:
                break
        report["status"] = "blocked_contracts"
        if len(results) == 2 and all(r.validation.executable for r in results):
            all_scenario = scenario_settings("healthcare", full)
            tids = {t.id for t in bundle.tables}
            scenario = {"driving_relationships": {k: v for k, v in all_scenario["driving_relationships"].items() if k in tids},
                "memberships": {k: v for k, v in all_scenario["memberships"].items() if k in columns}}
            report["population"] = populate(bundle, results, registry, out / "population", row_counts={"Hospital": 4, "Department": 7},
                seed=args.seed, chunk_size=args.chunk_size, scenario=scenario, acceptance_spec=spec)
            report["total_rows"] = report["population"]["total_rows"]
            ledger = read(out / "population/private/scenario_acceptance.json")
            report["hard_semantic_checks"] = ledger["summary"]["scenario_semantic_status"]
            report["independent_checks"], rows = independent_pilot_checks(out, bundle, spec)
            report["status"] = "complete" if report["independent_checks"]["status"] == "passed" else "failed_independent_checks"
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        if hasattr(exc, "report"):
            atomic_json(out / "semantic_preflight.json", exc.report)
    contracts_export(out, results, registry, bundle)
    report.update(finished_utc=now(), elapsed_seconds=round(time.monotonic()-started, 3),
        executable_tables=sum(r.validation.executable for r in results),
        usage={"api_calls": sum(m.get("usage", {}).get("api_calls", 0) for r in results for m in r.provider_metadata),
            "input_tokens": sum(m.get("usage", {}).get("input_tokens", 0) for r in results for m in r.provider_metadata),
            "output_tokens": sum(m.get("usage", {}).get("output_tokens", 0) for r in results for m in r.provider_metadata)})
    atomic_json(out / "pass_report.json", report)
    pilot_review(out, report, bundle, results, registry, rows)
    print("PILOT_RESULT " + json.dumps({k: report.get(k) for k in ("status", "elapsed_seconds", "usage", "total_rows")}), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["pilot", "full"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=ROOT / "configs/pragya_qwen38_semantic.json")
    p.add_argument("--pilot-result", type=Path)
    args = p.parse_args()
    config = settings(args.profile)
    if args.stage == "pilot":
        return 0 if pilot_gate(run_pilot(args.out, config)) else 1
    if args.pilot_result is None or not pilot_gate(read(args.pilot_result)):
        raise ValueError("Full run requires a completed live pilot with independent checks")
    prepare(args.out, config)
    statuses = {}
    for key in SCENARIOS:
        run_pass(args.out, key, "reference", config)
        run_pass(args.out, key, "model", config)
        build_reports(args.out)
        statuses[key] = read(args.out / key / "model/pass_report.json")["status"]
        if statuses[key] == "complete":
            checked = inspect(key, args.out / key / "model", decode(InputBundle, read(args.out / key / "input.json")))
            if checked["status"] != "passed":
                statuses[key] = "failed_independent_checks"
        atomic_json(args.out / "live_run_status.json", {"status": "finished" if len(statuses) == 3 else "running", "cases": statuses, "updated_utc": now()})
    return 0 if all(v == "complete" for v in statuses.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
