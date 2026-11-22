"""Offline, auditable extraction of saved HPC domain choices; no fresh inference.

Original full proposals stay unchanged and rejected. Reviewed adjustments are a
separate arm, never described as new Qwen output. Reuses the existing dry-run
preparation, reference generator, compiler, population and independent reporting.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.models import GenerationPolicy, InputBundle, Proposal, decode, to_json
from contracts.population import populate
from contracts.registry import atomic_json
from contracts.semantic import (COMPILER_VERSION, IR_VERSION, RenderingDecision,
    SemanticDecision, SemanticPlan, SourceRef)
from contracts.validator import validate
from examples.dry_runs.reporting import Document, inspect, pass_report
from examples.dry_runs.scenarios import SCENARIOS, scenario_settings
from scripts.run_three_scenario_dry_run import contracts_export, prepare, read, run_pass

DEFAULT_HISTORY = ROOT / "contract_runs/qwen38_hpc_20261116/runs/qwen38_grounded_full_20261116"


def extraction(history, key, bundle, *, reviewed_adjustment=False):
    """Explicit extraction fixture. Never tries to pass malformed raw JSON as IR."""
    original = read(history / key / "model/planning_results.json")
    registry = Registry(history / key / "model/registry.json")
    handles = {c.id: t.name + "." + c.name for t in bundle.tables for c in t.columns}
    cols = {c.id: c for t in bundle.tables for c in t.columns}
    spec = read(history / key / "acceptance_spec.json")
    laws, audit, attempted_methods = {}, [], []
    for table in bundle.tables:
        result = next(r for r in original if r["table_id"] == table.id)
        raw = result.get("proposal")
        if raw is None:
            raise ValueError("Saved table has no extractable proposal: " + table.name)
        attempted_methods.extend(raw.get("methods", []))
        definitions = {(d["id"], d["version"]): d for d in raw["definitions"]}
        decisions = []
        for binding in raw["bindings"]:
            c = cols[binding["column_id"]]
            if c.primary_key or c.foreign_table or c.entity_path:
                audit.append({"target": handles[c.id], "action": "structural_binding_or_inheritance_from_trusted_input",
                    "raw_binding": binding, "note": "No repeated canonical definition or low-level model wiring transferred"})
                continue
            ref = binding["contract"]
            d = definitions.get((ref["id"], ref["version"]))
            if d is None:
                from contracts.models import ContractRef
                accepted = registry.get(decode(ContractRef, ref))
                d = asdict(accepted) if accepted else None
            if d is None:
                raise ValueError("No saved candidate definition: " + handles[c.id])
            profile = d["generation"]
            params = {p: v["value"] for p, v in d["parameters"].items()}
            method = d["method"]["id"] if d.get("method") else None
            rationale = profile["domain_rationale"]["value"]
            kind, sources = "independent", []
            changes = []
            if method == "sample_conditional_date":
                kind = "dependent_date"
                rule = next(r for r in spec["requirements"] if r["column_id"] == c.id and r["kind"] == "date_after")
                sources = [SourceRef(handles[rule["parameters"]["source_column"]])]
                changes.append("Source semantic handle resolved using curated chronology requirement; malformed raw ports/scopes not transferred")
                if reviewed_adjustment and "max_days" in params:
                    removed = params.pop("max_days")
                    changes.append("REVIEWED SEMANTIC CHANGE: removed infeasible max_days=" + str(removed) + "; original extracted arm retains it")
            elif method == "lookup_map":
                kind, method = "mapping", "lookup_mapping"
                rule = next(r for r in spec["requirements"] if r["column_id"] == c.id and r["kind"] == "functional_mapping")
                sources = [SourceRef(handles[rule["parameters"]["source_column"]])]
                changes.append("Extracted saved mapping pairs into repository-reviewed lookup_mapping; proposed Python preserved but never executed")
            pattern = {k: v for k, v in profile["pattern"]["value"].items() if k not in ("kind", "format", "timezone", "precision", "granularity", "scale")}
            unit = d.get("canonical_unit")
            from contracts.unit_rules import unit_metadata
            if unit and unit_metadata(unit, c.dtype)["kind"] == "semantic_descriptor":
                changes.append("Kept legacy semantic descriptor in audit, not a physical unit: " + unit)
                unit = None
            constraints = {k: p["value"] for k, p in d["constraints"].items() if k != "unit"}
            decision = SemanticDecision(handles[c.id], kind, rationale, method_id=method,
                method_version=(d.get("method") or {}).get("version", "1"), parameters=params,
                sources=sources, constraints=constraints, pattern=pattern,
                null_rate=profile["nulls"]["value"]["rate"],
                unique=profile["duplicates"]["value"]["policy"] == "unique_per_entity", canonical_unit=unit)
            # This fixture transfers domain choices, not claims of ontology authority.
            decisions.append(decision)
            audit.append({"target": handles[c.id], "action": "auditable_domain_choice_extraction",
                "saved_definition_sha256": hashlib.sha256(to_json(d).encode()).hexdigest(),
                "saved_definition": d, "extracted_decision": asdict(decision), "adaptations": changes,
                "provenance_policy": "All inferred laws/weights remain model_hypothesis; source requirements are separate trusted inputs"})
        laws[table.id] = decisions
    return laws, audit, attempted_methods, original


def run_compiled(out, history, key, arm, args):
    folder = out / key / arm
    folder.mkdir()
    bundle = decode(InputBundle, read(out / key / "input.json"))
    spec = read(out / key / "acceptance_spec.json")
    decisions, audit, methods, original = extraction(history, key, bundle,
        reviewed_adjustment=arm == "reviewed_adjustment")
    atomic_json(folder / "extraction.json", {"label": "offline audited extraction fixture; not fresh model inference",
        "arm": arm, "original_planning_results_sha256": hashlib.sha256((history / key / "model/planning_results.json").read_bytes()).hexdigest(),
        "attributes": audit})
    atomic_json(folder / "attempted_model_methods.json", {"status": "historical proposals only; not auto-accepted or executed", "methods": methods})

    def response(request):
        table = next(t for t in bundle.tables if t.name == request.payload["table"])
        selected = deepcopy(decisions[table.id])
        for decision in selected:
            if decision.sources and decision.sources[0].attribute_ref.startswith("Student."):
                decision.sources[0].relation_ref = next(ref for ref, description in request.payload["relations"].items()
                    if description == "Enrollment.student_id")
        return to_json(SemanticPlan(selected))

    provider = FakeAdapter(response)
    registry = Registry(folder / "registry.json")
    install_builtins(registry)
    planner = Planner(registry, provider, folder, GenerationPolicy(repair_budget=0),
        planning_mode="semantic", acceptance_spec=spec)
    results = planner.plan_bundle(bundle)
    contracts_export(folder, results, registry, bundle)
    atomic_json(folder / "method_acceptance.json", [{"id": m.spec.id, "version": m.spec.version,
        "state": m.state, "implementation_hash": m.implementation_hash, "report": m.mechanical_report} for m in registry.data.methods])
    scenario = scenario_settings(key, bundle, reference=False)
    atomic_json(folder / "scenario.json", scenario)
    atomic_json(folder / "model.json", {"mode": "semantic", "model": "offline audited saved-Qwen extraction fixture", "fresh_inference": False})
    report = {"status": "blocked_contracts", "live_model_used": False, "population_model_calls": 0,
        "provenance": "Offline audited extraction of saved Qwen domain choices plus deterministic source requirements; NOT fresh Qwen output",
        "seed": args.seed, "chunk_size": args.chunk_size, "compiler_version": COMPILER_VERSION,
        "ir_version": IR_VERSION, "fresh_model_calls": 0}
    if all(r.validation.executable for r in results):
        try:
            report["population"] = populate(bundle, results, registry, folder / "population",
                row_counts=read(out / key / "row_counts.json"), seed=args.seed, chunk_size=args.chunk_size,
                scenario=scenario, acceptance_spec=spec)
            report["status"] = "complete"
        except ValueError as exc:
            report.update(status="blocked_population", error=str(exc))
            if hasattr(exc, "report"):
                atomic_json(folder / "semantic_preflight.json", exc.report)
    atomic_json(folder / "pass_report.json", report)
    _, independent, _ = pass_report(key, folder, bundle)
    ledger_path = folder / "population/private/scenario_acceptance.json"
    hard = read(ledger_path) if ledger_path.exists() else {}
    hard_status = hard.get("summary", {}).get("scenario_semantic_status", "not_performed")
    review = Document(key + ": semantic choices and compiler output (" + arm + ")")
    review.paragraph("Offline extraction fixture, not fresh inference. Model domain choices are separated from compiler-owned structure and source-enforced rules. Confidence/rationale are review aids, not empirical evidence.")
    review.table(["Column", "Domain law", "Domain parameters", "Semantic source", "Model rationale", "Explicit extraction adaptations"],
        [[r["target"], r["extracted_decision"]["kind"], r["extracted_decision"]["parameters"], r["extracted_decision"]["sources"], r["extracted_decision"]["rationale"], r["adaptations"]]
         for r in audit if "extracted_decision" in r])
    review.heading("Code-owned executable operations")
    names = {c.id: t.name + "." + c.name for t in bundle.tables for c in t.columns}
    review.table(["Target", "Operation", "Scope / phase", "Input bindings", "Output bindings", "FK input paths", "Source provenance"],
        [[", ".join(names[o] for o in op.outputs), op.kind, op.scope + " / " + op.phase,
          {names[c]: field for c, field in op.input_fields.items()} or [names[c] for c in op.inputs],
          {names[c]: field for c, field in op.output_fields.items()}, op.input_paths, asdict(op.evidence)]
         for r in results if r.proposal for op in r.proposal.dependencies])
    review.heading("Strict validation and independent verification")
    review.table(["Table", "Strict result", "Diagnostics"], [[next(t.name for t in bundle.tables if t.id == r.table_id), r.validation.status,
        [asdict(i) for i in r.validation.issues if i.severity != "warning"]] for r in results])
    review.paragraph("Materialized independent assertions: " + independent["status"] + "; hard requirement ledger: " + hard_status + "; empirical realism: not_verified; certification: uncertified.")
    review.link("Generated tables and all scenario checks", "DRY_RUN_REVIEW.html")
    review.save(folder, "DECISION_REVIEW")
    matrix = []
    for table in bundle.tables:
        before = next(r for r in original if r["table_id"] == table.id)
        after = next(r for r in results if r.table_id == table.id)
        matrix.append({"scenario": key, "arm": arm, "table": table.name,
            "raw_model_plan": before["validation"]["status"],
            "decision_source": "offline audited extraction" if arm == "extracted" else "offline extraction + explicit reviewed lag adjustment",
            "compilation": "compiled" if after.proposal else "blocked",
            "final_contract": after.validation.status,
            "issues": [asdict(i) for i in after.validation.issues if i.severity != "warning"],
            "population": "complete" if report["status"] == "complete" else "not_performed",
            "independent_assertions": independent["status"], "empirical_realism": "not_verified"})
        matrix[-1]["hard_semantic_checks"] = hard_status
    atomic_json(folder / "stage_matrix.json", matrix)
    return matrix, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=3)
    args = parser.parse_args()
    history, out = args.historical.resolve(), args.out.resolve()
    if out == history or out.is_relative_to(history) or history.is_relative_to(out):
        raise ValueError("Replay output must be separate from historical input")
    if not history.exists():
        raise ValueError("Saved HPC artifacts are required; no model fallback")
    before_hashes = {str(p.relative_to(history)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in history.rglob("*") if p.is_file()}
    prepare(out, args)
    rows, reports, raw_checks = [], {}, []
    for key in SCENARIOS:
        # Rerun deterministic reviewed references under current code, not copied outputs.
        run_pass(out, key, "reference", args)
        bundle = decode(InputBundle, read(history / key / "input.json"))
        registry = Registry(history / key / "model/registry.json")
        for saved in read(history / key / "model/planning_results.json"):
            raw = decode(Proposal, saved["proposal"]) if saved.get("proposal") else None
            checked = validate(raw, bundle, registry) if raw else None
            raw_checks.append({"scenario": key, "table": next(t.name for t in bundle.tables if t.id == saved["table_id"]),
                "original_status": saved["validation"]["status"], "current_raw_validation": asdict(checked) if checked else None})
        arm_rows, report = run_compiled(out, history, key, "extracted", args)
        rows.extend(arm_rows); reports[key] = report["status"]
        if key == "university":
            arm_rows, report = run_compiled(out, history, key, "reviewed_adjustment", args)
            rows.extend(arm_rows); reports[key + "_reviewed"] = report["status"]
        pass_report(key, out / key / "reference", decode(InputBundle, read(out / key / "input.json")))
    after_hashes = {str(p.relative_to(history)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in history.rglob("*") if p.is_file()}
    if before_hashes != after_hashes:
        raise ValueError("Historical artifacts changed")
    atomic_json(out / "raw_validation.json", raw_checks)
    atomic_json(out / "stage_matrix.json", rows)
    atomic_json(out / "verification.json", {"historical_files_unchanged": len(before_hashes),
        "fresh_model_calls": 0, "reports": reports, "compiler_source_sha256": hashlib.sha256((ROOT / "contracts/semantic.py").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "token_latency_comparison": "not_measured; no new inference"})
    doc = Document("Semantic planning/compiler: offline replay")
    doc.paragraph("No fresh model calls. These are auditable extraction fixtures, not acceptance of the old raw JSON or evidence of a repaired live Qwen run. Historical artifacts are unchanged. Ground truth remains uncertified; empirical realism and scoring are not tested.")
    doc.heading("Before/after stage matrix")
    doc.table(["Scenario", "Fixture arm", "Table", "Original full proposal", "Compilation", "Strict contract", "Population", "Independent checks", "Hard checks", "Empirical realism"],
        [[r[k] for k in ("scenario", "arm", "table", "raw_model_plan", "compilation", "final_contract", "population", "independent_assertions", "hard_semantic_checks", "empirical_realism")] for r in rows])
    doc.paragraph("University extracted decisions retain the saved 365-day cap and fail deterministic feasibility. The separately reviewed arm removes that synthetic cap, explicitly; it does not change the required chronology or 2024-2025 window. Industrial and healthcare compile saved domain choices with source-owned structure; source-required conversions/mapping are not new model inferences.")
    for key in SCENARIOS:
        doc.heading(SCENARIOS[key]["title"])
        for arm in (["reference", "extracted", "reviewed_adjustment"] if key == "university" else ["reference", "extracted"]):
            doc.link(arm + ": tables, laws, operations and independent checks", key + "/" + arm + "/DRY_RUN_REVIEW.html")
            if arm != "reference":
                doc.link(arm + ": readable domain decisions -> compiler operations -> strict validation", key + "/" + arm + "/DECISION_REVIEW.html")
                doc.link(arm + ": saved definition -> extracted domain decision and adaptations", key + "/" + arm + "/extraction.json")
    doc.heading("What was and was not demonstrated")
    doc.paragraph("Reference passes are regenerated separately. Valid extracted/adjusted decisions use the unchanged population scheduler, canonical-value inheritance, strict validation and independent source-requirement ledger. Unsupported custom methods stay pending; saved proposed code is preserved and never executed. No controlled before/after model token or latency result is claimed.")
    doc.link("Original raw proposals: current strict validation", "raw_validation.json")
    doc.link("Reproducibility and historical integrity", "verification.json")
    doc.save(out, "INDEX")
    print(json.dumps(reports, sort_keys=True), flush=True)
    return 0 if all(reports.get(k) == "complete" for k in ("industrial", "healthcare", "university_reviewed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
