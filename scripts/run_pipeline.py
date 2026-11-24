"""Ontology -> schema -> live contract planning -> deterministic CSV population."""
import argparse
import importlib
import json
import sys
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts import Planner, Registry, adapt_schema, generator_catalog, install_builtins
from contracts.population import populate, table_order
from contracts.providers.ollama import OllamaAdapter
from contracts.providers.profile import apply_profile
from contracts.registry import atomic_json
from ontology.audit import audit
from ontology.loader import build_catalog, load_with_imports
from ontology.parser import build_ontology
from ontology.schema_builder import build_schemata
from scripts.pipeline_options import add_model_options, add_policy_options, generation_policy, export_contracts, planning_hints, model_transport


def load_pipeline_inputs(ontology, catalog=None, format=None):
    """One resolved graph and report for schema conversion and contract evidence."""
    graph, load_report = load_with_imports(ontology, catalog, format=format)
    parsed = build_ontology(graph)
    schema = build_schemata(parsed)
    bundle = adapt_schema(schema, graph, load_report=load_report, source_name=str(ontology))
    if load_report.parse_errors or load_report.unresolved:
        # Preserve incomplete-source evidence for inspection, never execution.
        bundle.unresolved.extend("Unresolved import: " + iri for iri in load_report.unresolved)
        bundle.unresolved.extend("Source parse error: " + path for path in load_report.parse_errors)
        bundle.unresolved = sorted(set(bundle.unresolved))
        bundle.ontology_evidence["coverage"]["blocking_diagnostics"] = bundle.unresolved
        bundle.ontology_evidence["coverage"]["source_graph_complete"] = False
        error = ValueError("Ontology imports/parsing must be resolved before schema conversion: " + load_report.summary())
        error.bundle, error.load_report = bundle, load_report
        raise error
    schema_audit = audit(schema, len(parsed.concepts))
    if not schema_audit.ok:
        raise ValueError("Schema audit failed: " + schema_audit.report())
    if bundle.tables and bundle.unresolved:
        from contracts.capabilities import SourceCapabilityError
        raise SourceCapabilityError(bundle)
    if not bundle.tables:
        raise ValueError("Unsupported/empty ontology/schema mapping: " + "; ".join(bundle.unresolved))
    return schema, bundle, schema_audit, load_report


def pipeline_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imports", type=Path)
    parser.add_argument("--format")
    add_model_options(parser)
    add_policy_options(parser)
    parser.add_argument("--shared-plan", type=Path, help="optional reviewed schema-level resource/relationship plan; use --mode shared")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--row-counts", type=Path, help="JSON mapping of table names/IDs to row counts")
    parser.add_argument("--population-hints", type=Path, help="extra global-planning hints, including explicit required_value_overlaps; row flags own population size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=256, help="bounded population batch size")
    parser.add_argument("--scenario", type=Path, help="population membership/overlap/variation settings JSON")
    parser.add_argument("--acceptance-spec", type=Path, help="explicit hard scenario requirements; deterministic preflight and materialized acceptance")
    parser.add_argument("--methods-from", type=Path, help="import accepted method implementations, without importing contracts")
    parser.add_argument("--method-checks", help="trusted local module:dict of runtime method validators")
    parser.add_argument("--enable-extensions", action="store_true", help="ask for missing generators and resume after independent acceptance")
    parser.add_argument("--extension-reviewer", help="trusted local module:factory returning a review callback; otherwise proposals remain pending")
    parser.add_argument("--assurance", choices=["off", "audit", "enforce"], default="off",
                        help="optional removable contract assurance sidecar (shared mode)")
    parser.add_argument("--assurance-sample-rows", type=int, default=8,
                        help="bounded assurance audit rows per table/operation; 0 disables output samples")
    return parser


def _run():
    args = apply_profile(pipeline_parser().parse_args(), sys.argv[1:])
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "ontology": str(args.ontology), "scenario_ground_truth": "not_certified",
        "planning_protocol": args.mode,
        "ontology_prompt_coverage": "legacy_per_column_projection" if args.mode == "compact" else "complete_resolved_graph"}
    assurance = None
    if args.assurance != "off":
        from contracts.assurance import AssuranceSession
        assurance = AssuranceSession(args.out / "assurance", mode=args.assurance, sample_rows=args.assurance_sample_rows)
        report["assurance_mode"] = args.assurance
    try:
        policy = generation_policy(args)
        atomic_json(args.out / "policy.json", policy)
        schema, bundle, schema_audit, load_report = load_pipeline_inputs(args.ontology, build_catalog(args.imports) if args.imports else None, args.format)
        atomic_json(args.out / "ontology_load_report.json", load_report)
        schema.save(args.out / "schema.json")
        atomic_json(args.out / "schema_audit.json", schema_audit)
        atomic_json(args.out / "input.json", bundle)
        atomic_json(args.out / "ontology_evidence.json", bundle.ontology_evidence)
        atomic_json(args.out / "ontology_evidence_audit.json", bundle.ontology_evidence["coverage"])
        registry = Registry(args.out / "registry.json")
        install_builtins(registry)
        if args.method_checks:
            module, name = args.method_checks.split(":", 1)
            registry.runtime_checks.update(getattr(importlib.import_module(module), name))
        if args.methods_from:
            for method in Registry(args.methods_from).data.methods:
                if method.state == "accepted":
                    registry.add_method(method.spec, "accepted", method.mechanical_report)
            registry.save()
        atomic_json(args.out / "generator_catalog.json", generator_catalog(registry))
        if args.provider:
            module, factory = args.provider.split(":", 1)
            provider = getattr(importlib.import_module(module), factory)()
            atomic_json(args.out / "model.json", {"provider_factory": args.provider,
                "evidence_transport": args.evidence_transport,
                "identity": "see per-request provider metadata in planning results"})
        else:
            provider = OllamaAdapter(args.model, args.base_url, num_ctx=args.num_ctx, max_tokens=args.max_tokens,
                timeout=args.timeout, seed=args.seed, mode="semantic" if args.mode == "shared" else args.mode, trace_dir=args.out / "model_calls",
                temperature=args.temperature, top_p=args.top_p, presence_penalty=args.presence_penalty, thinking=args.thinking,
                num_thread=args.num_thread)
            version = provider.api("/api/version") if not args.shared_plan else None
            inventory = provider.api("/api/tags")["models"] if not args.shared_plan else []
            selected = next((m for m in inventory if m["name"] == args.model or m.get("model") == args.model), None)
            if selected is None and not args.shared_plan:
                raise ValueError("Model is not installed. Run: ollama pull " + args.model)
            atomic_json(args.out / "model.json", {"ollama": version, "model": selected,
                "evidence_transport": args.evidence_transport,
                "supplied_shared_plan": bool(args.shared_plan),
                "mode": args.mode, "num_ctx": args.num_ctx, "max_tokens": args.max_tokens, "seed": args.seed,
                "temperature": args.temperature, "top_p": args.top_p, "presence_penalty": args.presence_penalty,
                "num_thread": args.num_thread,
                "thinking": args.thinking, "profile": str(args.profile) if args.profile else None})
        provider = model_transport(provider, args)
        from contracts.extension_workflow import ExtensionCoordinator
        reviewer = None
        if args.extension_reviewer:
            module, factory = args.extension_reviewer.split(":", 1)
            reviewer = getattr(importlib.import_module(module), factory)()
        coordinator = ExtensionCoordinator(provider, reviewer, repair_budget=policy.repair_budget) if args.enable_extensions else None
        counts = json.loads(args.row_counts.read_text(encoding="utf-8")) if args.row_counts else None
        planner = Planner(registry, provider, args.out, policy,
            planning_mode=args.mode if args.mode in ("semantic", "shared") else None,
            acceptance_spec=json.loads(args.acceptance_spec.read_text(encoding="utf-8")) if args.acceptance_spec else None,
            extension_coordinator=coordinator,
            shared_plan=json.loads(args.shared_plan.read_text(encoding="utf-8")) if args.shared_plan else None,
            population_hints=planning_hints(args))
        if assurance is not None:
            planner = assurance.wrap_planner(planner)
        results = []
        if args.mode == "shared" or args.shared_plan:
            from contracts.shared_runtime import shared_table_order
            order = shared_table_order(bundle, planner.plan_shared(bundle))
        else:
            order = table_order(bundle)
        for id in order:
            name = next(t.name for t in bundle.tables if t.id == id)
            print("Planning " + name + "...", flush=True)
            result = planner.plan(bundle, id)
            results.append(result)
            print(name + ": " + result.validation.status, flush=True)
            atomic_json(args.out / "planning_results.json", [asdict(r) for r in results])
            if not result.validation.executable:
                details = "; ".join(i.code + ": " + i.message for i in result.validation.issues)
                raise ValueError("Contract needs resolution: " + details)
        if planner.shared_plan is not None:
            planner.compile_dataset(bundle, results)
        refs = {(b.contract.id, b.contract.version) for r in results for b in r.proposal.bindings}
        export_contracts(args.out, bundle, results, registry, planner.shared_plan)
        report["planning"] = {"results": [asdict(r) for r in results], "canonical_definitions": len(refs),
            "live_model_requests": sum(r.provider_metadata[j].get("usage", {}).get("api_calls", 0) for r in results if not r.cache_hit for j in range(len(r.provider_metadata))) +
                sum(m.get("usage", {}).get("api_calls", 0) for m in planner.shared_provider_metadata),
            "shared_provider_metadata": planner.shared_provider_metadata,
            "cache_hits": sum(r.cache_hit for r in results)}
        if planner.shared_fallback is not None:
            report["planning"]["model_fallback"] = planner.shared_fallback
        counts = json.loads(args.row_counts.read_text(encoding="utf-8")) if args.row_counts else None
        scenario = json.loads(args.scenario.read_text(encoding="utf-8")) if args.scenario else None
        population_runner = assurance.populate if assurance is not None else populate
        population = population_runner(bundle, results, registry, args.out / "population", row_count=args.rows, row_counts=counts,
            seed=args.seed, chunk_size=args.chunk_size, scenario=scenario,
            acceptance_spec=json.loads(args.acceptance_spec.read_text(encoding="utf-8")) if args.acceptance_spec else None)
        report.update(status="complete", population=population, scenario_ground_truth=population["scenario_ground_truth"])
        print(f"Complete: {population['total_rows']} rows across {len(population['tables'])} tables", flush=True)
        print("Report: " + str(args.out / "pipeline_report.json"), flush=True)
        atomic_json(args.out / "pipeline_report.json", report)
        lines = ["# Local pipeline result", "", f"Ontology: `{args.ontology}`.", "",
            f"Completed {population['total_rows']} rows with seed {args.seed}.",
            f"New model API calls this execution: {report['planning']['live_model_requests']}; cached table plans: {report['planning']['cache_hits']}.",
            f"Active canonical contracts: {report['planning']['canonical_definitions']}.", "",
            "| Table | Rows | CSV |", "|---|---|---|"]
        for table in population["tables"]:
            lines.append(f"| {table['name']} | {table['rows']} | [CSV](population/{table['path']}) |")
        lines += ["", "PK/FK containment and per-value contract checks passed.", "",
            "- [Typed readable rows](population/rows.json)", "- [Contracts](generated_contract.json)",
            "- [Population checks and file hashes](population/report.json)", "- [Pipeline report](pipeline_report.json)",
            "- [Exact model and settings](model.json)", "",
            "Declared join pairs are saved privately in `population/private/ground_truth.json`; metrics and quality evaluation are not computed.", "",
            "Actual wire requests/responses are retained in `model_calls/`. Domain distributions are proposed synthetic priors.", ""]
        (args.out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
        return 0
    except Exception as exc:
        if assurance is not None:
            assurance.exception("pipeline", exc)
            report["assurance_review"] = "assurance/report.json"
        if getattr(exc, "bundle", None) is not None:
            atomic_json(args.out / "input_blocked.json", exc.bundle)
            if exc.bundle.ontology_evidence is not None:
                atomic_json(args.out / "ontology_evidence.json", exc.bundle.ontology_evidence)
                atomic_json(args.out / "ontology_evidence_audit.json", exc.bundle.ontology_evidence["coverage"])
            if getattr(exc, "load_report", None) is not None:
                atomic_json(args.out / "ontology_load_report.json", exc.load_report)
        if getattr(exc, "capability", None):
            from contracts.capabilities import persist_request
            inventory = {"attributes": {t.name + "." + c.name: {"dtype": c.dtype}
                for t in exc.bundle.tables for c in t.columns}, "evidence": {}, "relations": {},
                "source_diagnostics": exc.bundle.unresolved}
            report["capability_request"] = persist_request(args.out / "capabilities", exc.capability, inventory=inventory)
        if hasattr(exc, "report"):
            atomic_json(args.out / "semantic_preflight.json", exc.report)
            report["scenario_acceptance"] = exc.report
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        atomic_json(args.out / "pipeline_report.json", report)
        print(str(exc), file=sys.stderr)
        return 1


def main():
    """Stage the whole run so failures cannot mix old and new pipeline artifacts."""
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--out", type=Path)
    known, _ = selector.parse_known_args()
    if known.out is None:
        return _run()
    output = known.out.resolve()
    repository = Path(__file__).resolve().parents[1]
    if output == repository or output in repository.parents:
        raise ValueError("Pipeline output cannot replace the repository or an ancestor")
    output.parent.mkdir(parents=True, exist_ok=True)
    original_argv = sys.argv[:]
    with tempfile.TemporaryDirectory(prefix=".pipeline-", dir=output.parent) as directory:
        stage = Path(directory)
        for name in ("registry.json", "cache", "runs", "model_calls", "prompt_projection", "shared_planning"):
            source, target = output / name, stage / name
            if source.is_dir():
                shutil.copytree(source, target)
            elif source.is_file():
                shutil.copy2(source, target)
        if output.exists():
            owned = {"registry.json", "cache", "runs", "model_calls", "prompt_projection", "schema.json", "schema_audit.json", "ontology_load_report.json",
                     "input.json", "input_blocked.json", "ontology_evidence.json", "ontology_evidence_audit.json", "capabilities", "assurance", "model.json", "generator_catalog.json", "planning_results.json", "generated_contract.json", "population", "pipeline_report.json", "semantic_preflight.json", "RESULTS.md",
                     "policy.json", "generation_plan.json", "generation_plan_validation.json", "shared_plan.json", "shared_plan_provenance.json", "shared_intent.json", "vocabulary_preparation.json", "dataset_preflight.json", "shared_planning",
                     "semantic_review.json", "relationship_inventory.json", "pending_review.json", "generation_groups.json", "resource_catalog.json", "materialized_vocabularies.json"}
            for item in output.iterdir():
                if item.name not in owned:
                    if item.is_dir():
                        shutil.copytree(item, stage / item.name)
                    else:
                        shutil.copy2(item, stage / item.name)
        try:
            sys.argv = original_argv + ["--out", str(stage)]
            code = _run()
        finally:
            sys.argv = original_argv
        from contracts.publication import publish_directory
        if code == 0:
            publish_directory(stage, output)
            print("Published complete pipeline: " + str(output), flush=True)
        elif not output.exists() or not any(output.iterdir()):
            publish_directory(stage, output)
        else:
            failure = stage / "pipeline_report.json"
            if failure.exists() and (stage / "assurance").exists():
                failure_report = json.loads(failure.read_text(encoding="utf-8"))
                failure_report["assurance_review"] = output.name + ".last_failure/assurance/report.json"
                atomic_json(failure, failure_report)
            if failure.exists():
                shutil.copy2(failure, output.parent / (output.name + ".last_failure.json"))
            # Keep review requests even when an older successful output must be
            # preserved. The temporary failed run is about to be discarded.
            if (stage / "assurance").exists():
                shutil.copytree(stage / "assurance", output.parent / (output.name + ".last_failure") / "assurance", dirs_exist_ok=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
