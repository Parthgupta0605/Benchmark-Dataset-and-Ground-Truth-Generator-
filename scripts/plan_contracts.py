"""Plan contracts from a normalized bundle or existing SchemaSet JSON + OWL."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts import ColumnMapping, FakeAdapter, Planner, Registry, adapt_schema, generator_catalog, install_builtins
from contracts.demo import demo_bundle, reviewed_response
from contracts.models import InputBundle, decode
from contracts.registry import atomic_json
from core.model import SchemaSet
from ontology.loader import build_catalog
from contracts.providers.ollama import OllamaAdapter
from contracts.providers.profile import apply_profile
from scripts.pipeline_options import (add_model_options, add_policy_options, check_output_directory,
    export_contracts, generation_policy, local_object, read_json, planning_hints, model_transport)


def _run():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="reviewed offline example; no model calls")
    inputs.add_argument("--bundle", type=Path, help="normalized InputBundle JSON")
    inputs.add_argument("--schema", type=Path, help="existing SchemaSet JSON")
    parser.add_argument("--ontology", type=Path)
    parser.add_argument("--imports", type=Path)
    parser.add_argument("--format")
    parser.add_argument("--mappings", type=Path, help="JSON list of table/column/owner_iri/relationship_path/context mappings")
    add_model_options(parser)
    add_policy_options(parser)
    parser.add_argument("--acceptance-spec", type=Path, help="trusted machine-checkable hard requirements")
    parser.add_argument("--planning-mode", choices=["legacy", "semantic", "shared"], help="provider-independent response protocol; shared first plans whole-schema resources and relationships")
    parser.add_argument("--shared-plan", type=Path, help="reviewed schema-level resource/relationship plan JSON")
    parser.add_argument("--assurance", choices=["off", "audit", "enforce"], default="off",
                        help="optional removable construction assurance sidecar (shared mode)")
    parser.add_argument("--out", type=Path, default=Path("contract_runs/plan"))
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--normalize-only", action="store_true")
    parser.add_argument("--rows", type=int, default=10, help="expected population size per table (planning hint)")
    parser.add_argument("--row-counts", type=Path, help="JSON table name/ID -> expected row count")
    parser.add_argument("--population-hints", type=Path, help="extra global-planning hints; explicit row flags own population size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods-from", type=Path, help="import accepted methods from another registry")
    parser.add_argument("--method-checks", help="trusted local module:dict of method validators")
    parser.add_argument("--enable-extensions", action="store_true")
    parser.add_argument("--extension-reviewer", help="trusted local module:factory returning a review callback")
    args = apply_profile(parser.parse_args(), sys.argv[1:])
    check_output_directory(args.out)
    if args.demo:
        if args.provider:
            parser.error("--demo uses a fake provider; use --bundle to evaluate a live provider")
        bundle = demo_bundle()
    elif args.bundle:
        bundle = decode(InputBundle, json.loads(args.bundle.read_text(encoding="utf-8")))
    else:
        if not args.ontology:
            parser.error("--schema requires --ontology")
        mappings = {}
        if args.mappings:
            for record in json.loads(args.mappings.read_text(encoding="utf-8")):
                item = dict(record)
                key = item.pop("table"), item.pop("column")
                mappings[key] = decode(ColumnMapping, item)
        bundle = adapt_schema(SchemaSet.load(args.schema), args.ontology,
            build_catalog(args.imports) if args.imports else None, mappings, args.format)
    atomic_json(args.out / "input.json", bundle)
    if args.normalize_only:
        print(f"Normalized input: {args.out / 'input.json'}; unresolved: {len(bundle.unresolved)}")
        return 0
    if args.demo:
        provider = FakeAdapter(reviewed_response)
    elif args.provider:
        provider = local_object(args.provider)()
    else:
        provider = OllamaAdapter(args.model, args.base_url, num_ctx=args.num_ctx, max_tokens=args.max_tokens,
            timeout=args.timeout, seed=args.seed, mode="semantic" if args.mode == "shared" else args.mode,
            trace_dir=args.out / "model_calls", temperature=args.temperature, top_p=args.top_p,
            presence_penalty=args.presence_penalty, thinking=args.thinking, num_thread=args.num_thread)
    provider = model_transport(provider, args)
    policy = generation_policy(args)
    atomic_json(args.out / "policy.json", policy)
    atomic_json(args.out / "model.json", {"provider_factory": args.provider, "offline_demo": args.demo,
        "evidence_transport": args.evidence_transport,
        "model": args.model if not args.demo and not args.provider else None,
        "base_url": args.base_url if not args.demo and not args.provider else None,
        "mode": args.mode, "num_ctx": args.num_ctx, "max_tokens": args.max_tokens,
        "temperature": args.temperature, "top_p": args.top_p, "presence_penalty": args.presence_penalty,
        "thinking": args.thinking, "num_thread": args.num_thread, "timeout": args.timeout, "seed": args.seed,
        "profile": str(args.profile) if args.profile else None})
    registry = Registry(args.registry or args.out / "registry.json")
    install_builtins(registry)
    if args.method_checks:
        registry.runtime_checks.update(local_object(args.method_checks))
    if args.methods_from:
        for method in Registry(args.methods_from).data.methods:
            if method.state == "accepted":
                registry.add_method(method.spec, "accepted", method.mechanical_report)
        registry.save()
    atomic_json(args.out / "generator_catalog.json", generator_catalog(registry))
    coordinator = None
    if args.enable_extensions:
        from contracts.extension_workflow import ExtensionCoordinator
        coordinator = ExtensionCoordinator(provider, local_object(args.extension_reviewer)() if args.extension_reviewer else None,
                                           repair_budget=policy.repair_budget)
    planner = Planner(registry, provider, args.out, policy,
        planning_mode=args.planning_mode or (args.mode if args.mode in ("semantic", "shared") else None),
        extension_coordinator=coordinator,
        population_hints=planning_hints(args),
        shared_plan=json.loads(args.shared_plan.read_text(encoding="utf-8")) if args.shared_plan else None,
        acceptance_spec=json.loads(args.acceptance_spec.read_text(encoding="utf-8")) if args.acceptance_spec else None)
    if args.assurance != "off":
        from contracts.assurance import AssuranceSession
        planner = AssuranceSession(args.out / "assurance", mode=args.assurance).wrap_planner(planner)
    results = planner.plan_bundle(bundle)
    export_contracts(args.out, bundle, results, registry, planner.shared_plan)
    # Snapshot even when the writable registry lives outside the run directory.
    atomic_json(args.out / "registry.json", registry.data)
    atomic_json(args.out / "report.json", {"results": [asdict(r) for r in results],
        "reused_definitions": sum(len(r.proposal.reused) for r in results if r.proposal),
        "new_definitions": sum(len(r.proposal.definitions) for r in results if r.proposal),
        "pending_methods": sum(len(r.proposal.methods) for r in results if r.proposal),
        "model_calls": sum(len(r.provider_metadata) for r in results if not r.cache_hit) + len(planner.shared_provider_metadata),
        "status": "ready" if all(r.validation.executable for r in results) else "needs_resolution",
        "scenario_ground_truth": "not_certified", "bulk_population": "not_run"})
    for result in results:
        print(f"{result.table_id}: {result.validation.status}; repairs={result.repairs}; cached={result.cache_hit}")
    print(f"Artifacts: {args.out.resolve()}")
    return 0 if all(r.validation.executable for r in results) else 1


def main():
    try:
        return _run()
    except Exception as exc:
        selector = argparse.ArgumentParser(add_help=False)
        selector.add_argument("--out", type=Path, default=Path("contract_runs/plan"))
        args, _ = selector.parse_known_args()
        check_output_directory(args.out)
        atomic_json(args.out / "report.json", {"status": "failed", "error": str(exc)})
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
