"""Populate tables from accepted saved plans and a registry; never calls a model."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.models import GenerationPolicy, InputBundle, PlanResult, decode
from contracts.population import populate
from contracts.registry import Registry, atomic_json
from scripts.pipeline_options import check_output_directory, local_object, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="saved input.json")
    parser.add_argument("--plans", type=Path, required=True, help="saved planning_results.json")
    parser.add_argument("--registry", type=Path, required=True, help="saved registry.json containing accepted definitions")
    parser.add_argument("--out", type=Path, required=True, help="population output directory")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--row-counts", type=Path, help="JSON table name/ID -> row count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--acceptance-spec", type=Path)
    parser.add_argument("--method-checks", help="trusted local module:dict; needed again for custom checks")
    parser.add_argument("--assurance", choices=["off", "audit", "enforce"], default="off")
    parser.add_argument("--assurance-sample-rows", type=int, default=8)
    parser.add_argument("--policy", type=Path, help="assurance policy; defaults to policy.json beside plans, if present")
    args = parser.parse_args()
    check_output_directory(args.out)
    # Population publication replaces its directory. Never let it replace saved inputs.
    for path in (args.input, args.plans, args.registry, args.row_counts, args.scenario, args.acceptance_spec, args.policy):
        if path and path.resolve().is_relative_to(args.out.resolve()):
            parser.error("--out must not contain an input file; use a separate population directory")
    assurance = None
    try:
        if not args.registry.is_file():
            raise ValueError("Accepted registry file does not exist: " + str(args.registry))
        bundle = decode(InputBundle, read_json(args.input))
        results = [decode(PlanResult, item) for item in read_json(args.plans)]
        if not results or any(not r.validation.executable or r.proposal is None for r in results):
            raise ValueError("Population requires executable saved plans for all tables")
        registry = Registry(args.registry)
        if args.method_checks:
            registry.runtime_checks.update(local_object(args.method_checks))
        if args.assurance != "off":
            from contracts.assurance import AssuranceSession
            from contracts.population_plan import build_plan
            policy_path = args.policy or args.plans.parent / "policy.json"
            policy = decode(GenerationPolicy, read_json(policy_path)) if policy_path.exists() else GenerationPolicy()
            proposals = [r.proposal for r in results]
            bindings = {b.column_id: b for p in proposals for b in p.bindings}
            plan = build_plan(bundle, proposals, bindings)
            assurance = AssuranceSession(args.out.with_name(args.out.name + ".assurance"),
                mode=args.assurance, sample_rows=args.assurance_sample_rows)
            assurance.certify(bundle, results, registry, plan, policy)
        runner = assurance.populate if assurance is not None else populate
        report = runner(bundle, results, registry, args.out, row_count=args.rows,
            row_counts=read_json(args.row_counts), seed=args.seed, chunk_size=args.chunk_size,
            scenario=read_json(args.scenario), acceptance_spec=read_json(args.acceptance_spec))
        print(f"Complete: {report['total_rows']} rows; report: {args.out / 'report.json'}")
        return 0
    except Exception as exc:
        if assurance is not None:
            assurance.exception("saved_population", exc)
        # Keep earlier successful output intact if the new attempt fails.
        atomic_json(args.out.with_name(args.out.name + ".last_failure.json"), {"status": "failed", "error": str(exc)})
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
