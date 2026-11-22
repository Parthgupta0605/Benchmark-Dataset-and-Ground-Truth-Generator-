"""Stage three tiny ontology -> contracts -> population inspection experiments.

Uses existing planner/population APIs. Live and reviewed registries are separate.
Run --stage prepare/reference/model/report separately to inspect checkpoints.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import Planner, Registry, install_builtins
from contracts.catalog import generator_catalog
from contracts.models import InputBundle, PlanResult, GenerationPolicy, decode
from contracts.population import populate, table_order
from contracts.providers.ollama import DEFAULT_MODEL, OllamaAdapter
from contracts.providers.profile import apply_profile
from contracts.registry import atomic_json
from examples.dry_runs.scenarios import (SCENARIOS, ontology_text, prepare_bundle,
    reference_contracts, scenario_settings, acceptance_specification)
from scripts.run_pipeline import load_pipeline_inputs


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hashes():
    paths = sorted(p for directory in ("contracts", "core", "ontology", "examples/dry_runs")
        for p in (ROOT / directory).rglob("*.py")) + [Path(__file__).resolve(), ROOT / "scripts/run_pipeline.py"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def prepare(out, args):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a fresh output directory; preparation preserves existing experiments")
    out.mkdir(parents=True, exist_ok=True)
    revision_result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        capture_output=True, check=False)
    deployment = read(ROOT / "source_snapshot.json") if (ROOT / "source_snapshot.json").exists() else {}
    revision = revision_result.stdout.strip() if revision_result.returncode == 0 else deployment.get("git_head", "unavailable")
    # HEAD alone is insufficient for this intentionally uncommitted working tree.
    atomic_json(out / "reproducibility.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": revision, "working_tree": "contains uncommitted work; actual source hashes recorded",
        "deployment": deployment,
        "seed": args.seed, "chunk_size": args.chunk_size, "invocation": sys.argv,
        "source_sha256": source_hashes(),
        "scope": "three inspection experiments, not a benchmark certification or discovery evaluation"})
    for key, spec in SCENARIOS.items():
        folder = out / key
        folder.mkdir()
        (folder / "source.ttl").write_text(ontology_text(key), encoding="utf-8")
        schema, raw, audit, loaded = load_pipeline_inputs(folder / "source.ttl")
        schema.save(folder / "schema.json")
        atomic_json(folder / "schema_audit.json", audit)
        atomic_json(folder / "ontology_load_report.json", loaded)
        atomic_json(folder / "raw_input.json", raw)
        bundle, changes = prepare_bundle(key, raw)
        atomic_json(folder / "input.json", bundle)
        atomic_json(folder / "upstream_changes.json", changes)
        atomic_json(folder / "scenario_spec.json", spec)
        atomic_json(folder / "acceptance_spec.json", acceptance_specification(key, bundle,
            {"source.ttl": folder / "source.ttl", "scenario_spec.json": folder / "scenario_spec.json"}))
        atomic_json(folder / "row_counts.json", {t: v[0] for t, v in spec["tables"].items()})
        for name in ("reference", "model"):
            (folder / name).mkdir()
            atomic_json(folder / name / "scenario.json", scenario_settings(key, bundle, reference=name == "reference"))
        actual = {t.name: len(t.columns) for t in bundle.tables}
        expected = {t: 1 + len(v[1]) + len(v[2]) for t, v in spec["tables"].items()}
        if actual != expected or schema.dropped_concepts or schema.unsupported_relationships:
            raise ValueError("Unexpected schema shape for " + key + ": " + str(actual))
        print(key + ": ontology/schema checkpoint ready: " + str(actual), flush=True)


def contracts_export(folder, results, registry, bundle):
    atomic_json(folder / "planning_results.json", [asdict(r) for r in results])
    refs = {b.contract.id for r in results if r.proposal for b in r.proposal.bindings}
    atomic_json(folder / "generated_contract.json", {"canonical_contracts": [asdict(d) for d in registry.data.contracts if d.id in refs],
        "tables": [{"name": next(t.name for t in bundle.tables if t.id == r.table_id), **asdict(r)} for r in results]})
    atomic_json(folder / "generator_catalog.json", generator_catalog(registry))


def run_pass(out, key, pass_name, args):
    folder = out / key / pass_name
    bundle = decode(InputBundle, read(out / key / "input.json"))
    counts = read(out / key / "row_counts.json")
    report_path = folder / "pass_report.json"
    if report_path.exists() and read(report_path).get("status") == "complete":
        print(key + "/" + pass_name + ": complete output retained (no new inference)", flush=True)
        return
    if report_path.exists():
        # Preserve every failed attempt report; raw model traces are append-only.
        attempts = folder / "attempt_history"
        attempts.mkdir(exist_ok=True)
        previous = read(report_path)
        atomic_json(attempts / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json"), previous)
    report = {"status": "running", "pass": pass_name, "live_model_used": pass_name == "model",
        "stage_invocation": sys.argv, "execution_source_sha256": source_hashes(),
        "seed": args.seed, "chunk_size": args.chunk_size, "population_model_calls": 0,
        "provenance": "live Qwen proposals plus explicit upstream scenario inputs" if pass_name == "model" else "reviewed assistant-authored reference; no model inference"}
    results = []
    registry = None
    try:
        if pass_name == "reference":
            results, registry, accepted = reference_contracts(key, bundle, folder / "registry.json")
            atomic_json(folder / "method_acceptance.json", accepted)
        else:
            registry = Registry(folder / "registry.json")
            install_builtins(registry)
            provider = OllamaAdapter(args.model, args.base_url, seed=args.seed, mode=getattr(args, "mode", "compact"),
                num_ctx=getattr(args, "num_ctx", 4096), max_tokens=getattr(args, "max_tokens", 1536),
                temperature=getattr(args, "temperature", 0), top_p=getattr(args, "top_p", None),
                presence_penalty=getattr(args, "presence_penalty", None), thinking=getattr(args, "thinking", False),
                timeout=args.timeout, trace_dir=folder / "model_calls", num_thread=getattr(args, "num_thread", None))
            models = provider.api("/api/tags")["models"]
            selected = next((m for m in models if m["name"] == args.model or m.get("model") == args.model), None)
            if not selected:
                raise ValueError("Requested local model is not installed")
            atomic_json(folder / "model.json", {"server": provider.api("/api/version"), "model": selected,
                "mode": provider.mode, "num_ctx": provider.num_ctx, "max_tokens": provider.max_tokens,
                "temperature": provider.temperature, "top_p": provider.top_p,
                "presence_penalty": provider.presence_penalty, "thinking": provider.thinking,
                "num_thread": provider.num_thread,
                "profile": str(getattr(args, "profile", None)), "seed": args.seed})
            planner = Planner(registry, provider, folder, GenerationPolicy(repair_budget=getattr(args, "repair_budget", 2)),
                acceptance_spec=read(out / key / "acceptance_spec.json") if (out / key / "acceptance_spec.json").exists() else None)
            for tid in table_order(bundle):
                name = next(t.name for t in bundle.tables if t.id == tid)
                print(key + "/model: planning " + name, flush=True)
                result = planner.plan(bundle, tid)
                results.append(result)
                contracts_export(folder, results, registry, bundle)
                print(key + "/model: " + name + " -> " + result.validation.status, flush=True)
        contracts_export(folder, results, registry, bundle)
        report["planning"] = {"tables": len(results), "executable": sum(r.validation.executable for r in results),
            "new_model_api_calls": sum(m.get("usage", {}).get("api_calls", 0) for r in results if not r.cache_hit for m in r.provider_metadata),
            "repair_rounds": sum(r.repairs for r in results), "cached_tables": sum(r.cache_hit for r in results)}
        if len(results) != len(bundle.tables) or not all(r.validation.executable for r in results):
            report["status"] = "blocked_contracts"
            report["error"] = "Model proposals need resolution; no reviewed contracts substituted and no population published."
        else:
            runtime_scenario = read(folder / "scenario.json")
            acceptance = read(out / key / "acceptance_spec.json") if (out / key / "acceptance_spec.json").exists() else None
            if acceptance:
                from contracts.required_variations import select_required_variations
                runtime_scenario, selections = select_required_variations(bundle, results, registry, runtime_scenario, acceptance)
                atomic_json(folder / "required_representation_selections.json", selections)
                atomic_json(folder / "runtime_scenario.json", runtime_scenario)
            report["population"] = populate(bundle, results, registry, folder / "population", row_counts=counts,
                seed=args.seed, chunk_size=args.chunk_size, scenario=runtime_scenario, acceptance_spec=acceptance)
            report["status"] = "complete"
    except Exception as exc:
        if hasattr(exc, "report"):
            atomic_json(folder / "semantic_preflight.json", exc.report)
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        if registry is not None and results:
            contracts_export(folder, results, registry, bundle)
        print(key + "/" + pass_name + ": " + str(exc), flush=True)
    atomic_json(report_path, report)
    print(key + "/" + pass_name + ": " + report["status"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=["prepare", "reference", "model", "report", "all"], default="all")
    parser.add_argument("--scenario", choices=list(SCENARIOS), action="append")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--profile", type=Path, help="explicit model/runtime profile; command flags override it")
    parser.add_argument("--mode", choices=["compact", "full", "semantic"], default="compact")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--num-thread", type=int)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--repair-budget", type=int, choices=range(0, 11), default=2)
    args = apply_profile(parser.parse_args(), sys.argv[1:])
    out = args.out.resolve()
    if args.stage in ("prepare", "all"):
        prepare(out, args)
    elif not (out / "reproducibility.json").is_file():
        raise ValueError("Prepare a fresh dry-run directory first")
    original = read(out / "reproducibility.json")
    if (args.seed, args.chunk_size) != (original["seed"], original["chunk_size"]):
        raise ValueError("Stages must use the seed/chunk size recorded at preparation")
    keys = args.scenario or list(SCENARIOS)
    if args.stage in ("reference", "model", "all"):
        for pass_name in (["reference", "model"] if args.stage == "all" else [args.stage]):
            for key in keys:
                run_pass(out, key, pass_name, args)
                if (ROOT / "examples/dry_runs/reporting.py").exists():
                    from examples.dry_runs.reporting import build_reports
                    build_reports(out)
    if args.stage in ("report", "all"):
        from examples.dry_runs.reporting import build_reports
        build_reports(out)
    if args.stage in ("reference", "model", "all"):
        passes = ["reference", "model"] if args.stage == "all" else [args.stage]
        if any(read(out / key / name / "pass_report.json")["status"] != "complete" for key in keys for name in passes):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
