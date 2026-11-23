"""Shared command-line options and artifact exports for pipeline stages."""
from dataclasses import asdict
import argparse
import importlib
import json
from pathlib import Path

from contracts import generator_catalog
from contracts.models import GenerationPolicy, decode
from contracts.providers.ollama import DEFAULT_MODEL
from contracts.registry import atomic_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def local_object(reference):
    module, name = reference.split(":", 1)
    return getattr(importlib.import_module(module), name)


def add_model_options(parser):
    parser.add_argument("--provider", help="trusted local module:factory; otherwise use Ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--profile", type=Path, help="model/runtime JSON; explicit flags override it")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--mode", choices=["compact", "full", "semantic", "shared"], default="compact",
                        help="shared enables dataset-wide vocabularies, relationships and column groups")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--num-thread", type=int)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--evidence-transport", choices=["lossless", "off"], default="lossless",
                        help="lossless compacts complete RDF evidence and repeated schema fragments; off sends the original request")


def add_policy_options(parser):
    parser.add_argument("--policy", type=Path, help="GenerationPolicy JSON")
    parser.add_argument("--repair-budget", type=int, help="explicitly authorize automatic model repairs (0..10); default 0, including with an older policy file")
    parser.add_argument("--max-resources", type=int, help="override policy shared-resource count limit")
    parser.add_argument("--max-resource-items", type=int, help="override policy bounded vocabulary item limit")


def generation_policy(args):
    policy = decode(GenerationPolicy, read_json(args.policy)) if args.policy else GenerationPolicy()
    # A historical policy file must not silently authorize new model calls.
    policy.repair_budget = 0
    for name in ("repair_budget", "max_resources", "max_resource_items"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(policy, name, value)
    return policy


def planning_hints(args):
    hints = read_json(args.population_hints) if args.population_hints else {}
    if not isinstance(hints, dict):
        raise ValueError("Population hints must be a JSON object")
    return {**hints, "default_rows": args.rows, "row_counts": read_json(args.row_counts) or {}}


def model_transport(provider, args):
    if args.evidence_transport == "off":
        return provider
    # A factory can implement a local decision function that consumes the
    # logical LLMRequest directly. Preserve that interface unless its returned
    # provider explicitly accepts the lossless wire representation.
    if getattr(args, "provider", None) and not getattr(provider, "supports_evidence_transport", False):
        return provider
    from contracts.providers.complete_evidence import CompleteEvidenceAdapter
    return CompleteEvidenceAdapter(provider, args.out / "prompt_projection")


def export_inputs(out, schema, bundle, schema_audit, load_report):
    schema.save(out / "schema.json")
    atomic_json(out / "input.json", bundle)
    atomic_json(out / "schema_audit.json", schema_audit)
    atomic_json(out / "ontology_load_report.json", load_report)
    atomic_json(out / "ontology_evidence.json", bundle.ontology_evidence)
    atomic_json(out / "ontology_evidence_audit.json", bundle.ontology_evidence["coverage"])


def export_contracts(out, bundle, results, registry, shared_plan):
    """Use the same readable contract format for full and planning-only runs."""
    atomic_json(out / "planning_results.json", [asdict(r) for r in results])
    refs = {(b.contract.id, b.contract.version) for r in results if r.proposal for b in r.proposal.bindings}
    atomic_json(out / "generated_contract.json", {
        "format_version": "0.2", "type_policy": generator_catalog(registry)["type_policy"],
        "semantic_review": read_json(out / "semantic_review.json") if (out / "semantic_review.json").exists() else None,
        "relationship_inventory": read_json(out / "relationship_inventory.json") if (out / "relationship_inventory.json").exists() else None,
        "shared_plan": asdict(shared_plan) if shared_plan else None,
        "shared_resources": [asdict(r) for r in registry.data.vocabularies],
        "canonical_contracts": [asdict(d) for d in registry.data.contracts if (d.id, d.version) in refs],
        "tables": [{"table_id": r.table_id, "name": next(t.name for t in bundle.tables if t.id == r.table_id),
                    "proposal": asdict(r.proposal) if r.proposal else None,
                    "validation": asdict(r.validation)} for r in results]})


def check_output_directory(out):
    repository = Path(__file__).resolve().parents[1]
    if out.is_symlink() or out.resolve() == repository or out.resolve() in repository.parents:
        raise ValueError("Choose a run output directory, not the repository, an ancestor, or a symlink")
