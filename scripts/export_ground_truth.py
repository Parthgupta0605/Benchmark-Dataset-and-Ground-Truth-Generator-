"""Export declared join pairs for an existing population; no generation or model calls."""
import argparse
import json
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.ground_truth import export_ground_truth
from contracts.models import InputBundle, Proposal, decode
from contracts.population import _ready_plans
from contracts.registry import Registry, atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="normalized input.json")
    parser.add_argument("--plans", type=Path, required=True,
        help="contracts.json, generated_contract.json, or planning_results.json")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--method-checks", help="trusted local module:dict of validators used by custom methods")
    parser.add_argument("--certified", action="store_true", help="unsupported; explicitly rejects certified publication")
    args = parser.parse_args()
    if args.certified:
        raise ValueError("Certified export is unavailable; the current exporter provides provisional declarations only")
    bundle = decode(InputBundle, json.loads(args.input.read_text(encoding="utf-8")))
    payload = json.loads(args.plans.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "proposals" in payload:
            entries = payload["proposals"]
        elif "tables" in payload:
            entries = [entry["proposal"] for entry in payload["tables"]]
        else:
            raise ValueError("Plan file must contain proposals or tables, or a planning-results list")
    else:
        entries = [entry["proposal"] for entry in payload]
    proposals = [decode(Proposal, entry) for entry in entries]
    registry = Registry(args.registry)
    if args.method_checks:
        module, name = args.method_checks.split(":", 1)
        registry.runtime_checks.update(getattr(importlib.import_module(module), name))
    # Same normalization/revalidation as population; no accepted definitions are changed.
    plans = _ready_plans(bundle, [SimpleNamespace(table_id=p.table_id, proposal=p) for p in proposals], registry)
    summary = export_ground_truth(bundle, plans.values(), registry, args.population)
    report_path = args.population / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["ground_truth"] = summary
    report["scenario_ground_truth"] = "declared_pairs_only"
    atomic_json(report_path, report)
    print("Exported " + str(summary["directed_pairs"]) + " directed declared pairs: " + str(args.population / summary["path"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
