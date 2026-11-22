"""Run reviewed parent-scan contracts without a model or network connection."""
import argparse
import sys
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.population import populate
from contracts.population_config import PopulationScenario
from contracts.models import MembershipRule
from contracts.registry import atomic_json
from examples.contracts.population_scan import fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("contract_runs/parent_scan"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--accounts", type=int, default=12)
    parser.add_argument("--participating-accounts", type=int, default=8)
    parser.add_argument("--children-per-account", type=int, default=4)
    parser.add_argument("--measure-memory", action="store_true", help="record Python allocation peak; excludes SQLite/native allocations")
    parser.add_argument("--abbreviations", action="store_true", help="include declared cell-level full/abbreviated names")
    args = parser.parse_args()
    bundle, results, registry = fixture(include_names=args.abbreviations)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / "input.json", bundle)
    atomic_json(args.out / "contracts.json", {"authorship": "reviewed offline fixture", "contracts": [asdict(d) for d in registry.data.contracts],
        "proposals": [asdict(r.proposal) for r in results]})
    registry.path = args.out / "registry.json"
    registry.save()
    scenario = PopulationScenario(memberships={"transaction.account": MembershipRule(
        distinct_parents=args.participating_accounts, children_per_parent=args.children_per_account)})
    if args.measure_memory:
        tracemalloc.start()
    started = time.perf_counter()
    report = populate(bundle, results, registry, args.out / "population", row_counts={"Accounts": args.accounts},
        seed=args.seed, chunk_size=args.chunk_size, scenario=scenario)
    if args.measure_memory:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        atomic_json(args.out / "execution_measurements.json", {"python_traced_peak_bytes": peak,
            "seconds": time.perf_counter() - started, "rows": report["total_rows"],
            "scope": "population only; Python allocations, excluding SQLite/native memory and pre-existing schema/contracts"})
    print("Generated " + str(report["total_rows"]) + " rows. Inspect " + str(args.out / "population" / "report.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
