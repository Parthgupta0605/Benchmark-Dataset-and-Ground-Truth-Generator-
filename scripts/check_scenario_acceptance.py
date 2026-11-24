"""Check explicit requirements against saved plans and rows; no inference or generation."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts.acceptance import check_population
from contracts.models import InputBundle, Proposal, decode
from contracts.registry import Registry, atomic_json


def check_saved(run, spec, *, input_path=None, population=None):
    run = Path(run)
    if input_path is None:
        input_path = run / "input.json"
        if not input_path.is_file():
            input_path = run.parent / "input.json"  # Three-scenario reference/model layout.
    bundle = decode(InputBundle, json.loads(Path(input_path).read_text(encoding="utf-8")))
    proposals = [decode(Proposal, r["proposal"]) for r in json.loads((run / "planning_results.json").read_text(encoding="utf-8")) if r.get("proposal")]
    return check_population(bundle, proposals, Registry(run / "registry.json"), population or run / "population", spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="full run or planning directory containing planning_results.json and registry.json")
    parser.add_argument("--input", type=Path, help="normalized input.json, defaults to the run directory or dry-run scenario parent")
    parser.add_argument("--population", type=Path, help="saved population directory, defaults to --run/population")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new diagnostic record outside the sealed population")
    args = parser.parse_args()
    population = args.population or args.run / "population"
    if args.out.exists() or args.out.resolve().is_relative_to(population.resolve()):
        raise ValueError("Choose a fresh evidence file outside the sealed population")
    record = check_saved(args.run, json.loads(args.spec.read_text(encoding="utf-8")),
                         input_path=args.input, population=population)
    atomic_json(args.out, record)
    print(record["summary"]["scenario_semantic_status"] + "; benchmark uncertified")
    return 0 if record["summary"]["validation_eligibility"] == "eligible_for_performed_validations_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
