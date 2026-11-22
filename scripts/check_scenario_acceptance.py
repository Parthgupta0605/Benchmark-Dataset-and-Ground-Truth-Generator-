"""Check explicit requirements against saved plans and rows; no inference or generation."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts.acceptance import check_population
from contracts.models import InputBundle, Proposal, decode
from contracts.registry import Registry, atomic_json


def check_saved(run, spec):
    run = Path(run)
    bundle = decode(InputBundle, json.loads((run.parent / "input.json").read_text(encoding="utf-8")))
    proposals = [decode(Proposal, r["proposal"]) for r in json.loads((run / "planning_results.json").read_text(encoding="utf-8")) if r.get("proposal")]
    return check_population(bundle, proposals, Registry(run / "registry.json"), run / "population", spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="scenario/reference or scenario/model directory")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new diagnostic record outside the sealed population")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to((args.run / "population").resolve()):
        raise ValueError("Choose a fresh evidence file outside the sealed population")
    record = check_saved(args.run, json.loads(args.spec.read_text(encoding="utf-8")))
    atomic_json(args.out, record)
    print(record["summary"]["scenario_semantic_status"] + "; benchmark uncertified")
    return 0 if record["summary"]["validation_eligibility"] == "eligible_for_performed_validations_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
