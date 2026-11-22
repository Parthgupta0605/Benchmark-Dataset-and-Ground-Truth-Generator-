"""Convert an ontology into an audited schema and normalized planner input; no model calls."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.registry import atomic_json
from ontology.loader import build_catalog
from scripts.pipeline_options import check_output_directory, export_inputs
from scripts.run_pipeline import load_pipeline_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imports", type=Path, help="local ontology import catalog root")
    parser.add_argument("--format", help="RDF parser format, e.g. turtle or xml; inferred otherwise")
    args = parser.parse_args()
    check_output_directory(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        schema, bundle, audit, report = load_pipeline_inputs(
            args.ontology, build_catalog(args.imports) if args.imports else None, args.format)
        export_inputs(args.out, schema, bundle, audit, report)
        atomic_json(args.out / "schema_report.json", {"status": "complete", "ontology": str(args.ontology),
                    "tables": len(bundle.tables), "columns": sum(len(t.columns) for t in bundle.tables)})
        print(f"Schema and planner input: {args.out.resolve()}")
        return 0
    except Exception as exc:
        if getattr(exc, "bundle", None) is not None:
            atomic_json(args.out / "input_blocked.json", exc.bundle)
            atomic_json(args.out / "ontology_evidence.json", exc.bundle.ontology_evidence)
        if getattr(exc, "load_report", None) is not None:
            atomic_json(args.out / "ontology_load_report.json", exc.load_report)
        atomic_json(args.out / "schema_report.json", {"status": "failed", "error": str(exc)})
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
