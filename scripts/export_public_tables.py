"""Export checked CSV tables and physical metadata, excluding private labels/lineage."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.ground_truth import _file_hash
from contracts.publication import publish_directory
from contracts.registry import atomic_json


def export_public(population, out):
    population, out = Path(population).resolve(), Path(out).resolve()
    if population == out or population in out.parents or out in population.parents:
        raise ValueError("Public output must be separate from the population directory")
    if out.exists() and any(p.name not in {"tables", "metadata.json"} for p in out.iterdir()):
        raise ValueError("Public output contains unrelated files; choose a fresh output directory")
    report = json.loads((population / "report.json").read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError("Public export requires complete population")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".public-", dir=out.parent) as directory:
        stage = Path(directory)
        tables = []
        for table in report["tables"]:
            source = (population / table["path"]).resolve()
            if not source.is_relative_to(population / "tables") or _file_hash(source) != table["sha256"]:
                raise ValueError("Public CSV hash/path mismatch: " + table["name"])
            target = stage / "tables" / source.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
            tables.append({"name": table["name"], "path": "tables/" + source.name,
                "sha256": table["sha256"], "rows": table["rows"],
                "columns": [{"name": c["name"], "dtype": c["dtype"]} for c in table["columns"]]})
        atomic_json(stage / "metadata.json", {"tables": tables, "csv_null_marker": report["csv_null_marker"]})
        publish_directory(stage, out)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("Exported " + str(len(export_public(args.population, args.out))) + " public tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
