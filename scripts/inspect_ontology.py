from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lakegen.core.naming import local_name
from lakegen.ontology.audit import audit
from lakegen.ontology.loader import build_catalog, load_with_imports
from lakegen.ontology.parser import build_ontology, parse_ontology
from lakegen.ontology.schema_builder import BuildConfig, build_schemata


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect an ontology and preview its LAKEGEN schema.")
    ap.add_argument("ontology")
    ap.add_argument("--format", default=None)
    ap.add_argument("--min-data-properties", type=int, default=2)
    ap.add_argument("--subclass", choices=["class_table","leaf_only","duplicate"], default="class_table")
    ap.add_argument("--merge", choices=["single","all","never"], default="single")
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--imports", metavar="ROOT",
                    help="follow owl:imports, resolving IRIs against ontology files under ROOT")
    ap.add_argument("--audit", action="store_true", help="print quality metrics and invariant checks")
    ap.add_argument("--quiet", action="store_true", help="suppress the per-table listing")
    ap.add_argument("--save", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    path = Path(args.ontology)
    if not path.exists():
        print(f"error: no such file: {path.resolve()}", file=sys.stderr)
        print(f"       looked relative to: {Path.cwd()}", file=sys.stderr)
        available = sorted(p.name for p in (REPO / "ontologies").glob("*.ttl"))
        if available:
            print(f"\nontologies bundled with the repo: {', '.join(available)}", file=sys.stderr)
            print(f"  python scripts/inspect_ontology.py ontologies/{available[0]}", file=sys.stderr)
        return 2
    if path.is_dir():
        print(f"error: {path} is a directory; pass a single ontology file", file=sys.stderr)
        return 2

    try:
        if args.imports:
            catalog = build_catalog(args.imports)
            graph, load_report = load_with_imports(path, catalog, format=args.format)
            print(f"import resolution  {load_report.summary()}")
            if args.verbose:
                for iri in load_report.unresolved[:20]:
                    print(f"  ! unresolved import: {iri}")
            onto = build_ontology(graph)
        else:
            onto = parse_ontology(path, args.format)
    except Exception as exc:
        print(f"error: could not parse {path}: {exc}", file=sys.stderr)
        print("       try passing the serialisation explicitly, e.g. --format xml", file=sys.stderr)
        return 2

    print(f"concepts           {len(onto.concepts)}")
    print(f"data properties    {len(onto.data_properties)}")
    print(f"object properties  {len(onto.object_properties)}")
    print(f"warnings           {len(onto.warnings)}")
    if args.verbose:
        for w in onto.warnings[:40]:
            print(f"  ! {w}")

    cfg = BuildConfig(
        min_data_properties=args.min_data_properties,
        subclass_strategy=args.subclass,
        merge_strategy=args.merge,
        promote_unmergeable=not args.no_promote,
    )
    schema = build_schemata(onto, cfg)

    print(f"\ntables             {len(schema)}")
    print(f"references         {len(schema.references)}")
    print(f"dropped concepts   {len(schema.dropped_concepts)}\n")

    if args.audit:
        print(audit(schema, len(onto.concepts)).report())
        print()

    for table in ([] if args.quiet else schema.tables.values()):
        print(f"  {table.name}")
        for col in table.columns:
            flags = []
            if col.is_primary_key:
                flags.append("PK")
            if col.foreign_key:
                flags.append(f"FK -> {col.foreign_key.table}.{col.foreign_key.column}")
            suffix = f"  [{', '.join(flags)}]" if flags else ""
            print(f"      {col.name:<28} {col.dtype:<16}{suffix}")
        print()

    if schema.dropped_concepts and args.verbose:
        print("dropped:", ", ".join(local_name(c) for c in schema.dropped_concepts))

    if args.save:
        schema.save(args.save)
        print(f"schema written to {args.save}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(0)
