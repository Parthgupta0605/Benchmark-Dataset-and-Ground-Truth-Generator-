from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lakegen.core.naming import local_name
from lakegen.ontology.parser import parse_ontology
from lakegen.ontology.schema_builder import BuildConfig, build_schemata


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect an ontology and preview its LAKEGEN schema.")
    ap.add_argument("ontology")
    ap.add_argument("--format", default=None)
    ap.add_argument("--min-data-properties", type=int, default=2)
    ap.add_argument("--no-inherit", action="store_true")
    ap.add_argument("--save", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    onto = parse_ontology(args.ontology, args.format)
    print(f"concepts           {len(onto.concepts)}")
    print(f"data properties    {len(onto.data_properties)}")
    print(f"object properties  {len(onto.object_properties)}")
    print(f"warnings           {len(onto.warnings)}")
    if args.verbose:
        for w in onto.warnings[:40]:
            print(f"  ! {w}")

    cfg = BuildConfig(
        min_data_properties=args.min_data_properties,
        inherit_properties=not args.no_inherit,
    )
    schema = build_schemata(onto, cfg)

    print(f"\ntables             {len(schema)}")
    print(f"references         {len(schema.references)}")
    print(f"dropped concepts   {len(schema.dropped_concepts)}\n")

    for table in schema.tables.values():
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
