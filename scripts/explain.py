from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lakegen.ontology.explain import explain_column, explain_concepts, neighbourhood
from lakegen.ontology.loader import build_catalog, load_with_imports
from lakegen.ontology.parser import build_ontology, parse_ontology
from lakegen.ontology.schema_builder import BuildConfig, build_schemata


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Trace why each concept became a table, was merged, or was dropped."
    )
    ap.add_argument("ontology")
    ap.add_argument("--format", default=None)
    ap.add_argument("--imports", metavar="ROOT")
    ap.add_argument("--concept", help="show the object-property neighbourhood of one concept")
    ap.add_argument("--column", metavar="TABLE.COLUMN", help="show where one column came from")
    ap.add_argument("--outcome", choices=["table", "merged", "dropped", "promoted"])
    ap.add_argument("--min-data-properties", type=int, default=2)
    ap.add_argument("--subclass", choices=["class_table","leaf_only","duplicate"], default="class_table")
    ap.add_argument("--merge", choices=["single","all","never"], default="single")
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    path = Path(args.ontology)
    if not path.exists():
        print(f"error: no such file: {path.resolve()}", file=sys.stderr)
        return 2

    if args.imports:
        graph, report = load_with_imports(path, build_catalog(args.imports), format=args.format)
        print(f"# {report.summary()}\n")
        onto = build_ontology(graph)
    else:
        onto = parse_ontology(path, args.format)

    cfg = BuildConfig(
        min_data_properties=args.min_data_properties,
        subclass_strategy=args.subclass,
        merge_strategy=args.merge,
        promote_unmergeable=not args.no_promote,
    )
    schema = build_schemata(onto, cfg)

    if args.column:
        if "." not in args.column:
            print("error: use TABLE.COLUMN", file=sys.stderr)
            return 2
        table, column = args.column.rsplit(".", 1)
        if table not in schema.tables:
            print(f"error: no table {table!r}. tables: {', '.join(sorted(schema.tables))}",
                  file=sys.stderr)
            return 2
        print(explain_column(schema, onto, table, column))
        return 0

    decisions = explain_concepts(onto, cfg)

    if args.concept:
        hits = [d for d in decisions if args.concept.lower() in d.label.lower()]
        if not hits:
            print(f"error: no concept matching {args.concept!r}", file=sys.stderr)
            return 2
        for d in hits:
            print(f"concept          {d.label}")
            print(f"  iri            {d.iri}")
            print(f"  outcome        {d.outcome}  -> table {d.table}")
            print(f"  reason         {d.reason}")
            print(f"  data props     {', '.join(d.data_properties) or '(none)'}")
            if d.inherited_from:
                for prop, src in d.inherited_from.items():
                    print(f"    inherited    {prop}  <- {src}")
            print(f"  candidate hosts {', '.join(d.candidate_hosts) or '(none)'}")
            print("  object property neighbourhood:")
            print(neighbourhood(onto, d.iri))
            print()
        return 0

    wanted = args.outcome
    shown = 0
    counts: dict[str, int] = {}
    for d in decisions:
        counts[d.outcome] = counts.get(d.outcome, 0) + 1
    print("outcome counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + "\n")

    for d in decisions:
        if wanted and wanted not in d.outcome:
            continue
        if args.limit and shown >= args.limit:
            print(f"... ({len([x for x in decisions if not wanted or wanted in x.outcome]) - shown} more)")
            break
        shown += 1
        print(f"{d.label}")
        print(f"   {d.outcome:<18} {d.reason}")
        if d.data_properties:
            print(f"   props            {', '.join(d.data_properties)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        import os
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(0)
