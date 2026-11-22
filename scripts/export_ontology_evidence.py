"""Inspect schema + complete ontology evidence without inference or population."""
import argparse
from dataclasses import asdict
import html
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts import Planner, Registry, adapt_schema, install_builtins
from contracts.registry import atomic_json
from contracts.semantic import semantic_context
from ontology.audit import audit
from ontology.loader import build_catalog, load_with_imports
from ontology.parser import build_ontology
from ontology.schema_builder import build_schemata


def export(source, out, catalog=None, format=None):
    out = Path(out)
    if out.exists():
        raise ValueError("Use a fresh evidence output directory; existing artifacts are preserved")
    graph, loaded = load_with_imports(source, catalog, format=format)
    parsed = build_ontology(graph)
    schema = build_schemata(parsed)
    bundle = adapt_schema(schema, graph, load_report=loaded, source_name=str(source))
    registry = Registry()
    install_builtins(registry)
    planner = Planner(registry, None, out / "unused", planning_mode="semantic")
    checked = audit(schema, len(parsed.concepts))
    evidence = bundle.ontology_evidence
    status = "blocked" if bundle.unresolved or loaded.unresolved or loaded.parse_errors or not checked.ok or not bundle.tables else "ready_for_semantic_planning"
    summary = {"status": status, "model_calls": 0, "population": "not_run", "tables": len(bundle.tables),
        "source": str(source), "coverage": evidence["coverage"], "schema_audit": asdict(checked),
        "unresolved_imports": loaded.unresolved, "parse_errors": loaded.parse_errors}
    contexts = {t.id: semantic_context(planner._payload(bundle, t)) for t in bundle.tables}
    summary["planner_input_coverage"] = [{"table_id": tid, "assertions": len(c["ontology_evidence"]["statements"]),
        "context_utf8_bytes": len(json.dumps(c, ensure_ascii=False).encode()), "truncated": False,
        "projection": c["ontology_evidence"]["projection"]} for tid, c in contexts.items()]
    out.mkdir(parents=True)
    schema.save(out / "schema.json")
    atomic_json(out / "input.json", bundle)
    atomic_json(out / "ontology_evidence.json", evidence)
    atomic_json(out / "ontology_evidence_audit.json", summary)
    atomic_json(out / "planner_contexts.json", contexts)
    def esc(value):
        return html.escape(str(value))
    def table(headers, rows):
        return "<table><tr>" + "".join("<th>" + esc(h) + "</th>" for h in headers) + "</tr>" + "".join(
            "<tr>" + "".join("<td>" + esc(v) + "</td>" for v in row) + "</tr>" for row in rows) + "</table>"
    body = "<h1>Ontology evidence and schema audit</h1><p>" + esc(status) + "; no model inference or population.</p>"
    body += table(["Source triples", "Preserved", "Lost", "Reasoning"], [[len(graph), len(evidence["statements"]), 0, "Asserted only; no full OWL reasoner"]])
    body += "<h2>Schema and entity contexts</h2>" + table(["Table", "Column", "Type", "Property", "Entity owner", "FK target", "Entity path"],
        [[t.name, c.name, c.dtype, c.property_iri, c.semantic_owner_iri, c.foreign_table or "", " / ".join(c.entity_path)] for t in bundle.tables for c in t.columns])
    body += "<h2>Correspondences: no automatic row join</h2>" + table(["Kind", "Terms", "Row identity", "Join label"],
        [[c["kind"], c.get("property_iris", c.get("term_iris")), c["row_identity"], c["join_label"]] for c in evidence["correspondences"]])
    body += "<h2>Construct preservation and interpretation</h2>" + table(["Construct", "Assertions", "Interpretation"],
        [[c["construct"], len(c["evidence_ids"]), ", ".join(c["interpretations"])] for c in evidence["constructs"]])
    body += "<h2>Blocking diagnostics</h2><pre>" + esc(json.dumps(bundle.unresolved + list(loaded.parse_errors.values()) + loaded.unresolved, indent=2)) + "</pre>"
    body += '<p><a href="ontology_evidence.json">Full evidence</a> | <a href="planner_contexts.json">Exact semantic contexts</a> | <a href="ontology_evidence_audit.json">Audit</a></p>'
    (out / "REPORT.html").write_text('<!doctype html><meta charset="utf-8"><title>Ontology evidence audit</title><style>body{font:15px system-ui;margin:2em}table{border-collapse:collapse;width:100%;margin-bottom:2em}td,th{border:1px solid #bbb;padding:.5em;text-align:left;overflow-wrap:anywhere}th{background:#edf2f7}pre{white-space:pre-wrap}</style>' + body, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imports", type=Path)
    parser.add_argument("--format")
    args = parser.parse_args()
    result = export(args.ontology, args.out, build_catalog(args.imports) if args.imports else None, args.format)
    print(json.dumps(result, indent=2))
    return 2 if result["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
