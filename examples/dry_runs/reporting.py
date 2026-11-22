"""Human-readable, private dry-run inspection reports and independent checks.

No scoring, no discovery algorithm and no new positive/negative label inference.
Join counts use materialized CSV values; semantic expectations come from the brief.
"""
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import html
import json
from pathlib import Path
import sqlite3
import sys

from contracts.models import InputBundle, decode
from contracts.registry import atomic_json
from examples.dry_runs.scenarios import (CITY_CODES, DEPARTMENT_CODES, SCENARIOS)


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def short(value):
    if value is None:
        return "NULL"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


class Document:
    def __init__(self, title):
        self.md = ["# " + title, ""]
        self.body = ["<header><span class='tag'>PRIVATE RESEARCH INSPECTION</span><h1>" + html.escape(title) + "</h1></header>"]

    def heading(self, title):
        self.md += ["## " + title, ""]
        self.body.append("<h2>" + html.escape(title) + "</h2>")

    def details_start(self, title):
        self.md += ["### " + title, ""]
        self.body.append("<details><summary>" + html.escape(title) + "</summary>")

    def details_end(self):
        self.body.append("</details>")

    def paragraph(self, value):
        self.md += [str(value), ""]
        self.body.append("<p>" + html.escape(str(value)) + "</p>")

    def link(self, label, path):
        self.md += ["[" + label + "](" + path + ")", ""]
        self.body.append('<p><a href="' + html.escape(path, quote=True) + '">' + html.escape(label) + "</a></p>")

    def table(self, headers, rows):
        rows = [[short(v) for v in row] for row in rows]
        def cell(v):
            return v.replace("|", "\\|").replace("\n", "<br>")
        self.md += ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        self.md += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
        self.md += [""]
        self.body.append("<div class='scroll'><table><thead><tr>" + "".join("<th>" + html.escape(h) + "</th>" for h in headers) + "</tr></thead><tbody>" +
            "".join("<tr>" + "".join("<td>" + html.escape(v) + "</td>" for v in row) + "</tr>" for row in rows) + "</tbody></table></div>")

    def graph(self, bundle):
        names = {t.id: t.name for t in bundle.tables}
        self.md += ["```mermaid", "flowchart LR"]
        for t in bundle.tables:
            for c in t.columns:
                if c.foreign_table:
                    self.md.append(f'  {names[c.foreign_table]} -->|"{c.name}"| {t.name}')
        self.md += ["```", ""]
        # Exported SVG needs no network or Mermaid runtime.
        tables = bundle.tables
        positions = {t.id: (30 + (i % 2) * 460, 35 + (i // 2) * 160) for i, t in enumerate(tables)}
        svg = ['<svg viewBox="0 0 930 360" role="img" aria-label="Parent to child dependency diagram"><defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#64748b"/></marker></defs>']
        for t in tables:
            for c in t.columns:
                if not c.foreign_table:
                    continue
                x, y = positions[c.foreign_table]
                a, b = positions[t.id]
                dx, dy = a - x, b - y
                edge = min(145 / abs(dx) if dx else float("inf"), 45 / abs(dy) if dy else float("inf"))
                sx, sy = x + 145 + dx * edge, y + 45 + dy * edge
                tx, ty = a + 145 - dx * edge, b + 45 - dy * edge
                svg.append(f'<path d="M{sx},{sy} L{tx},{ty}" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>')
                svg.append(f'<text x="{(sx+tx)/2+8}" y="{(sy+ty)/2-10}" font-size="12" fill="#475569">{html.escape(c.name)}</text>')
        for t in tables:
            x, y = positions[t.id]
            svg.append(f'<rect x="{x}" y="{y}" width="290" height="90" rx="10" fill="#eff6ff" stroke="#2563eb"/><text x="{x+16}" y="{y+30}" fill="#172554" font-size="18">{html.escape(t.name)}</text><text x="{x+16}" y="{y+57}" fill="#475569" font-size="13">{len(t.columns)} columns</text>')
        self.body.append("<figure>" + "".join(svg) + "</svg><figcaption>Arrows show parent availability → child; edge labels name the child FK.</figcaption></figure>")

    def save(self, folder, stem="DRY_RUN_REVIEW"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (stem + ".md")).write_text("\n".join(self.md), encoding="utf-8")
        css = """*{box-sizing:border-box}body{margin:0;background:#f1f5f9;color:#172033;font:15px/1.55 system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:30px}header{padding:28px;background:#172554;color:white;border-radius:14px}h1{margin:12px 0;font-size:30px}h2{margin:38px 0 12px;border-bottom:2px solid #cbd5e1;padding-bottom:8px}h3{margin-top:28px}.tag{font-size:11px;letter-spacing:2px;color:#93c5fd}p{max-width:1150px}.scroll{overflow:auto;background:white;border:1px solid #cbd5e1;border-radius:8px;margin:12px 0 22px}table{border-collapse:collapse;width:100%;font-size:13px}th{background:#e2e8f0;text-align:left;position:sticky;top:0}th,td{padding:10px 12px;border-bottom:1px solid #e2e8f0;vertical-align:top;min-width:85px;max-width:520px;overflow-wrap:anywhere}tbody tr:nth-child(even){background:#f8fafc}tbody tr:hover{background:#e0f2fe}a{color:#1d4ed8}svg{width:100%;max-height:370px}figure{background:white;border-radius:10px;padding:15px;margin:20px 0}figcaption{color:#475569;font-size:13px}summary{cursor:pointer;font-weight:600;padding:12px;background:#e2e8f0;border-radius:6px}details{margin:14px 0}@media print{body{background:white}main{padding:0}.scroll{overflow:visible}header{background:#e2e8f0;color:#172554}h2{break-after:avoid}tr{break-inside:avoid}}"""
        (folder / (stem + ".html")).write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' +
            html.escape(self.md[0][2:]) + '</title><style>' + css + '</style><main>' + "\n".join(self.body) + "</main></html>", encoding="utf-8")


def load_rows(folder, bundle):
    report = read(folder / "population/report.json")
    if not report:
        return {}, {}
    tables = {t.id: t for t in bundle.tables}
    rows = {}
    for item in report["tables"]:
        table = tables[item["table_id"]]
        with (folder / "population" / item["path"]).open(newline="", encoding="utf-8") as handle:
            values = list(csv.DictReader(handle))
        for row in values:
            for c in table.columns:
                value = row[c.name]
                row[c.name] = None if value == "\\N" else int(value) if c.dtype == "integer" else value == "true" if c.dtype == "boolean" else value
        rows[table.name] = values
    # Open read-only: inspection must not modify the sealed canonical DB.
    db = sqlite3.connect((folder / "population/private/canonical.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    private = {}
    try:
        for t in bundle.tables:
            names = {c.id: c.name for c in t.columns}
            private[t.name] = [{"ordinal": n, "canonical": {names[k]: v for k, v in json.loads(c).items()},
                "parents": json.loads(p), "representations": {names[k]: v for k, v in json.loads(r).items()}}
                for n, c, p, r in db.execute("SELECT ordinal,canonical,parents,representations FROM rows WHERE tab=? ORDER BY ordinal", (t.id,))]
    finally:
        db.close()
    return rows, private


def join_statistics(left, right, left_column, right_column, left_normalize=lambda v: v, right_normalize=lambda v: v):
    """Independent tiny-data nested-loop equality check, excluding SQL nulls."""
    a = [None if r[left_column] is None else left_normalize(r[left_column]) for r in left]
    b = [None if r[right_column] is None else right_normalize(r[right_column]) for r in right]
    fan_a = [sum(x is not None and y is not None and x == y for y in b) for x in a]
    fan_b = [sum(x is not None and y is not None and x == y for x in a) for y in b]
    raw_overlap = set(r[left_column] for r in left if r[left_column] is not None) & set(r[right_column] for r in right if r[right_column] is not None)
    normalized_overlap = (set(a) - {None}) & (set(b) - {None})
    return {"join_rows": sum(fan_a), "distinct_raw_overlap": len(raw_overlap), "distinct_normalized_overlap": len(normalized_overlap),
        "left_rows": len(a), "right_rows": len(b), "left_covered": sum(v > 0 for v in fan_a), "right_covered": sum(v > 0 for v in fan_b),
        "left_fanout_range": [min(fan_a, default=0), max(fan_a, default=0)], "right_fanout_range": [min(fan_b, default=0), max(fan_b, default=0)],
        "left_fanout_mean": sum(fan_a) / len(a) if a else None, "right_fanout_mean": sum(fan_b) / len(b) if b else None}


def inspect(key, folder, bundle):
    rows, private = load_rows(folder, bundle)
    if not rows:
        return {"status": "not_performed", "reason": "No completed population", "checks": [], "joins": []}
    spec, checks, joins, comparisons = SCENARIOS[key], [], [], []
    tables = {t.name: t for t in bundle.tables}
    table_ids = {t.id: t for t in bundle.tables}
    manifest = read(folder / "population/manifest.json")
    plans = read(folder / "planning_results.json", [])
    def check(name, expected, observed, passed, stage, evidence="population/tables/*.csv"):
        checks.append({"check": name, "expected": expected, "observed": observed,
            "status": "passed" if passed else "failed", "likely_source_stage": stage, "evidence": evidence})
    def add_join(label, lt, lc, rt, rc, semantics, norm_a=lambda v: v, norm_b=lambda v: v):
        result = join_statistics(rows[lt], rows[rt], lc, rc, norm_a, norm_b)
        joins.append({"pair": label, "left": lt + "." + lc, "right": rt + "." + rc,
            "semantics": semantics, **result})
    for table in bundle.tables:
        data = rows[table.name]
        check(table.name + " row target", spec["tables"][table.name][0], len(data), len(data) == spec["tables"][table.name][0], "population")
        pk = next(c for c in table.columns if c.primary_key)
        keys = [r[pk.name] for r in data]
        check(table.name + " PK", "nonnull and distinct", str(len(set(keys))) + " distinct / " + str(len(keys)) + " rows", None not in keys and len(set(keys)) == len(keys), "population")
        for c in table.columns:
            if c.dtype in ("date", "datetime"):
                from datetime import date, datetime
                bad = 0
                for r in data:
                    try:
                        date.fromisoformat(r[c.name]) if c.dtype == "date" else datetime.strptime(r[c.name], "%Y-%m-%dT%H:%M:%SZ")
                    except (ValueError, TypeError):
                        bad += 1
                check(table.name + "." + c.name + " calendar format", "zero invalid values", bad, bad == 0, "generator")
            if c.foreign_table:
                parent = table_ids[c.foreign_table]
                pk_name = next(x.name for x in parent.columns if x.id == c.foreign_column)
                parent_keys = {r[pk_name] for r in rows[parent.name]}
                violations = sum(r[c.name] not in parent_keys for r in data)
                check(table.name + "." + c.name + " FK", "zero violations", violations, violations == 0, "population")
                add_join(parent.name + " → " + table.name, parent.name, pk_name, table.name, c.name, "declared PK/FK; equality")
        # Independently follow public FK values, not the producer's stored parent pointers.
        for c in table.columns:
            if not c.entity_path or c.foreign_table:
                continue
            mismatches = 0
            for index, row in enumerate(data):
                current, current_row = table, row
                for prop in c.entity_path:
                    fk = next(f for f in current.columns if f.foreign_table and f.entity_path == [prop])
                    parent = table_ids[fk.foreign_table]
                    pk_name = next(x.name for x in parent.columns if x.id == fk.foreign_column)
                    current_row = next(r for r in rows[parent.name] if r[pk_name] == current_row[fk.name])
                    current = parent
                source = next(x for x in current.columns if x.identity == c.identity and not x.entity_path)
                source_index = rows[current.name].index(current_row)
                expected = private[current.name][source_index]["canonical"][source.name]
                actual = private[table.name][index]["canonical"][c.name]
                passed = Decimal(str(expected)) == Decimal(str(actual)) if c.dtype == "decimal" else actual == expected
                mismatches += not passed
                comparisons.append([table.name, index + 1, c.name, " → ".join(c.entity_path), current.name,
                    current_row[next(x.name for x in current.columns if x.primary_key)], expected, actual, row[c.name], private[table.name][index]["representations"][c.name], passed])
            check(table.name + "." + c.name + " canonical inheritance", "zero mismatches through declared path", mismatches, mismatches == 0, "dependency/population", "population/private/canonical.sqlite3 + input.json + public FK values")
    if key == "university":
        def per_student(table):
            return Counter(r["student_id"] for r in rows[table])
        enrollment_counts, profile_counts = per_student("Enrollment"), per_student("StudentProfile")
        check("Enrollment participation", "6 students, 2 enrollments each", dict(enrollment_counts), len(enrollment_counts) == 6 and set(enrollment_counts.values()) == {2}, "scenario/population")
        check("StudentProfile optional 1:0..1", "6 distinct students, at most one profile", dict(profile_counts), len(profile_counts) == 6 and max(profile_counts.values()) == 1, "scenario/population")
        student_lookup = {r["student_id"]: r for r in rows["Student"]}
        bad = sum(r["enrollment_date"] < student_lookup[r["student_id"]]["admission_date"] for r in rows["Enrollment"])
        check("Enrollment date >= admission", "zero violations", bad, bad == 0, "contract/dependency/generator")
        outside = sum(not "2024-01-01" <= r["enrollment_date"] <= "2025-12-31" for r in rows["Enrollment"])
        check("Enrollment absolute 2024–2025 window", "zero out-of-window dates, including dates after admission", outside, outside == 0, "scenario/contract/generator")
        enrollment_id = tables["Enrollment"].id
        admission = next(c.id for c in tables["Student"].columns if c.name == "admission_date")
        supplied = any(p["table_id"] == enrollment_id and p.get("proposal") and any(admission in op["inputs"] for op in p["proposal"]["dependencies"]) for p in plans)
        check("Temporal dependency declared", "operation reads referenced admission_date", supplied, supplied, "contract planning", "planning_results.json")
        credits = [r["credits"] for r in rows["Course"]]
        check("Course credits bounded", "integers 1..6", credits, all(1 <= v <= 6 for v in credits), "contract/generator")
        add_join("Two non-PK student references", "Enrollment", "student_id", "StudentProfile", "student_id", "shared student entity key; may multiply Enrollment rows")
    elif key == "industrial":
        machine_lookup = {r["machine_id"]: r for r in rows["Machine"]}
        sensor_lookup = {r["sensor_id"]: r for r in rows["Sensor"]}
        bad = 0
        for r in rows["SensorReading"]:
            machine = machine_lookup[sensor_lookup[r["sensor_id"]]["machine_id"]]
            expected = Decimal(str(machine["operating_temperature_c"])) * Decimal("1.8") + 32
            bad += abs(Decimal(str(r["temperature_f"])) - expected) > Decimal("0.005")
        check("Visible F = 1.8*C + 32", "all readings within 0.005 F of machine Celsius", bad, bad == 0, "contract/representation")
        for t, n, expected in [("Machine", "operating_temperature_c", "C"), ("MachineSnapshot", "temperature_c", "C"), ("SensorReading", "temperature_f", "F")]:
            c = next(c for c in tables[t].columns if c.name == n)
            meta = manifest["variations"][c.id]
            alternatives = {v["id"]: v for v in meta["alternatives"]}
            selected = alternatives.get(meta["selected"])
            unit = selected.get("unit") if selected else meta["canonical_unit"]
            check(t + "." + n + " declared visible unit", expected + ", column scope", str(unit) + ", " + meta["scope"], unit == expected and meta["scope"] == "column", "contract/representation", "population/manifest.json")
        normalize_f = lambda v: ((Decimal(str(v)) - 32) / Decimal("1.8")).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        norm_c = lambda v: Decimal(str(v)).quantize(Decimal("0.01"))
        for lt, lc, rt, rc, a, b in [
            ("Machine", "operating_temperature_c", "SensorReading", "temperature_f", norm_c, normalize_f),
            ("Machine", "operating_temperature_c", "MachineSnapshot", "temperature_c", norm_c, norm_c),
            ("MachineSnapshot", "temperature_c", "SensorReading", "temperature_f", norm_c, normalize_f)]:
            add_join(lt + " ↔ " + rt + " reference temperature", lt, lc, rt, rc,
                "expected value correspondence, not an entity key; Celsius/Fahrenheit normalized with declared 2dp precision", a, b)
    else:
        bad = sum(DEPARTMENT_CODES.get(r["department_name"]) != r["department_code"] for r in rows["Department"])
        check("Department name → code", "all rows obey reviewed mapping", bad, bad == 0, "contract/dependency")
        reverse_city = {v: k for k, v in CITY_CODES.items()}
        normalize = lambda v: reverse_city.get(v, v)
        hospital = {r["hospital_id"]: r for r in rows["Hospital"]}
        bad = sum(normalize(r["city_label"]) != normalize(hospital[r["hospital_id"]]["city"]) for r in rows["HospitalDirectory"])
        check("Directory city by hospital identity", "zero mismatches after declared mapping", bad, bad == 0, "dependency/representation")
        for t, n in [("Doctor", "specialization"), ("HospitalDirectory", "department_label")]:
            col = next(c for c in tables[t].columns if c.name == n)
            inbound = [op for p in plans if p.get("proposal") for op in p["proposal"]["dependencies"] if col.id in op["outputs"]]
            check(t + "." + n + " independence", "no inherited path or dependency", {"entity_path": col.entity_path, "operations": len(inbound)}, not col.entity_path and not inbound, "contract planning", "input.json + planning_results.json")
        add_join("Hospital city ↔ directory city", "Hospital", "city", "HospitalDirectory", "city_label", "declared inherited property; mixed full/code representations, not a unique entity key", normalize, normalize)
        add_join("Category coincidence: department ↔ specialization", "Department", "department_name", "Doctor", "specialization", "ambiguous vocabulary overlap only; no positive entity label or certified negative")
        add_join("Category coincidence: department ↔ directory label", "Department", "department_name", "HospitalDirectory", "department_label", "ambiguous vocabulary overlap only; no department FK")
        dept = {r["department_id"]: r for r in rows["Department"]}
        unequal = sum(r["specialization"] != dept[r["department_id"]]["department_name"] for r in rows["Doctor"])
        check("Independent specialization observations", "equality is not required", str(unequal) + " doctors differ from their linked department title", True, "inspection")
    truth = read(folder / "population/private/ground_truth.json", {})
    # Check declared candidate labels independently against explicit schema paths.
    pairs = truth.get("pairs", [])
    for t in bundle.tables:
        for c in t.columns:
            if c.foreign_table:
                exists = any(p["source"]["column_ids"] == [c.id] and p["target"]["column_ids"] == [c.foreign_column] and p["kind"] == "pkfk" for p in pairs)
                check(t.name + "." + c.name + " truth declaration", "directed child→parent PK/FK label", exists, exists, "ground truth", "population/private/ground_truth.json")
    if key == "healthcare":
        independent = {next(c.id for c in tables[t].columns if c.name == n) for t, n in [("Doctor", "specialization"), ("HospitalDirectory", "department_label")]}
        leaked = [p["id"] for p in pairs if independent & set(p["source"]["column_ids"] + p["target"]["column_ids"])]
        check("No category-overlap semantic labels", "no labels involving independent category columns", leaked, not leaked, "ground truth", "population/private/ground_truth.json")
    return {"status": "passed" if all(c["status"] == "passed" for c in checks) else "discrepancies",
        "method": "Independent CSV joins, direct predicates and public-FK path traversal; private canonical data used only to audit inherited values.",
        "checks": checks, "joins": joins, "canonical_visible_comparisons": comparisons,
        "not_performed": ["empirical domain realism", "full distribution goodness-of-fit (tiny samples)", "discovery algorithm evaluation", "exhaustive positive/negative ground truth certification"]}


def planning_review(key, folder, bundle, results, definitions, column_definitions=None):
    """Assess declared business rules even if materialization was blocked."""
    if not results:
        return []  # No model attempt is not a failed inference or population check.
    columns = {(t.name, c.name): c for t in bundle.tables for c in t.columns}
    bindings = {b["column_id"]: b for r in results if r.get("proposal") for b in r["proposal"]["bindings"]}
    ops = [op for r in results if r.get("proposal") for op in r["proposal"]["dependencies"]]
    findings = []
    model_info=read(folder/'model.json',{})
    model_mode=model_info.get('mode','unrecorded mode')
    identity=model_info.get('model',{})
    model_label=(identity.get('name') or identity.get('model') or 'configured model') if isinstance(identity,dict) else str(identity)
    model_origin = ('offline compiled semantic fixture; source-enforced rules are not credited to model inference'
        if model_info.get('fresh_inference') is False else model_label+' '+model_mode+' proposal')
    def finding(rule, expected, observed, ok, origin):
        findings.append({"rule": rule, "expected": expected, "observed": observed,
            "status": "declared" if ok else "missing_or_inconsistent", "origin": origin})
    if key == "university":
        source, output = columns["Student", "admission_date"], columns["Enrollment", "enrollment_date"]
        dependent = any(source.id in op["inputs"] and output.id in op["outputs"] for op in ops)
        finding("Enrollment chronology", "Explicit operation reads the linked admission date", "Present" if dependent else "Independent date sampling; chronology not guaranteed by a dependency", dependent,
            "reviewed reference rule" if folder.name == "reference" else model_origin)
    if key == "healthcare":
        source, output = columns["Department", "department_name"], columns["Department", "department_code"]
        dependent = any(source.id in op["inputs"] and output.id in op["outputs"] for op in ops)
        finding("Department full name → code", "Explicit operation connects name and code", "Present" if dependent else "No executable name-to-code dependency", dependent,
            "reviewed reference mapping" if folder.name == "reference" else model_origin)
        for table, col in [("Doctor", "specialization"), ("HospitalDirectory", "department_label")]:
            c = columns[table, col]
            independent = not c.entity_path and not any(c.id in op["outputs"] for op in ops)
            finding(table + "." + col, "Independent categories; no forced equality", "Independent" if independent else "Unexpected dependency", independent, "explicit scenario semantics")
    for (table, name), c in columns.items():
        if c.entity_path and not c.foreign_table:
            present = any(c.id in op["outputs"] and op["kind"] == "lookup" for op in ops)
            finding(table + "." + name + " inheritance", "Lookup through supplied entity path", c.entity_path if present else "Missing lookup", present,
                "Explicit upstream mapping plus deterministic compilation; do not attribute path inference to the model")
    if key == "industrial":
        source = columns["Machine", "operating_temperature_c"]
        b = bindings.get(source.id)
        if column_definitions is not None:
            d=column_definitions.get(source.id)
        else:
            d=definitions.get((b['contract']['id'],b['contract']['version'])) if b else None
        try:
            has_conversion = bool(d and d.get("canonical_unit") == "C" and any(v.get("unit") == "F" and v["kind"] == "affine" and Decimal(v["factor"]) == Decimal("1.8") and Decimal(v["offset"]) == Decimal(32) for v in d.get("allowed_variations", [])))
        except (ArithmeticError, TypeError, ValueError):
            has_conversion=False
        finding("Temperature unit/representation declaration", "Canonical C with allowed F = 1.8*C + 32", {"canonical_unit": d.get("canonical_unit"), "allowed": d.get("allowed_variations")} if d else "Missing contract", has_conversion,
            "reviewed reference conversion" if folder.name == "reference" else model_origin + "; ontology comments alone are not a hard executable unit rule")
    return findings


def consolidated_acceptance(report, population, record, preflight, *, stale_reason=None):
    """One screen separates absence of checks from failure and certification."""
    complete = population.get("status") == "complete"
    structural = len(population.get("pk_checks", [])) + len(population.get("fk_checks", [])) + (population.get("contract_value_checks") == "passed")
    hard = [r for r in record.get("requirements", []) if r["hard"]]
    planned = record.get("plan", preflight).get("requirements", [])
    plan_bad = [r for r in planned if r["hard"] and r["status"] != "validated"]
    missing = sum(r["status"] not in ("validated", "failed") for r in hard)
    failed = sum(r["status"] == "failed" for r in hard)
    semantic_status = population.get("assurance", {}).get("scenario_semantic_status", "not_performed")
    if stale_reason:
        semantic_status = "stale"
    transformed = [r for r in hard if r["kind"] in ("visible_unit", "functional_mapping")]
    diagnostics = population.get("distribution_checks", {})
    eligible = bool(hard) and not plan_bad and not failed and not missing and not stale_reason
    return {"format_version": "1", "population_structural_status": "complete" if complete else "not_performed",
        "scenario_semantic_status": semantic_status, "benchmark_status": "uncertified",
        "validation_eligibility": "eligible_for_performed_validations_only" if eligible else "blocked",
        "certified_export_allowed": False, "stale_reason": stale_reason,
        "layers": [
            ["Structural population", "complete" if complete else "not_performed", structural, 0, 0 if complete else "no population", "population/report.json"],
            ["Hard scenario plan declarations", "failed" if plan_bad else "validated" if planned else "not_performed", sum(r["hard"] and r["status"] == "validated" for r in planned), sum(r["hard"] and r["status"] == "failed" for r in planned), sum(r["hard"] and r["status"] not in ("validated", "failed") for r in planned), "population/private/scenario_acceptance.json or semantic_preflight.json"],
            ["Hard scenario materialized checks", semantic_status, sum(r["status"] == "validated" for r in hard), failed, missing if hard else "required checks absent/not run", "population/private/scenario_acceptance.json"],
            ["Visible transformations (subset)", "failed" if any(r["status"] == "failed" for r in transformed) else "validated" if transformed else "not_applicable" if hard else "not_performed", sum(r["status"] == "validated" for r in transformed), sum(r["status"] == "failed" for r in transformed), sum(r["status"] not in ("validated", "failed") for r in transformed), "same required-check ledger"],
            ["Producer distribution diagnostics", "heuristic_only" if any(r.get("passed") is not None for r in diagnostics.values()) else "not_performed", sum(r.get("passed") is True for r in diagnostics.values()), sum(r.get("passed") is False for r in diagnostics.values()), sum(r.get("passed") is None for r in diagnostics.values()), "population/report.json: distribution_checks"],
            ["Full distribution goodness-of-fit", "not_performed", 0, 0, "not implemented in this dry run", "tiny samples; no formal fit claim"],
            ["Empirical domain realism", "not_established", 0, 0, "no empirical validation", "synthetic priors"],
            ["Ground-truth declarations", "declarations_only" if population.get("ground_truth") else "not_performed", population.get("ground_truth", {}).get("directed_pairs", 0), 0, "not certified", "population/private/ground_truth.json"],
            ["Benchmark certification", "uncertified", 0, 0, "certified export unavailable", "not a certification protocol"],
        ]}


def pass_report(key, folder, bundle):
    report = read(folder / "pass_report.json", {"status": "not_run"})
    population = read(folder / "population/report.json", {})
    acceptance = read(folder / "population/private/scenario_acceptance.json", {})
    gate = population.get("assurance", {})
    preflight = read(folder / "semantic_preflight.json", {})
    stale_reason = None
    if acceptance:
        try:
            from contracts.acceptance import verify_record
            from contracts.models import Proposal
            from contracts.registry import Registry
            stored_spec = read(folder / "population/private/scenario_acceptance_spec.json")
            for name, expected in stored_spec["source_sha256"].items():
                source_path = (folder.parent / name).resolve()
                if source_path.parent != folder.parent.resolve() or not source_path.exists() or hashlib.sha256(source_path.read_bytes()).hexdigest() != expected:
                    raise ValueError("Source scenario/ontology changed since validation: " + name)
            if read(folder.parent / "acceptance_spec.json") != stored_spec:
                raise ValueError("Current acceptance specification differs from sealed specification")
            proposals = [decode(Proposal, r["proposal"]) for r in read(folder / "planning_results.json") if r.get("proposal")]
            verify_record(bundle, proposals, Registry(folder / "registry.json"), folder / "population", stored_spec, acceptance)
        except (ValueError, OSError, KeyError) as exc:
            stale_reason = str(exc)
    doc = Document(SCENARIOS[key]["title"] + " — " + folder.name + " pass")
    doc.paragraph("Status: " + report["status"] + ". " + report.get("provenance", "No execution yet."))
    doc.paragraph("This report contains PRIVATE canonical values and lineage. Give discovery algorithms only the separate public/ export. Declared positive pairs are not exhaustive benchmark certification.")
    acceptance_summary = consolidated_acceptance(report, population, acceptance, preflight, stale_reason=stale_reason)
    atomic_json(folder / "dry_run_acceptance.json", acceptance_summary)
    doc.heading("Acceptance at a glance")
    doc.table(["Assurance layer", "Status", "Performed/passed", "Failed", "Not performed / missing", "Evidence"], acceptance_summary["layers"])
    doc.paragraph("Benchmark: uncertified. Eligibility is limited to the explicit validations performed; certified ground-truth export is unavailable. Failed or missing required checks block eligibility even when structural population completed.")
    doc.table(["Failed or missing requirement ID", "Plan/values"], [[r["id"], r["status"] + ": " + r["detail"]] for r in acceptance.get("plan", preflight).get("requirements", []) + acceptance.get("requirements", []) if r["hard"] and r["status"] != "validated"])
    doc.link("Consolidated acceptance record", "dry_run_acceptance.json")
    doc.heading("1. Ontology and explicit inputs")
    doc.graph(bundle)
    for note in SCENARIOS[key]["notes"]:
        doc.paragraph(note)
    doc.link("Ontology source", "../source.ttl")
    doc.link("Scenario and expected table targets", "../scenario_spec.json")
    changes = read(folder.parent / "upstream_changes.json", [])
    doc.table(["Supplied input", "Column/table", "Meaning"], [[c["kind"], c.get("table", "") + "." + c.get("column", c.get("to", "")), c.get("source", c["reason"])] for c in changes])
    doc.heading("2. Actual schema")
    tids = {t.id: t.name for t in bundle.tables}
    names = {c.id: t.name + "." + c.name for t in bundle.tables for c in t.columns}
    doc.table(["Table", "Column", "Type", "Role", "FK endpoint / inherited path"], [[t.name, c.name, c.dtype,
        "PK" if c.primary_key else "FK" if c.foreign_table else "inherited attribute" if c.entity_path else "attribute",
        names.get(c.foreign_column, " → ".join(c.entity_path))] for t in bundle.tables for c in t.columns])
    doc.paragraph("Each table has four columns; no classes were merged or dropped. Converter PK 'ID' has an explicit table-specific display alias; raw schema and raw_input.json retain the converter output.")
    doc.link("Original converter schema", "../schema.json")
    doc.heading("3. Contracts, provenance and validation")
    results = read(folder / "planning_results.json", [])
    registry = read(folder / "registry.json", {"contracts": []})
    definitions = {(d["id"], d["version"]): d for d in registry["contracts"]}
    def definition_for(result,binding):
        local={**definitions,**{(d['id'],d['version']):d for d in result['proposal']['definitions']}}
        definition = local.get((binding['contract']['id'],binding['contract']['version']))
        if definition and binding.get('representation') is not None:
            definition = {**definition, **binding['representation']}
        return definition
    column_definitions={b['column_id']:definition_for(r,b) for r in results if r.get('proposal') for b in r['proposal']['bindings']}
    doc.table(["Table", "Status", "Executable", "Repair rounds", "Issues"], [[tids[r["table_id"]], r["validation"]["status"], r["validation"]["executable"], r["repairs"],
        "; ".join(i["code"] + ": " + i["message"] for i in r["validation"]["issues"])] for r in results])
    contract_rows, meaning_rows, priors = [], [], []
    for r in results:
        if not r.get("proposal"):
            continue
        for b in r["proposal"]["bindings"]:
            d = definition_for(r,b)
            if not d:
                continue
            profile = d.get("generation") or {}
            method = d.get("method")
            contract_rows.append([names.get(b["column_id"],b['column_id']), r['validation']['status'], b["role"], d["dtype"],
                (method["id"] + "@" + method["version"]) if method else "no direct method",
                {k: v["value"] for k, v in d["parameters"].items()}, profile.get("distribution", {}).get("family", {}).get("value", "missing"),
                {k: v["value"] for k, v in d["constraints"].items()}])
            meaning_rows.append([names[b["column_id"]], d["identity"], d["id"] + "@" + d["version"],
                " → ".join(b["entity_path"]) or "row entity; sampled/derived independently", d["evidence"]["origin"],
                d.get("canonical_unit"), d.get("variation_scope"), [v["id"] + ":" + v["kind"] for v in d.get("allowed_variations", [])]])
            priors.append([names[b["column_id"]], profile.get("pattern", {}).get("value"), profile.get("nulls", {}).get("value"),
                profile.get("duplicates", {}).get("value"), profile.get("cardinality", {}).get("value"),
                profile.get("domain_rationale", {}).get("value", d["evidence"]["rationale"])])
    doc.paragraph('Each column shows its own proposal candidate or an accepted registry definition. Rejected candidates are not accepted shared contracts.')
    doc.table(["Column", "Table plan status", "Role", "Type", "Generator", "Parameters", "Law", "Constraints"], contract_rows)
    doc.table(["Column", "Canonical identity", "Definition/version", "Entity scope/path", "Provenance", "Canonical unit", "Variation scope", "Allowed alternatives"], meaning_rows)
    doc.table(["Column", "Pattern", "Null policy", "Duplicate policy", "Capacity", "Rationale / assumptions"], priors)
    from contracts.unit_rules import unit_metadata
    doc.table(["Column", "Legacy canonical_unit field", "Typed interpretation", "Assurance"], [[names[b["column_id"]], d.get("canonical_unit"), unit_metadata(d.get("canonical_unit"), d["dtype"])["kind"], unit_metadata(d.get("canonical_unit"), d["dtype"])["status"]]
        for r in results if r.get("proposal") for b in r["proposal"]["bindings"] for d in [definition_for(r,b)] if d])
    probabilities = []
    for r in results:
        if not r.get("proposal"):
            continue
        for b in r["proposal"]["bindings"]:
            d = definition_for(r,b)
            if d and (d.get("method") or {}).get("id") == "sample_categorical":
                values=d['parameters'].get('values',{}).get('value')
                weights=d['parameters'].get('weights',{}).get('value')
                if (not isinstance(values,list) or not all(isinstance(v,str) for v in values)
                    or not isinstance(weights,list) or len(values)!=len(weights)
                    or not all(type(w) in (int,float) for w in weights)):
                    probabilities.append([names.get(b['column_id'],b['column_id']),{'values':values,'weights':weights},
                        'not computed: invalid categorical parameters','See contract validation diagnostics'])
                    continue
                total = sum(weights)
                if total > 0:
                    probabilities.append([names[b["column_id"]], dict(zip(values, weights)), dict(zip(values, [w / total for w in weights])), "relative weights normalized by existing sampler; " + d["evidence"]["origin"]])
    doc.table(["Column", "Declared relative weights", "Effective probabilities", "Interpretation/provenance"], probabilities)
    doc.paragraph("Contract quality review: distribution parameters and vocabulary weights are synthetic priors. Uniform coverage is not evidence of real admission-date or category frequencies; a small sample cannot establish a normal/lognormal shape. synthetic_name emits a prefix and digest, so a rationale promising realistic first/last names is unsupported unless a different accepted generator actually implements it.")
    quality = planning_review(key, folder, bundle, results, definitions, column_definitions)
    atomic_json(folder / "contract_quality_review.json", quality)
    doc.table(["Intended rule", "Expected declaration", "Observed declaration", "Assessment", "Provenance"], [[f["rule"], f["expected"], f["observed"], f["status"], f["origin"]] for f in quality])
    doc.paragraph('Reusing a generator is not evidence of shared entity identity. Schema facts, FK endpoints and declared inherited entity paths are supplied upstream. Row values are generated by scripts and accepted generators.')
    if folder.name=='model':
        mode=read(folder/'model.json',{}).get('mode')
        doc.paragraph('Semantic mode asks for table-aware domain decisions; code compiles identities, profiles, bindings, paths and operation ports.' if mode=='semantic' else 'Full mode asks the configured model to propose contracts, bindings and operations.' if mode=='full' else 'Compact mode mechanically supplies integer key contracts and compiles structural lookups around model-proposed attribute decisions.')
    if folder.name == "model":
        doc.link("Unmodified proposal attempts, prompts and validation", "runs/")
    doc.link("Original live wire requests/responses (model pass only)", "model_calls/") if folder.name == "model" else doc.link("Reviewed method acceptance evidence", "method_acceptance.json")
    doc.link("Machine-readable full contracts", "generated_contract.json")
    doc.link("Curated hard requirements, with provenance and versions", "../acceptance_spec.json")
    doc.heading("4. Population plan")
    plan = read(folder / "population/plan.json", {})
    doc.paragraph("Parent order: " + " → ".join(tids[t] for t in plan.get("table_order", [])))
    step_rows = []
    for tid, steps in plan.get("steps", {}).items():
        for step in steps:
            step_rows.append([tids[tid], step["phase"], step["kind"], ", ".join(names[c] for c in step["inputs"]), ", ".join(names[c] for c in step["outputs"])])
    doc.table(["Table", "Phase", "Operation", "Inputs", "Outputs"], step_rows)
    population = read(folder / "population/report.json", {})
    relations = population.get("relationships", [])
    doc.table(["Relationship", "Access", "Parent rows", "Child rows", "Distinct parents used", "Multiplicity"], [[names[r["fk"]], r["access"], r.get("parent_rows"), r.get("child_rows"), r.get("distinct_referenced_parents"), r.get("multiplicity")] for r in relations])
    doc.link("Exact scenario memberships and driving parent", "scenario.json")
    doc.heading("5. Full generated tables and observed column summaries")
    if not population:
        doc.paragraph('Population was not performed for this pass. No model-generated rows or materialized consistency checks are available.')
    rows, private = load_rows(folder, bundle)
    for table in bundle.tables:
        doc.paragraph(table.name + (": " + str(len(rows.get(table.name, []))) + " rows" if population else ': NOT GENERATED'))
        doc.table([c.name for c in table.columns], [[row[c.name] for c in table.columns] for row in rows.get(table.name, [])])
    summaries = []
    for t in bundle.tables:
        for c in t.columns:
            values = [r[c.name] for r in rows.get(t.name, [])]
            clean = [v for v in values if v is not None]
            counts = Counter(short(v) for v in clean)
            summaries.append([t.name + "." + c.name, len(values), len(values) - len(clean), len(counts),
                len(clean) - len(counts), dict(counts) if c.dtype in ("string", "boolean") else
                {"min": min(clean, key=lambda v: Decimal(str(v))) if c.dtype in ("integer", "decimal") and clean else min(clean, default=None),
                 "max": max(clean, key=lambda v: Decimal(str(v))) if c.dtype in ("integer", "decimal") and clean else max(clean, default=None)}])
    doc.table(["Column", "Rows", "Nulls", "Distinct", "Repeated cells beyond first", "Observed categories / bounds"], summaries)
    inspection = inspect(key, folder, bundle)
    atomic_json(folder / "independent_checks.json", inspection)
    doc.heading("6. Canonical → visible values and lineage checks")
    doc.table(["Table", "Row", "Inherited column", "Declared path", "Source table", "Source PK", "Source canonical", "Child canonical", "Child visible", "Representation", "Equal canonical?"], inspection.get("canonical_visible_comparisons", []))
    # Full private row view makes even independent/derived fields inspectable.
    for t in bundle.tables:
        audit_rows = []
        for i, row in enumerate(private.get(t.name, [])):
            for c in t.columns:
                audit_rows.append([row["ordinal"], c.name, row["canonical"][c.name], rows[t.name][i][c.name], row["representations"][c.name],
                    {names[k]: v for k, v in row["parents"].items()}])
        doc.details_start("Private cell view: " + t.name)
        doc.paragraph("Parent pointers are 1-based row ordinals, not visible IDs.")
        doc.table(["Row", "Column", "Canonical", "Visible", "Representation", "Parent row pointers"], audit_rows)
        doc.details_end()
    doc.heading("7. Exploratory join checks")
    doc.paragraph("Counts below are independently calculated from CSVs. Coverage denominators include all rows; NULL never matches. Fanout includes zero-match rows. Counts are diagnostic observations, with no usefulness score. Normalized temperature and city joins use the stated scenario formula/mapping; a failed contract check means these are intended-predicate observations, not certified realized semantics.")
    doc.table(["Pair", "Meaning / predicate", "Join output rows", "Distinct raw overlap", "Distinct normalized overlap", "Left coverage", "Right coverage", "Left fanout min–max / mean", "Right fanout min–max / mean"], [[j["left"] + " ↔ " + j["right"], j["semantics"], j["join_rows"], j["distinct_raw_overlap"], j["distinct_normalized_overlap"],
        str(j["left_covered"]) + "/" + str(j["left_rows"]), str(j["right_covered"]) + "/" + str(j["right_rows"]), str(j["left_fanout_range"]) + " / " + short(j["left_fanout_mean"]),
        str(j["right_fanout_range"]) + " / " + short(j["right_fanout_mean"])] for j in inspection["joins"]])
    truth = read(folder / "population/private/ground_truth.json", {})
    doc.paragraph("Existing exporter produced " + str(len(truth.get("pairs", []))) + " directed declared-positive records. Unlisted pairs remain unlabelled; category overlap is not turned into negative ground truth.")
    doc.table(["Source", "Target", "Relationship kind", "Join type", "Row semantics"], [[p["source"]["table_name"] + "." + ",".join(p["source"]["column_names"]),
        p["target"]["table_name"] + "." + ",".join(p["target"]["column_names"]), p["kind"], p["join_type"], p["row_relationship"]] for p in truth.get("pairs", [])])
    doc.heading("8. Independent assertions and discrepancies")
    if report.get("error"):
        doc.paragraph("Execution blocker: " + short(report["error"]))
    doc.table(["Contract-semantic discrepancy", "Expected", "Observed", "Likely stage", "Evidence"], [[f["rule"], f["expected"], f["observed"], "contract planning / supplied scenario", "contract_quality_review.json + planning_results.json"] for f in quality if f["status"] != "declared"])
    doc.table(["Check", "Expected", "Observed", "Status", "Likely source stage", "Evidence"], [[c["check"], c["expected"], c["observed"], c["status"], c["likely_source_stage"], c["evidence"]] for c in inspection["checks"]])
    doc.table(["Check", "Status"], [[n, "NOT PERFORMED"] for n in inspection.get("not_performed", ["Population unavailable; all materialized checks not performed"])])
    doc.heading("9. Reproducibility and artifact map")
    doc.table(["Item", "Value"], [["Pass status", report["status"]], ["Seed", report.get("seed")], ["Chunk size", report.get("chunk_size")], ["Contract-planning model responses/calls", report.get("planning", {}).get("external_model_responses",report.get("planning", {}).get("new_model_api_calls", 0))],
        ["Population/ground-truth model calls", 0], ["Contract format", "0.2"], ["Ground-truth format", truth.get("format_version", "not generated")], ["Snapshot seal", "population/private/snapshot.json"], ["Model/checkpoint", read(folder / "model.json", {}).get("model", "No live model in reference pass")]])
    for label, path in [("Readable CSVs and physical metadata only", "public/"), ("Existing engine population report", "population/report.json"), ("Representation choices and method hashes", "population/manifest.json"),
        ("PRIVATE declared join truth", "population/private/ground_truth.json"), ("PRIVATE canonical database", "population/private/canonical.sqlite3"), ("Independent checker evidence", "independent_checks.json"), ("Exact invocation / source hashes", "../../reproducibility.json")]:
        if (folder/path).exists():
            doc.link(label, path)
        else:
            doc.paragraph(label+': not generated for this pass.')
    doc.save(folder)
    return report, inspection, quality


def build_reports(out):
    from scripts.export_public_tables import export_public
    index = Document("Three small pipeline dry runs")
    index.paragraph("Start here. Each domain has a model-planning pass and a separate reviewed deterministic reference; exact provider identity and provenance are recorded per pass. Open a pass report to inspect every small table, contract, dependency, representation and join count. Reports contain PRIVATE benchmark answers and must not be supplied to discovery algorithms.")
    if (out / "historical_findings.json").exists():
        index.paragraph("This remediation run regenerated only reviewed references, with zero model calls. Model rows marked not_run are intentional; the historical model traces and failures remain unchanged.")
        index.link("Historical defect reproduction and new acceptance diagnostics", "HISTORICAL_REVIEW.html")
        index.link("Historical artifact preservation and exact invocation", "remediation_verification.json")
    index.heading("Feasibility and explicit adjustments")
    index.table(["Scenario", "Usable now", "Explicit supplied specifications", "Small addition / honest limit"], [
        ["University", "four tables, repeated FKs, second parent, six datatypes", "row counts, Student driving parent, 6×2 enrollments, 6×1 profiles", "date generator intersects the 2024–2025 absolute window and parent chronology; Course exact participation remains observed only"],
        ["Industrial", "two-hop inheritance, column-scoped affine rendering", "fixed per-machine observation identity/path and C/F choices in reference", "registered exact rational Fahrenheit conversion; no calibration adjustment or temporal ordering invented"],
        ["Healthcare", "city inheritance, row-scoped abbreviations, independent categories", "hospital city path, explicit department code map in reference", "reviewed code-mapping generator; no directory department FK invented"]])
    index.paragraph("No live proposals are overwritten with reviewed choices. Successful materialization does not establish that the model inferred the intended business rule. The assertion table separates those outcomes.")
    summary = []
    for key in SCENARIOS:
        base = out / key
        if not (base / "input.json").exists():
            continue
        bundle = decode(InputBundle, read(base / "input.json"))
        for name in ("reference", "model"):
            folder = base / name
            if (folder / "population/report.json").exists() and not (folder / "public/metadata.json").exists():
                export_public(folder / "population", folder / "public")
            report, inspection, quality = pass_report(key, folder, bundle)
            failures = [c for c in inspection["checks"] if c["status"] == "failed"]
            summary.append([SCENARIOS[key]["title"], name, report["status"], report.get("planning", {}).get("external_model_responses",report.get("planning", {}).get("new_model_api_calls", 0)),
                report.get("population", {}).get("total_rows", "not generated"), len(inspection["checks"]), len(failures) if inspection["checks"] else "NOT PERFORMED",
                sum(f["status"] != "declared" for f in quality),
                "; ".join(c["check"] for c in failures) or ("; ".join(f["rule"] for f in quality if f["status"] != "declared") if quality else "") or ("none observed" if inspection["checks"] else "not checked"),
                read(folder / "dry_run_acceptance.json")["scenario_semantic_status"], "uncertified"])
            index.link(SCENARIOS[key]["title"] + " — " + name + " (visual HTML)", key + "/" + name + "/DRY_RUN_REVIEW.html")
            index.link(SCENARIOS[key]["title"] + " — " + name + " (Markdown tables)", key + "/" + name + "/DRY_RUN_REVIEW.md")
    index.heading("Observed outcomes")
    index.table(["Scenario", "Pass", "Execution", "New model responses / calls", "Rows", "Materialized checks", "Materialized failures", "Missing contract rules", "What needs attention", "Scenario acceptance", "Benchmark"], summary)
    index.paragraph("These are tiny inspection samples. Distribution agreement and real-world plausibility need separate evidence; no full evaluation or universal quality score is implemented.")
    index.link("Exact preparation invocation, seed and actual source hashes", "reproducibility.json")
    index.save(out, "INDEX")
    atomic_json(out / "summary.json", {"rows": summary})
    atomic_json(out / "report_build.json", {"invocation": sys.argv,
        "reporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generated_review_sha256": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("DRY_RUN_REVIEW.*"))},
        "note": "Reporting is read-only with respect to sealed population artifacts. Preparation hashes describe the source at preparation; reporting was added afterwards."})
