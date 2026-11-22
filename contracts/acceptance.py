"""Explicit scenario acceptance, independent of generated claims and join labels.

This is a small validation ledger, not benchmark certification. Unknown required
rules and missing checks fail closed for eligibility; declarations remain useful
private diagnostics. Free-text ontology comments are never parsed into rules here.
"""
import csv
from dataclasses import asdict, dataclass, field
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from .models import Evidence, decode, to_json, occurrence_definition
from .registry import atomic_json
from .temporal import parse_date, parse_timestamp
from .unit_rules import conversion, unit_metadata
from .variations import select

VERSION = "1"


@dataclass
class Requirement:
    id: str
    kind: str
    column_id: str
    evidence: Evidence
    parameters: dict[str, Any] = field(default_factory=dict)
    hard: bool = True


@dataclass
class AcceptanceSpec:
    scenario_id: str
    requirements: list[Requirement]
    source_sha256: dict[str, str]
    format_version: str = "1"


class ScenarioAcceptanceError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Scenario pre-population acceptance failed: " + "; ".join(
            r["id"] + ": " + r["detail"] for r in report["requirements"] if r["hard"] and r["status"] == "failed"))


def digest(value):
    return hashlib.sha256(to_json(value).encode()).hexdigest()


def specification(value, bundle):
    if isinstance(value, AcceptanceSpec):
        value = asdict(value)
    spec = decode(AcceptanceSpec, value)
    if spec.format_version != VERSION or not spec.scenario_id.strip() or not spec.source_sha256:
        raise ValueError("Scenario acceptance requires format 1, an ID and explicit source hashes")
    if any(len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in spec.source_sha256.values()):
        raise ValueError("Scenario source fingerprints must be SHA256 hex strings")
    ids = [r.id for r in spec.requirements]
    if len(set(ids)) != len(ids) or any(not i.strip() for i in ids) or not ids:
        raise ValueError("Scenario requirements need nonempty unique IDs")
    columns = {c.id for t in bundle.tables for c in t.columns}
    for r in spec.requirements:
        if r.column_id not in columns or not r.evidence.source.strip():
            raise ValueError("Requirement needs a known column and source provenance: " + r.id)
        if r.hard and r.evidence.origin not in ("schema_explicit", "ontology_explicit", "schema_conversion"):
            raise ValueError("Hard requirements must be explicitly supplied, not model rationale or a prior: " + r.id)
    return spec


def _context(bundle, proposals, registry):
    proposals = [getattr(p, "proposal", p) for p in proposals]
    cols = {c.id: c for t in bundle.tables for c in t.columns}
    tables = {t.id: t for t in bundle.tables}
    owners = {c.id: t.id for t in bundle.tables for c in t.columns}
    bindings = {b.column_id: b for p in proposals if p for b in p.bindings}
    definitions = {(d.id, d.version): d for d in registry.data.contracts}
    definitions.update({(d.id, d.version): d for p in proposals if p for d in p.definitions})
    defs = {c: occurrence_definition(definitions.get((b.contract.id, b.contract.version)), b) for c, b in bindings.items()}
    ops = [op for p in proposals if p for op in p.dependencies]
    return proposals, cols, tables, owners, defs, ops


PARAMETERS = {
    "date_interval": ({"start", "end"}, set()),
    "datetime_interval": ({"start", "end"}, set()),
    "date_after": ({"source_column", "path"}, set()),
    "visible_unit": ({"canonical_unit", "visible_unit", "source_column", "path", "tolerance"}, set()),
    "canonical_inheritance": ({"source_column", "path"}, set()),
    "functional_mapping": ({"source_column", "path", "mapping"}, {"allow_identity"}),
    "independent": (set(), set()),
}


def _rule_shape(rule, cols, owners):
    required, optional = PARAMETERS[rule.kind]
    p = rule.parameters
    if set(p) - required - optional or not required <= set(p):
        raise ValueError("Missing/unknown requirement parameters")
    if "source_column" in p and (p["source_column"] not in cols or
            not isinstance(p.get("path"), list) or any(c not in cols for c in p["path"])):
        raise ValueError("Invalid source column/path")
    if "source_column" in p and not p["path"] and owners[rule.column_id] != owners[p["source_column"]]:
        raise ValueError("Cross-table requirement needs an explicit FK path")
    owner = owners[rule.column_id]
    for fk in p.get("path", []):
        if owners[fk] != owner or not cols[fk].foreign_table:
            raise ValueError("Requirement path must traverse existing FK endpoints")
        owner = cols[fk].foreign_table
    if "source_column" in p and owner != owners[p["source_column"]]:
        raise ValueError("Requirement path does not reach its source column")
    if rule.kind in ("date_interval", "datetime_interval"):
        parser = parse_date if rule.kind == "date_interval" else parse_timestamp
        if cols[rule.column_id].dtype != ("date" if rule.kind == "date_interval" else "datetime") or parser(p["start"]) > parser(p["end"]):
            raise ValueError("Invalid date interval")
    if rule.kind == "date_after" and any(cols[c].dtype != "date" for c in (rule.column_id, p["source_column"])):
        raise ValueError("Chronology requires date columns")
    if rule.kind == "functional_mapping" and (not isinstance(p["mapping"], dict) or not p["mapping"] or
            any(not isinstance(k, str) or not isinstance(v, str) for k, v in p["mapping"].items()) or
            type(p.get("allow_identity", False)) is not bool):
        raise ValueError("Functional mapping requires explicit string pairs and boolean allow_identity")
    if rule.kind == "visible_unit":
        tolerance = Decimal(p["tolerance"])
        if not tolerance.is_finite() or tolerance < 0 or any(unit_metadata(p[n], cols[rule.column_id].dtype)["status"] != "registered" for n in ("canonical_unit", "visible_unit")):
            raise ValueError("Visible-unit assertion requires registered physical units and finite nonnegative tolerance")


def check_plan(bundle, proposals, registry, spec, *, scenario=None, seed=42, choices=None):
    spec = specification(spec, bundle)
    proposals, cols, tables, owners, defs, ops = _context(bundle, proposals, registry)
    forced = (scenario or {}).get("variations", {})
    records = []
    for rule in spec.requirements:
        status, detail = "validated", "Required declaration is present"
        if not rule.hard:
            status, detail = "assumption_only", "Reviewed suggestion/prior; excluded from hard acceptance"
        elif rule.kind not in PARAMETERS:
            status, detail = "not_expressible", "Unsupported assertion kind: " + rule.kind
        else:
            try:
                _rule_shape(rule, cols, owners)
                d, c, p = defs.get(rule.column_id), cols[rule.column_id], rule.parameters
                if d is None:
                    raise ValueError("No proposed/accepted contract for required column")
                writers = [op for op in ops if c.id in op.outputs]
                if rule.kind in ("date_interval", "datetime_interval"):
                    parser = parse_date if rule.kind == "date_interval" else parse_timestamp
                    lower, upper = d.constraints.get("min"), d.constraints.get("max")
                    if not lower or not upper or parser(lower.value) < parser(p["start"]) or parser(upper.value) > parser(p["end"]):
                        raise ValueError("Contract omits or relaxes the required absolute date window")
                    if d.method and d.method.id in ("sample_date", "sample_datetime", "sample_conditional_date"):
                        values = {k: v.value for k, v in d.parameters.items()}
                        if parser(values["start"]) < parser(p["start"]) or parser(values["end"]) > parser(p["end"]):
                            raise ValueError("Date generator window exceeds the hard requirement")
                elif rule.kind == "date_after":
                    if not any(p["source_column"] in op.inputs and op.kind in ("conditional", "temporal") for op in writers):
                        raise ValueError("Required parent-date dependency is missing")
                    if not d.method or d.method.id != "sample_conditional_date":
                        status, detail = "not_expressible", "Plan proof for chronology requires the reviewed conditional-date primitive; values can still be inspected"
                    else:
                        op = next(op for op in writers if p["source_column"] in op.inputs)
                        if op.input_fields.get(p["source_column"]) != "parent_date":
                            raise ValueError("Chronology method is not bound to the declared parent date")
                elif rule.kind == "canonical_inheritance":
                    expected_path = [cols[f].entity_path[0] for f in p["path"]]
                    if c.entity_path != expected_path or c.identity != cols[p["source_column"]].identity:
                        raise ValueError("Required canonical source identity/entity path is missing")
                elif rule.kind == "independent":
                    if c.entity_path or writers:
                        raise ValueError("Explicitly independent attribute acquired a dependency")
                elif rule.kind == "functional_mapping":
                    if p.get("allow_identity"):
                        expected = {to_json(k): v for k, v in p["mapping"].items()}
                        if not any(v.kind == "mapping" and v.mapping == expected for v in d.allowed_variations):
                            raise ValueError("Required declared abbreviation mapping is missing")
                    elif not any(p["source_column"] in op.inputs and op.parameters.get("mapping") and op.parameters["mapping"].value == p["mapping"] for op in writers):
                        raise ValueError("Required executable functional mapping is missing")
                elif rule.kind == "visible_unit":
                    if unit_metadata(d.canonical_unit, d.dtype).get("symbol") != unit_metadata(p["canonical_unit"], d.dtype)["symbol"]:
                        raise ValueError("Required canonical physical unit is missing/unverified")
                    if d.variation_scope != "column":
                        raise ValueError("Required physical-unit rendering must be column-wide")
                    choice = choices[c.id] if choices is not None else select(d, seed, c.id, forced=forced.get(c.id))
                    visible_unit = choice.unit if choice else d.canonical_unit
                    if unit_metadata(visible_unit, d.dtype).get("symbol") != unit_metadata(p["visible_unit"], d.dtype)["symbol"]:
                        raise ValueError("Selected/absent alternative does not render the required visible unit")
                    factor, offset = conversion(p["canonical_unit"], p["visible_unit"])
                    if choice and (choice.kind not in ("identity", "affine") or abs(Decimal(choice.factor) - factor) > Decimal("1e-9") or abs(Decimal(choice.offset) - offset) > Decimal("1e-9") or Decimal(choice.tolerance) > Decimal(p["tolerance"])):
                        raise ValueError("Selected transformation disagrees with required unit conversion/tolerance")
                    if choice is None and (factor != 1 or offset != 0):
                        raise ValueError("Required affine rendering is missing")
            except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                status, detail = "failed", str(exc)
        records.append({"id": rule.id, "kind": rule.kind, "hard": rule.hard, "status": status,
            "detail": detail, "evidence": asdict(rule.evidence)})
    return {"format_version": VERSION, "stage": "plan", "specification_sha256": digest(asdict(spec)), "requirements": records}


def _data(directory, bundle, connection, report=None):
    """Read actual CSVs; resolve identities through FK values, not equal integer IDs."""
    report = report or (json.loads((directory / "report.json").read_text()) if (directory / "report.json").exists() else None)
    manifest = json.loads((directory / "manifest.json").read_text())
    files = report["tables"] if report else manifest["tables"]
    tables, canonical = {}, {}
    total = 0
    for table in bundle.tables:
        entry = next(t for t in files if t["table_id"] == table.id)
        path = (directory / entry["path"]).resolve()
        if not path.is_relative_to((directory / "tables").resolve()):
            raise ValueError("Unsafe population CSV path")
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != [c.name for c in table.columns]:
                raise ValueError("CSV header mismatch")
            data = []
            for row in reader:
                total += 1
                if total > 10000:
                    raise OverflowError("Scenario checker limit is 10000 rows; required checks not performed")
                data.append({c.id: row[c.name] for c in table.columns})
        tables[table.id] = data
        canonical[table.id] = [json.loads(c) for c, in connection.execute("SELECT canonical FROM rows WHERE tab=? ORDER BY ordinal", (table.id,))]
        if len(canonical[table.id]) != len(data):
            raise ValueError("Canonical/CSV row count mismatch")
    return tables, canonical, manifest


def fingerprints(bundle, proposals, registry, directory, spec, connection):
    from .ground_truth import generation_snapshot
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    cells = hashlib.sha256()
    for row in connection.execute("SELECT tab,ordinal,canonical,parents,visible,representations FROM rows ORDER BY tab,ordinal"):
        cells.update(to_json([row[0], row[1], *[json.loads(v) if v is not None else None for v in row[2:]]]).encode())
    return {"specification_sha256": digest(asdict(spec)), "checker_version": VERSION,
        "checker_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "declarations_sha256": digest(generation_snapshot(bundle, proposals, registry)),
        "manifest_sha256": digest({k: v for k, v in manifest.items() if k != "assurance"}),
        "canonical_rows_sha256": cells.hexdigest(),
        "csv_sha256": {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((directory / "tables").glob("*.csv"))}}


def check_population(bundle, proposals, registry, directory, spec, *, connection=None, report=None):
    directory = Path(directory)
    spec = specification(spec, bundle)
    proposals, cols, tables, owners, defs, ops = _context(bundle, proposals, registry)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    own_connection = connection is None
    if own_connection:
        connection = sqlite3.connect((directory / "private/canonical.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    records = []
    try:
        plan = check_plan(bundle, proposals, registry, spec, scenario=manifest.get("scenario"), seed=manifest["seed"])
        try:
            data, canonical, _ = _data(directory, bundle, connection, report)
            unavailable = None
        except (ValueError, OverflowError, OSError, KeyError) as exc:
            data, canonical, unavailable = {}, {}, str(exc)
        def source(rule, index):
            owner, current = owners[rule.column_id], index
            for fk_id in rule.parameters.get("path", []):
                fk = cols[fk_id]
                key = data[owner][current][fk_id]
                matches = [i for i, row in enumerate(data[fk.foreign_table]) if row[fk.foreign_column] == key]
                if key == "\\N" or len(matches) != 1:
                    raise ValueError("Missing/ambiguous referenced parent in actual CSV")
                owner, current = fk.foreign_table, matches[0]
            return canonical[owner][current][rule.parameters["source_column"]]
        for rule in spec.requirements:
            preflight = next(r for r in plan["requirements"] if r["id"] == rule.id)
            status, detail, failures, checked = "validated", "Actual materialized requirement passed", [], 0
            if not rule.hard:
                status, detail = "assumption_only", "Suggestion only; no spurious hard failure"
            elif preflight["status"] == "not_expressible":
                status, detail = "not_expressible", preflight["detail"]
            elif unavailable:
                status, detail = "not_performed", unavailable
            else:
                try:
                    _rule_shape(rule, cols, owners)
                    p = rule.parameters
                    for i, row in enumerate(data[owners[rule.column_id]]):
                        value, ok = row[rule.column_id], True
                        if value == "\\N":
                            ok = False
                        elif rule.kind in ("date_interval", "datetime_interval"):
                            parser = parse_date if rule.kind == "date_interval" else parse_timestamp
                            ok = parser(p["start"]) <= parser(value) <= parser(p["end"])
                        elif rule.kind == "date_after":
                            ok = parse_date(value) >= parse_date(source(rule, i))
                        elif rule.kind == "visible_unit":
                            factor, offset = conversion(p["canonical_unit"], p["visible_unit"])
                            expected = Decimal(str(source(rule, i))) * factor + offset
                            ok = abs(Decimal(value) - expected) <= Decimal(p["tolerance"])
                        elif rule.kind == "canonical_inheritance":
                            actual = canonical[owners[rule.column_id]][i][rule.column_id]
                            expected = source(rule, i)
                            ok = Decimal(str(actual)) == Decimal(str(expected)) if cols[rule.column_id].dtype == "decimal" else actual == expected
                        elif rule.kind == "functional_mapping":
                            base = source(rule, i)
                            ok = value == p["mapping"].get(base) or (p.get("allow_identity", False) and value == base)
                        elif rule.kind == "independent":
                            ok = not cols[rule.column_id].entity_path and not any(rule.column_id in op.outputs for op in ops)
                        checked += 1
                        if not ok and len(failures) < 10:
                            failures.append({"row": i + 1, "observed": value})
                    if failures:
                        status, detail = "failed", "Materialized requirement violated; sample offending rows recorded"
                    elif not checked:
                        status, detail = "not_performed", "No rows; no observed semantic validation claimed"
                except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                    status, detail = "failed", str(exc)
            records.append({"id": rule.id, "kind": rule.kind, "hard": rule.hard, "status": status,
                "detail": detail, "rows_checked": checked, "violations_sample": failures, "evidence": asdict(rule.evidence)})
        record = {"format_version": VERSION, "scenario_id": spec.scenario_id, "plan": plan,
            "requirements": records, "fingerprints": fingerprints(bundle, proposals, registry, directory, spec, connection)}
        record["summary"] = summarize(record)
        return record
    finally:
        if own_connection:
            connection.close()


def summarize(record=None):
    planned = record["plan"]["requirements"] if record else []
    actual = record["requirements"] if record else []
    hard = [r for r in actual if r["hard"]]
    missing = [r["id"] for r in hard if r["status"] != "validated"]
    plan_missing = [r["id"] for r in planned if r["hard"] and r["status"] != "validated"]
    eligible = bool(hard) and not missing and not plan_missing
    return {"population_structural_status": "complete", "scenario_semantic_status": "passed" if eligible else "failed" if any(r["status"] == "failed" for r in hard + planned) else "not_performed" if not actual else "incomplete",
        "materialized_counts": {s: sum(r["status"] == s for r in actual) for s in ("validated", "failed", "not_expressible", "not_performed", "assumption_only")},
        "failed_or_missing_check_ids": sorted(set(missing + plan_missing)),
        "validation_eligibility": "eligible_for_performed_validations_only" if eligible else "blocked",
        "ground_truth_status": "declarations_only", "benchmark_status": "uncertified", "certified_export_allowed": False,
        "distribution_goodness_of_fit": "not_established", "empirical_realism": "not_established"}


def verify_record(bundle, proposals, registry, directory, spec, record):
    """Recompute evidence and every required status; never trust an edited green ledger."""
    current = check_population(bundle, proposals, registry, directory, spec)
    if record.get("fingerprints") != current["fingerprints"] or record != current:
        raise ValueError("Stale or modified scenario acceptance: specification, declarations, checks or materialized output changed")
    return current["summary"]


def attach_acceptance(bundle, proposals, registry, directory, spec, report, manifest, connection):
    """Called before snapshot sealing. No later mutation of sealed manifests."""
    if spec is None:
        summary = summarize()
    else:
        spec = specification(spec, bundle)
        atomic_json(directory / "private/scenario_acceptance_spec.json", spec)
        record = check_population(bundle, proposals, registry, directory, spec, connection=connection, report=report)
        atomic_json(directory / "private/scenario_acceptance.json", record)
        summary = dict(record["summary"], specification_sha256=digest(asdict(spec)),
            acceptance_sha256=digest(record), path="private/scenario_acceptance.json")
    report["assurance"] = manifest["assurance"] = summary
    return summary
