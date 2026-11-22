"""Three user-requested scenarios and reviewed reference specifications.

The live model sees ontology comments and explicit upstream mappings, never the
reviewed generator choices below. All synthetic priors are curated test inputs.
"""
import copy
import json
from dataclasses import asdict
from datetime import date

from contracts import Registry, install_builtins
from contracts.catalog import BUILTIN_HINTS
from contracts.demo import reviewed_profile
from contracts.method_builder import accept_method
from contracts.models import (AttributeContract, Binding, ContractRef, Dependency,
    Evidence, Fact, Identity, MethodSpec, Parameter, PlanResult, Proposal, Variation)
from contracts.registry import contract_id
from contracts.temporal import temporal_grid
from contracts.validator import validate


DEPARTMENTS = ["Cardiology", "Neurology", "Pediatrics", "General Medicine"]
DEPARTMENT_CODES = dict(zip(DEPARTMENTS, ["CARD", "NEUR", "PED", "GEN"]))
CITIES = ["New Delhi", "Bengaluru", "Hyderabad", "Chennai"]
CITY_CODES = dict(zip(CITIES, ["NDL", "BLR", "HYD", "CHE"]))

# Table: count, scalar columns (name, type, ontology comment), FK columns/targets.
SCENARIOS = {
    "university": {
        "title": "University Academic Records",
        "tables": {
            "Student": (8, [("student_name", "string", "Fictional student names; no real personal data."),
                ("admission_date", "date", "Calendar admission date within the synthetic 2022-2024 cohort."),
                ("is_active", "boolean", "Student active status; propose a probability and justify it as a synthetic prior.")], []),
            "Course": (5, [("course_title", "string", "Fictional course title from a small academic subject vocabulary."),
                ("credits", "integer", "Positive course credits, typically a small integer from 1 to 6."),
                ("course_level", "string", "Controlled academic levels, such as Undergraduate and Postgraduate.")], []),
            "Enrollment": (12, [("enrollment_date", "date", "Synthetic enrollment in 2024-2025. Intended date >= referenced Student admission_date requires an explicit temporal dependency; compact independent planning may omit it.")],
                [("student_id", "Student"), ("course_id", "Course")]),
            "StudentProfile": (6, [("preferred_language", "string", "A controlled small language vocabulary, such as English, Hindi, Tamil."),
                ("scholarship_amount", "decimal", "Nonnegative scholarship award in synthetic currency units. Positive awards may be right-skewed, with a declared bounded law and two decimal places.")],
                [("student_id", "Student")]),
        },
        "driving": {"Enrollment": "student_id", "StudentProfile": "student_id"},
        "membership": {"Enrollment.student_id": {"distinct_parents": 6, "children_per_parent": 2},
            "StudentProfile.student_id": {"distinct_parents": 6, "children_per_parent": 1}},
        "notes": ["StudentProfile has one row for each of six selected students: optional 1:0..1 enforced by explicit membership, not by a shared parent-key contract.",
            "Enrollment uses Student as driving parent and Course as an independent additional parent; exact Course coverage is not specified.",
            "Reviewed temporal generator samples the intersection of [2024-01-01,2025-12-31] and dates on/after the linked admission; the previous optional 365-day cap is removed because it conflicts with early admissions.",
            "Integer IDs are table-scoped; equal integers in unrelated PK columns do not identify the same entity."],
    },
    "industrial": {
        "title": "Industrial Sensor Monitoring",
        "tables": {
            "Machine": (4, [("machine_name", "string", "Fictional industrial machine label."),
                ("operating_temperature_c", "decimal", "Fixed reference temperature for each machine in Celsius, not a changing physical observation. Use a bounded plausible synthetic operating range and two decimal places."),
                ("is_operational", "boolean", "Whether the machine is operational; assume an explicit probability.")], []),
            "Sensor": (6, [("sensor_type", "string", "A controlled synthetic instrument type vocabulary."),
                ("calibration_offset", "decimal", "Instrument attribute near zero with small positive and negative values. Do not add it to reference temperature without a declared operation.")], [("machine_id", "Machine")]),
            "SensorReading": (12, [("recorded_at", "datetime", "UTC timestamps in January 2025 with explicit second-based sampling interval."),
                ("temperature_f", "decimal", "Visible Fahrenheit representation of the same fixed Machine reference temperature, inherited along SensorReading.sensor_id -> Sensor.machine_id -> Machine. Canonical unit is Celsius; Fahrenheit = Celsius * 1.8 + 32. This is not an independent sensor observation.")], [("sensor_id", "Sensor")]),
            "MachineSnapshot": (5, [("temperature_c", "decimal", "The same fixed Machine reference temperature, inherited through machine_id, visible in Celsius."),
                ("recorded_at", "datetime", "UTC timestamps in January 2025. No inter-row or cross-table temporal ordering is asserted.")], [("machine_id", "Machine")]),
        },
        "driving": {"Sensor": "machine_id", "SensorReading": "sensor_id", "MachineSnapshot": "machine_id"},
        "membership": {"Sensor.machine_id": {"distinct_parents": 4},
            "SensorReading.sensor_id": {"distinct_parents": 6, "children_per_parent": 2},
            "MachineSnapshot.machine_id": {"distinct_parents": 4}},
        "notes": ["Explicit upstream identity/path mappings, supplied to both passes, establish fixed per-machine reference temperatures.",
            "Readings inherit through two FKs. Calibration offset is sampled but is not a temperature input.",
            "Reference pass forces Machine/Snapshot Celsius and Reading Fahrenheit at column scope, with 0.005 F rounding tolerance.",
            "Temperature correspondence does not make temperature an identifying entity key. No temporal ordering beyond timestamp bounds is declared."],
    },
    "healthcare": {
        "title": "Healthcare Facility Directory",
        "tables": {
            "Hospital": (4, [("hospital_name", "string", "Fictional administrative hospital name; no real institution claim."),
                ("city", "string", "City from a controlled synthetic administrative vocabulary: New Delhi, Bengaluru, Hyderabad, Chennai."),
                ("hospital_type", "string", "Controlled administrative hospital categories, e.g. Public, Private, Teaching.")], []),
            "Department": (7, [("department_name", "string", "Controlled administrative department titles: Cardiology, Neurology, Pediatrics, General Medicine."),
                ("department_code", "string", "Code derived from department_name using Cardiology->CARD, Neurology->NEUR, Pediatrics->PED, General Medicine->GEN. Requires an explicit dependency, not independent sampling.")], [("hospital_id", "Hospital")]),
            "Doctor": (10, [("doctor_name", "string", "Fictional administrative doctor label."),
                ("specialization", "string", "May overlap department titles but is sampled independently; do not inherit equality from the doctor department FK.")], [("department_id", "Department")]),
            "HospitalDirectory": (6, [("city_label", "string", "Same hospital city inherited via hospital_id. Allowed full/abbreviated representations must be explicit."),
                ("department_label", "string", "Independent administrative directory category; the table has no department FK and must not claim identity with a particular Department.")], [("hospital_id", "Hospital")]),
        },
        "driving": {"Department": "hospital_id", "Doctor": "department_id", "HospitalDirectory": "hospital_id"},
        "membership": {"Department.hospital_id": {"distinct_parents": 4},
            "Doctor.department_id": {"distinct_parents": 7}, "HospitalDirectory.hospital_id": {"distinct_parents": 4}},
        "notes": ["City identity/path mappings are explicit upstream inputs, not model-inferred hospital identity.",
            "Reviewed city full/abbreviation alternatives use row scope; Hospital is forced to full form and Directory selects by cell.",
            "Department code is a reviewed input-dependent generator. Doctor specialization and Directory department_label remain independent categories.",
            "Shared vocabulary/category coincidences are exploratory ambiguous pairs, not certified negative labels or entity joins. This is not clinical realism."],
    },
}


def namespace(key):
    return "https://example.org/dry-run/" + key + "#"


def pk_name(table):
    import re
    return re.sub(r"(?<!^)(?=[A-Z])", "_", table).lower() + "_id" if table not in {
        "StudentProfile", "SensorReading", "MachineSnapshot", "HospitalDirectory"} else {
            "StudentProfile": "profile_id", "SensorReading": "reading_id",
            "MachineSnapshot": "snapshot_id", "HospitalDirectory": "directory_id"}[table]


def ontology_text(key):
    ns = namespace(key)
    lines = [f"@prefix : <{ns}> .", "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .", f"<{ns[:-1]}> a owl:Ontology .", ""]
    for table, (_, columns, fks) in SCENARIOS[key]["tables"].items():
        lines.append(f":{table} a owl:Class ; rdfs:label {json.dumps(table)} .")
        for name, dtype, comment in columns:
            lines.append(f":{table}_{name} a owl:DatatypeProperty ; rdfs:domain :{table} ; rdfs:range xsd:{'dateTime' if dtype == 'datetime' else dtype} ; rdfs:label {json.dumps(name)} ; rdfs:comment {json.dumps(comment)} .")
        for name, target in fks:
            lines.append(f":{table}_{name} a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain :{table} ; rdfs:range :{target} ; rdfs:label {json.dumps(name)} .")
    return "\n".join(lines) + "\n"


def prepare_bundle(key, bundle):
    """Record all display aliases and explicit semantic inputs for BOTH passes."""
    bundle = copy.deepcopy(bundle)
    lookup = {(t.name, c.name): c for t in bundle.tables for c in t.columns}
    changes = []
    for table in bundle.tables:
        pk = next(c for c in table.columns if c.primary_key)
        changes.append({"kind": "display_alias", "table": table.name, "from": pk.name,
            "to": pk_name(table.name), "reason": "Converter uses generic ID; table-scoped display alias only."})
        pk.name = pk_name(table.name)
    def inherit(table, column, source_table, source_column, hops):
        out, source = lookup[table, column], lookup[source_table, source_column]
        out.identity = copy.deepcopy(source.identity)
        out.semantic_owner_iri = source.semantic_owner_iri
        out.entity_path = [namespace(key) + t + "_" + fk for t, fk in hops]
        ev = Evidence("schema_explicit", "scenario_spec.json#" + table + "." + column,
            "User-specified fixed property inheritance, supplied before model planning.")
        out.facts.append(Fact("semantic_mapping", {"owner_iri": out.semantic_owner_iri,
            "relationship_path": out.entity_path, "source_column": source.id}, ev))
        changes.append({"kind": "explicit_inheritance", "table": table, "column": column,
            "source": source_table + "." + source_column, "path": out.entity_path,
            "reason": ev.rationale})
    if key == "industrial":
        inherit("SensorReading", "temperature_f", "Machine", "operating_temperature_c",
            [("SensorReading", "sensor_id"), ("Sensor", "machine_id")])
        inherit("MachineSnapshot", "temperature_c", "Machine", "operating_temperature_c", [("MachineSnapshot", "machine_id")])
    elif key == "healthcare":
        inherit("HospitalDirectory", "city_label", "Hospital", "city", [("HospitalDirectory", "hospital_id")])
    return bundle, changes


def scenario_settings(key, bundle, *, reference=False):
    byname = {(t.name + "." + c.name): c.id for t in bundle.tables for c in t.columns}
    tids = {t.name: t.id for t in bundle.tables}
    spec = SCENARIOS[key]
    settings = {"driving_relationships": {tids[t]: byname[t + "." + fk] for t, fk in spec["driving"].items()},
        "memberships": {byname[c]: r for c, r in spec["membership"].items()}}
    if reference and key == "industrial":
        settings["variations"] = {byname[t + "." + c]: v for t, c, v in [
            ("Machine", "operating_temperature_c", "celsius"), ("MachineSnapshot", "temperature_c", "celsius"),
            ("SensorReading", "temperature_f", "fahrenheit")]}
    if reference and key == "healthcare":
        settings["variations"] = {byname["Hospital.city"]: "full"}
    return settings


def acceptance_specification(key, bundle, source_files):
    """Explicit reviewed conversion of source requirements; no free-text extraction."""
    import hashlib
    from contracts.acceptance import AcceptanceSpec, Requirement
    cols = {(t.name, c.name): c for t in bundle.tables for c in t.columns}
    rules = []
    def rule(id, kind, target, params, *, hard=True):
        rules.append(Requirement(id, kind, cols[target].id,
            Evidence("schema_explicit" if hard else "policy_default", "source.ttl#" + ".".join(target),
                "Explicitly curated hard source/scenario requirement" if hard else "Optional synthetic prior; not an ontology requirement"), params, hard))
    def linked(source, path):
        return {"source_column": cols[source].id, "path": [cols[t, c].id for t, c in path]}
    if key == "university":
        rule("U.enrollment_window", "date_interval", ("Enrollment", "enrollment_date"), {"start": "2024-01-01", "end": "2025-12-31"})
        rule("U.enrollment_chronology", "date_after", ("Enrollment", "enrollment_date"), linked(("Student", "admission_date"), [("Enrollment", "student_id")]))
        rule("U.admission_window", "date_interval", ("Student", "admission_date"), {"start": "2022-01-01", "end": "2024-12-31"})
        rule("U.seasonality_prior", "seasonal_admissions", ("Student", "admission_date"), {}, hard=False)
    elif key == "industrial":
        for id, table, col, path, visible in [
                ("machine", "Machine", "operating_temperature_c", [], "C"),
                ("snapshot", "MachineSnapshot", "temperature_c", [("MachineSnapshot", "machine_id")], "C"),
                ("reading", "SensorReading", "temperature_f", [("SensorReading", "sensor_id"), ("Sensor", "machine_id")], "F")]:
            base = linked(("Machine", "operating_temperature_c"), path)
            rule("I." + id + "_unit", "visible_unit", (table, col), dict(base, canonical_unit="C", visible_unit=visible, tolerance="0.005"))
            if path:
                rule("I." + id + "_inheritance", "canonical_inheritance", (table, col), base)
        rule("I.offset_independent", "independent", ("Sensor", "calibration_offset"), {})
        for t in ("SensorReading", "MachineSnapshot"):
            rule("I." + t + "_window", "datetime_interval", (t, "recorded_at"), {"start": "2025-01-01T00:00:00Z", "end": "2025-01-31T23:59:59Z"})
    else:
        city = linked(("Hospital", "city"), [("HospitalDirectory", "hospital_id")])
        rule("H.city_inheritance", "canonical_inheritance", ("HospitalDirectory", "city_label"), city)
        rule("H.city_rendering", "functional_mapping", ("HospitalDirectory", "city_label"), dict(city, mapping=CITY_CODES, allow_identity=True))
        rule("H.department_code", "functional_mapping", ("Department", "department_code"), dict(linked(("Department", "department_name"), []), mapping=DEPARTMENT_CODES))
        rule("H.specialization_independent", "independent", ("Doctor", "specialization"), {})
        rule("H.directory_label_independent", "independent", ("HospitalDirectory", "department_label"), {})
    return AcceptanceSpec(key + "-hard-requirements-v1", rules,
        {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in source_files.items()})


def date_after_check(records, parameters, context):
    for record, inputs in zip(records, context["inputs"]):
        delta = (date.fromisoformat(record["value"]) - date.fromisoformat(inputs["admission"])).days
        if not parameters["min_days"] <= delta <= parameters["max_days"]:
            return False
    return True


def department_code_check(records, parameters, context):
    return all(r["value"] == parameters["mapping"].get(i["name"]) for r, i in zip(records, context["inputs"]))


RUNTIME_CHECKS = {"date_after_admission": date_after_check, "department_code_mapping": department_code_check}


def install_reviewed_methods(key, registry):
    """Two small reviewed generators, accepted once; no generated LLM source."""
    if key == "university":
        return {"sample_conditional_date": {"kind": "repository_builtin", "version": "1",
            "revision": "Absolute 2024–2025 window and parent chronology are hard; optional reviewed 365-day cap removed as infeasible for 2022 entrants."}}
    elif key == "healthcare":
        spec = MethodSpec("dry_run_department_code", "1", "Reviewed administrative department code mapping", {"value": "string"},
            {"type": "object", "additionalProperties": False, "properties": {"mapping": {"type": "object", "additionalProperties": {"type": "string"}}}, "required": ["mapping"]},
            inputs={"name": "string"}, implementation='''def generate(context, parameters, entity_keys):
    return [{"value": parameters["mapping"][row["name"]]} for row in context["inputs"]]
''', validation_conditions=["department_code_mapping"])
        params = {"mapping": DEPARTMENT_CODES}
        context = {"seed": 42, "inputs": [{"name": n} for n in ["Cardiology", "Neurology", "Cardiology"]]}
    else:
        return {}
    report = accept_method(registry, spec, params, RUNTIME_CHECKS, context=context)
    if not report["passed"]:
        raise ValueError("Reviewed generator acceptance failed: " + str(report))
    return {spec.id: report}


def reference_contracts(key, bundle, registry_path):
    registry = Registry(registry_path)
    install_builtins(registry)
    accepted = install_reviewed_methods(key, registry)
    ev = Evidence("policy_default", "reviewed-three-scenario-reference-v2",
        "Assistant-authored reference specification for the user's dry run; synthetic prior, not live Qwen output.")
    cols = {(t.name, c.name): c for t in bundle.tables for c in t.columns}
    definitions = {}
    def define(t, n, method, params, *, constraints=None, dependencies=None):
        c = cols[t, n]
        hint = BUILTIN_HINTS.get(method, {})
        family = hint.get("family") or ("truncated_normal" if method == "sample_normal" else
            "truncated_lognormal" if method == "sample_lognormal" else "conditional" if dependencies else "algorithmic")
        bindings = dict(hint.get("parameter_bindings", {}))
        if method in ("sample_normal", "sample_lognormal"):
            bindings = {p: p for p in params if p != "scale"}
        pattern = {"kind": c.dtype, **({"scale": params.get("scale", 2)} if c.dtype == "decimal" else {})}
        if c.dtype == "date":
            pattern["format"] = "YYYY-MM-DD"
        if c.dtype == "datetime":
            pattern.update(timezone="UTC", precision="second", format="YYYY-MM-DDTHH:MM:SSZ")
        capacity = len(params["values"]) if method == "sample_categorical" else 2 if method == "sample_boolean" else None
        if method in ("sample_date", "sample_datetime"):
            capacity = temporal_grid(c.dtype, params)[2]
            constraints = {"min": params["start"], "max": params["end"], **(constraints or {})}
        d = AttributeContract(contract_id(c.identity), "1", c.identity, c.dtype,
            "identifier" if c.primary_key else "reviewed_synthetic", ev, ContractRef(method, "1"),
            parameters={p: Parameter(v, ev) for p, v in params.items()},
            constraints={n: Parameter(v, ev) for n, v in {"nullable": False,
                **({"unique": True} if c.primary_key else {}), **(constraints or {})}.items()},
            generation=reviewed_profile(family, bindings, pattern,
                "Reviewed small synthetic prior to inspect execution; not fitted to empirical domain data.", ev,
                unique=c.primary_key, capacity=capacity, dependencies=dependencies))
        definitions[c.id] = d
        return d
    def categorical(t, n, values):
        return define(t, n, "sample_categorical", {"values": values, "weights": [1 / len(values)] * len(values)}, constraints={"enum": values})
    for table in bundle.tables:
        pk = next(c for c in table.columns if c.primary_key)
        define(table.name, pk.name, "entity_identifier", {})
    ops = {t.id: [] for t in bundle.tables}
    tables = {t.name: t for t in bundle.tables}
    if key == "university":
        categorical("Student", "student_name", ["Aarav Shah", "Mira Sen", "Rohan Das", "Anya Rao", "Kabir Mehta", "Isha Nair", "Neel Roy", "Tara Bose"])
        define("Student", "admission_date", "sample_date", {"start": "2022-01-01", "end": "2024-06-30"})
        define("Student", "is_active", "sample_boolean", {"probability_true": 0.85})
        categorical("Course", "course_title", ["Database Systems", "Linear Algebra", "Computer Networks", "Statistics", "Operating Systems"])
        define("Course", "credits", "sample_integer", {"min": 1, "max": 6}, constraints={"min": 1, "max": 6})
        categorical("Course", "course_level", ["Undergraduate", "Postgraduate"])
        categorical("StudentProfile", "preferred_language", ["English", "Hindi", "Tamil"])
        define("StudentProfile", "scholarship_amount", "sample_lognormal", {"mu": 9, "sigma": 0.7, "min": 500, "max": 50000, "scale": 2}, constraints={"min": 500, "max": 50000})
        out, source = cols["Enrollment", "enrollment_date"], cols["Student", "admission_date"]
        d = define("Enrollment", "enrollment_date", "sample_conditional_date", {"start": "2024-01-01", "end": "2025-12-31", "min_days": 0},
            constraints={"min": "2024-01-01", "max": "2025-12-31"},
            dependencies=[{"kind": "conditional", "inputs": [contract_id(source.identity)]}])
        ops[tables["Enrollment"].id].append(Dependency("enrollment_after_admission", "conditional", [source.id], [out.id], ev,
            method=d.method, parameters=d.parameters, input_fields={source.id: "parent_date"}, output_fields={out.id: "value"}))
    elif key == "industrial":
        categorical("Machine", "machine_name", ["Press A", "Mill B", "Lathe C", "Pump D"])
        temp = define("Machine", "operating_temperature_c", "sample_normal", {"mean": 60, "stddev": 8, "min": 35, "max": 90, "scale": 2}, constraints={"min": 35, "max": 90, "unit": "C"})
        temp.canonical_unit = "C"
        temp.allowed_variations = [Variation("celsius", "identity", ev, unit="C", category="unit"),
            Variation("fahrenheit", "affine", ev, factor="1.8", offset="32", scale=2, tolerance="0.005", unit="F", category="unit")]
        define("Machine", "is_operational", "sample_boolean", {"probability_true": 0.9})
        categorical("Sensor", "sensor_type", ["Thermocouple", "RTD", "Thermistor"])
        define("Sensor", "calibration_offset", "sample_normal", {"mean": 0, "stddev": 0.3, "min": -1, "max": 1, "scale": 2}, constraints={"min": -1, "max": 1})
        for t in ("SensorReading", "MachineSnapshot"):
            define(t, "recorded_at", "sample_datetime", {"start": "2025-01-01T00:00:00Z", "end": "2025-01-31T23:00:00Z", "step_seconds": 3600})
    else:
        categorical("Hospital", "hospital_name", ["Oak Hospital", "River Hospital", "Cedar Hospital", "Hill Hospital"])
        city = categorical("Hospital", "city", CITIES)
        city.variation_scope = "row"
        city.allowed_variations = [Variation("full", "identity", ev, category="abbreviation"),
            Variation("abbreviated", "mapping", ev, mapping={json.dumps(k): v for k, v in CITY_CODES.items()}, category="abbreviation")]
        categorical("Hospital", "hospital_type", ["Public", "Private", "Teaching"])
        categorical("Department", "department_name", DEPARTMENTS)
        out, source = cols["Department", "department_code"], cols["Department", "department_name"]
        d = define("Department", "department_code", "dry_run_department_code", {"mapping": DEPARTMENT_CODES},
            dependencies=[{"kind": "conditional", "inputs": [contract_id(source.identity)]}])
        ops[tables["Department"].id].append(Dependency("department_code_from_name", "conditional", [source.id], [out.id], ev,
            method=d.method, parameters=d.parameters, input_fields={source.id: "name"}, output_fields={out.id: "value"}))
        categorical("Doctor", "doctor_name", ["Dr Sen", "Dr Rao", "Dr Das", "Dr Shah", "Dr Roy", "Dr Nair"])
        categorical("Doctor", "specialization", DEPARTMENTS)
        categorical("HospitalDirectory", "department_label", DEPARTMENTS)
    # References reuse the exact source contract, never independently resample.
    for table in bundle.tables:
        for c in table.columns:
            if c.id not in definitions:
                matches = [d for d in definitions.values() if d.identity == c.identity]
                if len({d.id for d in matches}) != 1:
                    raise ValueError("Unresolved reviewed definition: " + table.name + "." + c.name)
                definitions[c.id] = matches[0]
                if not c.foreign_table:
                    source = next(x for t in bundle.tables for x in t.columns if x.identity == c.identity and not x.entity_path)
                    ops[table.id].append(Dependency("inherit_" + c.id, "lookup", [source.id], [c.id], ev, scope="entity"))
    for d in definitions.values():
        registry.add_contract(d)
    registry.save()
    results = []
    for table in bundle.tables:
        bindings = [Binding(c.id, ContractRef(definitions[c.id].id, "1"), "reference" if c.entity_path else
            "conditional" if any(c.id in op.outputs and op.kind == "conditional" for op in ops[table.id]) else "base",
            c.entity_path, "referenced_entity" if c.entity_path else "row_entity", c.semantic_owner_iri or c.identity.owner_iri) for c in table.columns]
        proposal = Proposal(table.id, [], list({b.contract.id: b.contract for b in bindings}.values()), bindings,
            dependencies=ops[table.id], assumptions=[ev.rationale], row_meaning=Parameter("one row per " + table.name, ev))
        report = validate(proposal, bundle, registry)
        if not report.executable:
            raise ValueError("Reference contract invalid for " + table.name + ": " + str(asdict(report)))
        results.append(PlanResult(table.id, proposal, report))
    return results, registry, accepted
