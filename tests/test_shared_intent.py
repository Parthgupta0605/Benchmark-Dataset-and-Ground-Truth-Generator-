"""Exercise the model-facing response through the actual shared planner."""
import json
from copy import deepcopy
from decimal import Decimal

import pytest

from contracts import FakeAdapter, Planner
from contracts.models import Evidence, Fact, GenerationPolicy, Identity, InputColumn
from contracts.population import populate
from contracts.shared_intent import _overlap_sizes
from tests.test_shared_resources import bundle, overlap_fixture, registry


def live_response(intent):
    provider = FakeAdapter([intent])
    provider.allow_legacy_shared_plans = False
    return provider


def test_user_overlap_and_joint_vocabulary_compile_without_model_wiring(tmp_path):
    data, old = overlap_fixture()
    resource = old.resources[0]
    intent = {
        "resources": [{"id": resource.id, "fields": resource.fields, "rationale": "One location vocabulary",
                       "examples": resource.records, "examples_complete": True, "dependencies": resource.dependencies}],
        "columns": {a.target: {"kind": "vocabulary", "resource_id": a.resource_id, "field": a.field,
                               "rationale": a.rationale} for a in old.assignments},
        "relationships": [], "unresolved": [],
    }
    provider = live_response(intent)
    reg = registry(tmp_path)
    hints = {"default_rows": 10, "required_value_overlaps": [
        {"source": "Alpha.code", "target": "Beta.code", "metric": "jaccard", "target_overlap": 0.25, "tolerance": 0}]}
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared", population_hints=hints)
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert len(provider.requests) == 1
    assert len({a.resource_version for a in planner.shared_plan.assignments}) == 1
    assert all(a.anchor == (a.field == "code") for a in planner.shared_plan.assignments)
    assert len(planner.shared_plan.column_reviews) == 6
    assert planner.shared_plan.relationships[0].evidence.origin == "schema_explicit"
    inventory = json.loads((tmp_path / "planning/relationship_inventory.json").read_text())
    assert {entry["dependent_field"]: entry["determinant_fields"]
            for entry in inventory["vocabulary_dependencies"]} == resource.dependencies
    populate(data, results, reg, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    codes = [{r["code"] for r in rows[table]} for table in ("Alpha", "Beta")]
    assert len(codes[0] & codes[1]) / len(codes[0] | codes[1]) == 0.25
    observed = {}
    for row in rows["Alpha"] + rows["Beta"]:
        assert observed.setdefault(row["code"], row["locality"]) == row["locality"]
    assert json.loads((tmp_path / "planning/shared_intent.json").read_text()) == intent


def test_model_chooses_overlap_target_and_vocabulary_generator(tmp_path):
    data = bundle(["category"])
    intent = {
        "resources": [{"id": "categories", "fields": {"value": "string"},
                       "generators": {"value": {"method_id": "sample_categorical",
                                                "parameters": {"values": list("ABCDEF"), "weights": [4, 3, 2, 1, 1, 0]}}},
                       "rationale": "One category domain shared by two independent populations."}],
        "columns": {name: {"kind": "vocabulary", "resource_id": "categories", "field": "value",
                           "rationale": "Sample the shared categories."}
                    for name in ("Alpha.category", "Beta.category")},
        "relationships": [{"kind": "value_overlap", "source": "Alpha.category", "target": "Beta.category",
                           "metric": "jaccard", "target_overlap": 0.5, "tolerance": 0,
                           "rationale": "Each population uses some of the same categories."}],
        "unresolved": [],
    }
    reg = registry(tmp_path)
    provider = live_response(intent)
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared",
                      population_hints={"default_rows": 10})
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    relationship, = planner.shared_plan.relationships
    assert relationship.target_overlap == 0.5 and relationship.evidence.origin == "llm_proposed"
    assert all(binding.weights == [4, 3, 2, 1, 1] for binding in planner.shared_plan.assignments)
    populate(data, results, reg, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    left, right = ({row["category"] for row in rows[table]} for table in ("Alpha", "Beta"))
    assert left | right <= set("ABCDE")
    assert len(left & right) / len(left | right) == 0.5


def test_relationship_bindings_preserve_keyed_views_through_fallback(tmp_path):
    data = bundle(["key", "label", "mass", "note"])
    for table in data.tables:
        next(column for column in table.columns if column.name == "mass").dtype = "decimal"
    intent = {
        "resources": [
            {"id": "keys", "fields": {"key": "string"}, "rationale": "Finite logical key domain",
             "examples_complete": True, "examples": [{"key": key} for key in "ABCD"]},
            {"id": "labels", "fields": {"label": "string"}, "rationale": "Composable descriptions",
             "domain": "open", "estimated_size": 9,
             "generators": {"label": {"method_id": "compose_tokens", "parameters": {
                 "components": {"first": ["Amber", "Cedar", "Indigo"], "last": ["East", "North", "West"]},
                 "template": "{first} {last}"}}}},
            {"id": "masses", "fields": {"mass": "decimal"}, "units": {"mass": "g"},
             "rationale": "Single canonical mass per logical key", "domain": "open", "estimated_size": 4,
             "generators": {"mass": {"method_id": "sample_decimal", "parameters": {"min": 300, "max": 800, "scale": 2}}}},
        ],
        "columns": {
            f"{table}.{field}": {"kind": "independent", "method_id": method, "parameters": parameters, "rationale": "Backup"}
            for table in ("Alpha", "Beta") for field, method, parameters in (
                ("key", "synthetic_name", {"prefix": "Key"}), ("label", "synthetic_name", {"prefix": "Label"}),
                ("mass", "sample_decimal", {"min": 0, "max": 1, "scale": 2}),
                ("note", "synthetic_name", {"prefix": "Note"}))
        },
        "preferred_rules": {"Beta.note": [
            {"kind": "copy", "source": {"attribute_ref": "Beta.note"}, "rationale": "Invalid self-copy"}]},
        "relationships": [
            {"kind": "value_overlap", "source": "Alpha.key", "target": "Beta.key", "rationale": "Match key coverage",
             "metric": "jaccard", "target_overlap": 0.25, "tolerance": 0,
             "vocabulary": {"resource_id": "keys", "field": "key"}},
            *({"kind": "keyed_reuse", "source": "Alpha." + field, "target": "Beta." + field,
               "source_key": "Alpha.key", "target_key": "Beta.key", "key_coverage": "overlap",
               "rationale": "Shared canonical value for equal logical keys",
               "vocabulary": {"resource_id": resource, "field": field}}
              for field, resource in (("label", "labels"), ("mass", "masses"))),
        ],
        "representations": {"Alpha.label": {"kind": "case", "case_options": ["upper", "title"]},
                            "Beta.label": {"kind": "case", "case": "lower"},
                            "Beta.mass": {"kind": "unit", "output_unit": "kg", "scale": 5}},
        "unresolved": [],
    }
    reg = registry(tmp_path)
    provider = live_response(intent)
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared",
                      policy=GenerationPolicy(allow_synthetic_assumptions=True, allow_model_defaults=True, repair_budget=0),
                      population_hints={"default_rows": 20, "required_value_overlaps": [
                          {key: intent["relationships"][0][key] for key in
                           ("source", "target", "metric", "target_overlap", "tolerance")}]})
    results = planner.plan_bundle(data)
    assert len(provider.requests) == 1
    request = provider.requests[0]
    operations = request.payload["representation_catalog"]["operations"]
    assert operations["case"]["case_options_scope"] == "column"
    assert operations["case"]["predicate"] == "declared_case_normalization"
    assert operations["unit"]["predicate"] == "affine_tolerance"
    assert "jaccard" in request.payload["relationship_catalog"]["value_overlap"]["parameters"]["metric"]["enum"]
    from jsonschema import Draft202012Validator
    views = request.response_schema["properties"]["representations"]
    validate_views = Draft202012Validator(request.response_schema).evolve(schema=views).is_valid
    for invalid in ({"case": "lower"}, {"case_options": ["upper", "upper"]},
                    {"case_options": ["unsupported"]}, {"scope": "row"}, {"case_options": []}):
        assert not validate_views({"Alpha.label": {"kind": "case", "case_options": ["upper"], **invalid}})
    assert planner.shared_fallback["defaulted_columns"] == {}
    assert not any(item["section"] in {"resources", "relationships"} for item in planner.shared_fallback["omitted_model_items"])
    assert planner.shared_rule_selection["targets"]["Beta.label"]["selected"] == "relationship_vocabulary"
    assert planner.shared_rule_selection["targets"]["Beta.note"]["selected"] == "model_backup"
    resource = next(resource for resource in planner.shared_plan.resources if resource.id == "labels")
    assert resource.field_intents == {"label": "composition"}
    assert not resource.generator.materialize
    paths = [tmp_path / name for name in ("population", "replay")]
    for chunk_size, path in zip((3, 11), paths):
        populate(data, results, reg, path, row_count=20, chunk_size=chunk_size)
    assert (paths[0] / "rows.json").read_bytes() == (paths[1] / "rows.json").read_bytes()
    manifests = [json.loads((path / "manifest.json").read_text())["variations"] for path in paths]
    assert manifests[0] == manifests[1]
    chosen = manifests[0]["Alpha.label"]["selected"]
    assert chosen in {"case_upper", "case_title"}
    assert set(manifests[0]["Alpha.label"]["allowed"]) == {"case_upper", "case_title"}
    rows = json.loads((paths[0] / "rows.json").read_text(), parse_float=Decimal)
    indexed = {}
    for table, records in rows.items():
        indexed[table] = {}
        for row in records:
            pair = row["label"].lower(), Decimal(str(row["mass"])) * (1000 if table == "Beta" else 1)
            assert indexed[table].setdefault(row["key"], pair) == pair
        assert len(indexed[table]) < len(records)
    left, right = (set(indexed[table]) for table in ("Alpha", "Beta"))
    assert len(left & right) / len(left | right) == 0.25
    assert all(indexed["Alpha"][key] == indexed["Beta"][key] for key in left & right)
    assert all(row["label"] == row["label"].lower() for row in rows["Beta"])
    style = chosen.removeprefix("case_")
    assert all(row["label"] == getattr(row["label"], style)() for row in rows["Alpha"])
    truth = json.loads((paths[0] / "private/ground_truth.json").read_text())
    assert {pair["join_type"] for pair in truth["pairs"]} >= {"unit_conversion", "case_normalization"}
    pair = next(pair for pair in truth["pairs"] if pair["source"]["column_ids"] == ["Alpha.label"])
    assert pair["kind"] == "analytical"
    assert pair["representations"]["source"]["selected"] == chosen
    assert pair["predicate"]["kind"] == "declared_case_normalization"
    case_matches = [(a, b) for a in rows["Alpha"] for b in rows["Beta"] if a["label"].casefold() == b["label"].casefold()]
    alignment = pair["observations"]["key_alignment"]
    assert alignment["missed_row_pairs"] == 0
    visible_differences = sum(a["key"] == b["key"] and a["label"] != b["label"] for a, b in case_matches)
    assert alignment["visible_different_recovered_row_pairs"] == visible_differences > 0
    assert alignment["extra_value_matches"] == sum(a["key"] != b["key"] for a, b in case_matches)

    forced_style = "case_title" if chosen == "case_upper" else "case_upper"
    forced = tmp_path / "forced_style"
    populate(data, results, reg, forced, row_count=20, scenario={"variations": {"Alpha.label": forced_style}})
    picked = json.loads((forced / "manifest.json").read_text())["variations"]["Alpha.label"]["selected"]
    assert picked == forced_style
    forced_rows = json.loads((forced / "rows.json").read_text(), parse_float=Decimal)
    assert forced_rows["Beta"] == rows["Beta"]
    assert forced_rows["Alpha"] == [
        dict(row, label=getattr(row["label"], forced_style.removeprefix("case_"))()) for row in rows["Alpha"]
    ]


def test_closed_weighted_joint_records_preserve_a_weak_association(tmp_path):
    data = bundle(["material", "finish"])
    records = [
        {"material": "glass", "finish": "clear"},
        {"material": "glass", "finish": "frosted"},
        {"material": "wood", "finish": "matte"},
        {"material": "wood", "finish": "glossy"},
    ]
    intent = {
        "resources": [{"id": "compatible_finishes", "fields": {"material": "string", "finish": "string"},
                       "domain": "closed", "examples": records, "estimated_size": 12,
                       "rationale": "A supplied subset of compatible choices"}],
        "columns": {f"{table}.{field}": {"kind": "vocabulary", "resource_id": "compatible_finishes",
                                       "field": field, "weights": [8, 2, 4, 0], "rationale": "Sample one joint record"}
                    for table in ("Alpha", "Beta") for field in ("material", "finish")},
        "relationships": [],
        "unresolved": [],
    }
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(intent), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    populate(data, results, reg, tmp_path / "population", row_count=100)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    allowed = {(row["material"], row["finish"]) for row in records[:3]}
    for table in rows:
        observed = [(row["material"], row["finish"]) for row in rows[table]]
        assert set(observed) == allowed
        assert observed.count(("glass", "clear")) > observed.count(("glass", "frosted"))
    truth = json.loads((tmp_path / "population/private/ground_truth.json").read_text())
    assert not truth["pairs"] and not truth["accepted_value_dependencies"]


def test_identifier_and_quantity_stay_generators_while_label_depends_on_code(tmp_path):
    data = bundle(["code", "label", "quantity", "label_copy", "optional_label"])
    for table in data.tables:
        next(c for c in table.columns if c.name == "quantity").dtype = "integer"
    intent = {
        "resources": [{"id": "labels", "fields": {"label": "string"}, "rationale": "Four valid classes",
                       "examples_complete": True, "examples": [{"label": label} for label in "ABCD"]}],
        "columns": {}, "relationships": [], "unresolved": [],
    }
    for table in ("Alpha", "Beta"):
        intent["columns"].update({
            f"{table}.code": {"kind": "independent", "method_id": "formatted_identifier",
                "parameters": {"alphabet": "0123456789", "width": 4, "prefix": "", "suffix": "", "start": 0},
                "rationale": "Generate an identifier"},
            f"{table}.quantity": {"kind": "independent", "method_id": "sample_integer",
                "parameters": {"min": 1, "max": 20}, "rationale": "Generate a count"},
            f"{table}.label": {"kind": "vocabulary", "resource_id": "labels", "field": "label",
                "sources": [{"attribute_ref": f"{table}.code"}], "role": "label", "rationale": "Code determines class"},
            f"{table}.label_copy": {"kind": "copy", "source": {"attribute_ref": f"{table}.label"},
                                    "rationale": "Repeat the canonical label"},
            f"{table}.optional_label": {"kind": "vocabulary", "resource_id": "labels", "field": "label",
                "null_rate": 0.5, "sources": [{"attribute_ref": f"{table}.code"}], "role": "label",
                "rationale": "The code fixes both the label and whether it is known"},
        })
    provider = live_response(intent)
    reg = registry(tmp_path)
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared", population_hints={"default_rows": 10})
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    resource = planner.shared_plan.resources[0]
    assert resource.field_intents == {"label": "categorical"}
    assert not planner.shared_plan.assignments
    assert all(any(op.kind == "determinant_sample" for op in result.proposal.dependencies) for result in results)
    inventory = json.loads((tmp_path / "planning/relationship_inventory.json").read_text())
    fixed = {entry["target"]: entry["sources"][0]["attribute_ref"]
             for entry in inventory["relationships"] if entry.get("dependency_type") == "functional"}
    assert fixed == {f"{table}.{field}": f"{table}.code"
                     for table in ("Alpha", "Beta") for field in ("label", "optional_label")}
    populate(data, results, reg, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    observed, optional = {}, {}
    for row in rows["Alpha"] + rows["Beta"]:
        assert observed.setdefault(row["code"], row["label"]) == row["label"]
        assert optional.setdefault(row["code"], row["optional_label"]) == row["optional_label"]
        assert row["optional_label"] in (None, row["label"])
        assert row["label_copy"] == row["label"]
        assert 1 <= row["quantity"] <= 20
    assert len(set(observed.values())) > 1
    assert None in optional.values() and any(value is not None for value in optional.values())
    truth = json.loads((tmp_path / "population/private/ground_truth.json").read_text())
    dependencies = [entry for entry in truth["accepted_value_dependencies"]
                    if entry["operation"]["kind"] == "determinant_sample"]
    assert len(dependencies) == 4
    assert all(entry["relationship_strength"] == "deterministic_declared_function" for entry in dependencies)


@pytest.mark.parametrize("declare_resource_dependencies", [True, False])
def test_declared_tuple_mappings_follow_composite_keys_and_chains(tmp_path, declare_resource_dependencies):
    data = bundle(["zone", "code", "label", "district", "tone"])
    data.tables[:] = data.tables[:1]
    records = [
        {"sector": "West", "marker": "A", "value": "Oak", "region": "One", "color": "Amber"},
        {"sector": "East", "marker": "A", "value": "Elm", "region": "Two", "color": "Blue"},
        {"sector": "West", "marker": "B", "value": "Ash", "region": "One", "color": "Green"},
    ]
    fields = {"zone": "sector", "code": "marker", "label": "value", "district": "region", "tone": "color"}
    rules = {
        "Alpha." + col: {"kind": "vocabulary", "resource_id": "typed_tuples", "role": "record",
                         "field": field, "rationale": "Use the declared tuple."}
        for col, field in fields.items()
    }
    for col, inputs in (("label", ["code", "zone"]), ("district", ["label"]), ("tone", ["zone", "code"])):
        rules["Alpha." + col]["sources"] = [{"attribute_ref": "Alpha." + key} for key in inputs]
    raw = {
        "resources": [{"id": "typed_tuples", "fields": dict.fromkeys(fields.values(), "string"),
                       "examples": records, "examples_complete": True, "rationale": "Declared mappings."}],
        "columns": rules, "relationships": [], "unresolved": [],
    }
    if declare_resource_dependencies:
        raw["resources"][0]["dependencies"] = {
            "value": ["sector", "marker"], "region": ["value"], "color": ["sector", "marker"],
        }
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(raw), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert planner.shared_fallback is None
    laws = {law.target: law for law in planner.shared_plan.decisions}
    assert laws["Alpha.label"].parameters["key_fields"] == ["marker", "sector"]
    assert [source.attribute_ref for source in laws["Alpha.label"].sources] == ["Alpha.code", "Alpha.zone"]
    assert laws["Alpha.district"].parameters["key_fields"] == ["value"]

    out = tmp_path / "population"
    populate(data, results, reg, out, row_count=40, chunk_size=5)
    rows = json.loads((out / "rows.json").read_text())["Alpha"]
    expected = {(row["sector"], row["marker"]): (row["value"], row["region"], row["color"]) for row in records}
    assert len({(row["zone"], row["code"]) for row in rows}) == len(records)
    for row in rows:
        assert (row["label"], row["district"], row["tone"]) == expected[row["zone"], row["code"]]


@pytest.mark.parametrize("domain", ["open", "closed"])
def test_detached_keys_keep_supplied_tuples_and_follow_the_domain_policy(tmp_path, domain):
    data = bundle(["external", "output", "companion"])
    data.tables[:] = data.tables[:1]
    source = {"attribute_ref": "Alpha.external", "role": "key"}
    pool = [{"key": "Known", "value": "Gold", "code": "G"},
            {"key": "Other", "value": "Blue", "code": "B"}]
    raw = {"resources": [{"id": "book", "fields": dict.fromkeys(pool[0], "string"),
                          "domain": domain, "estimated_size": 2, "examples": pool, "rationale": "Supplied key pairs.",
                          "dependencies": {"value": ["key"], "code": ["key"]}}],
           "columns": {"Alpha.external": {"kind": "independent", "method_id": "sample_categorical",
               "parameters": {"values": ["Known", "Novel"], "weights": [1, 1]}, "rationale": "Independent keys."}},
           "relationships": [], "unresolved": []}
    raw["columns"].update({
        "Alpha." + name: {"kind": "vocabulary", "resource_id": "book", "field": field,
                         "sources": [source], "rationale": "Apply the key mapping."}
        for name, field in (("output", "value"), ("companion", "code"))
    })
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(raw), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    out = tmp_path / "population"
    if domain == "closed":
        with pytest.raises(ValueError, match="missing key.*Novel.*closed determinant"):
            populate(data, results, reg, out, row_count=40, chunk_size=3)
        return
    for chunk in (3, 11):
        populate(data, results, reg, tmp_path / str(chunk), row_count=40, chunk_size=chunk)
    first = (tmp_path / "3" / "rows.json").read_bytes()
    assert first == (tmp_path / "11" / "rows.json").read_bytes()
    rows = json.loads(first)["Alpha"]
    observed = {key: {(row["output"], row["companion"]) for row in rows if row["external"] == key}
                for key in ("Known", "Novel")}
    assert observed["Known"] == {("Gold", "G")}
    assert len(observed["Novel"]) == 1
    assert observed["Novel"] <= {(row["value"], row["code"]) for row in pool}


def test_overlap_sizes_respect_unique_count_and_finite_support():
    assert _overlap_sizes(10, 10, 16, "jaccard", 0.25, 0, minimum_left=10) == (10, 10)
    with pytest.raises(ValueError, match="infeasible"):
        _overlap_sizes(10, 10, 15, "jaccard", 0.25, 0, minimum_left=10, minimum_right=10)
    assert _overlap_sizes(10, 10, 8, "target_containment", 0.25, 0) == (2, 8)


def test_unique_aggregate_path_is_compiled(tmp_path):
    from tests.test_shared_executable_interface import example
    data, intent = example()
    intent.pop("version")
    intent.pop("column_reviews")
    intent.pop("assignments")
    intent["columns"] = {item.pop("target"): item for item in intent.pop("decisions")}
    aggregate = next(item for item in intent["columns"].values() if item["kind"] == "aggregate")
    expected_path = aggregate.pop("group_path")
    provider = live_response(intent)
    planner = Planner(registry(tmp_path), provider, tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    decision = next(d for d in planner.shared_plan.decisions if d.kind == "aggregate")
    assert decision.group_path == expected_path
    assert len(provider.requests) == 1


def test_formula_and_aggregate_are_distinct_model_laws(tmp_path):
    from copy import deepcopy
    from jsonschema import Draft202012Validator
    from contracts.models import Identity, InputColumn
    from contracts.shared_intent import intent_schema
    from tests.test_shared_executable_interface import example

    data, _ = example()
    data.tables[0].columns.append(InputColumn("Readings.extended", "extended", "decimal",
                                             Identity("urn:Readings", "urn:extended")))
    routes = {"direct": {"from_table": "Readings", "to_table": "Links", "fk_handles": ["Readings.link"]},
              "summary": {"from_table": "Readings", "to_table": "Summaries", "fk_handles": ["Readings.link", "Links.summary"]}}
    schema = intent_schema(registry(tmp_path), data, routes)
    check = Draft202012Validator(schema)
    payload = {"resources": [], "columns": {}, "relationships": [], "unresolved": []}
    source = [{"attribute_ref": "Readings.quantity"}]
    valid = {"kind": "formula", "rationale": "Arithmetic on one row.", "sources": source,
             "expression": {"op": "multiply", "args": [{"column": "Readings.quantity"},
                 {"op": "add", "args": [1, {"literal": "2"}]}]}}
    payload["columns"]["Readings.extended"] = valid
    assert check.is_valid(payload)
    for expr in ({"op": "*", "args": []}, {"op": "aggregate", "args": [{"op": "sum", "args": []}]},
                 {"op": "multiply", "args": []}):
        payload["columns"]["Readings.extended"] = {**valid, "expression": expr}
        assert not check.is_valid(payload)
    payload["columns"] = {"Summaries.result": valid}
    assert not check.is_valid(payload)  # A summary row cannot read a child as a scalar.
    aggregate = {"kind": "aggregate", "rationale": "Summarize related source rows.", "sources": source,
                 "parameters": {"function": "sum"}, "group_path": ["Readings.link", "Links.summary"]}
    payload["columns"]["Summaries.result"] = aggregate
    assert check.is_valid(payload)
    payload["columns"]["Summaries.result"] = deepcopy(aggregate)
    payload["columns"]["Summaries.result"]["group_path"] = ["Links.summary"]
    assert not check.is_valid(payload)


def test_model_cannot_assign_a_structural_column_repeat_a_law_or_copy_itself(tmp_path):
    data = bundle(["label", "other_label"])
    raw = '{"resources":[],"columns":{"Alpha.id":{}},"relationships":[],"unresolved":[]}'
    policy = GenerationPolicy(allow_model_defaults=False)
    planner = Planner(registry(tmp_path), live_response(raw), tmp_path / "planning", policy, planning_mode="shared")
    with pytest.raises(ValueError, match="Alpha.id"):
        planner.plan_shared(data)
    duplicate = '{"resources":[],"columns":{"Alpha.label":{},"Alpha.label":{}},"relationships":[],"unresolved":[]}'
    planner = Planner(registry(tmp_path), live_response(duplicate), tmp_path / "duplicate", planning_mode="shared")
    with pytest.raises(ValueError, match="Duplicate key.*Alpha.label"):
        planner.plan_shared(data)
    intent = {"resources": [], "columns": {"Alpha.label": {
        "kind": "copy", "source": {"attribute_ref": "Alpha.label"}, "rationale": "Attempt to copy itself."}},
        "relationships": [], "unresolved": []}
    planner = Planner(registry(tmp_path), live_response(intent), tmp_path / "self_copy", policy, planning_mode="shared")
    with pytest.raises(ValueError, match="Alpha.label"):
        planner.plan_shared(data)


def test_partial_shared_proposal_retains_executable_rules_and_marks_defaults(tmp_path):
    data = bundle(["amount", "doubled", "label"])
    for table in data.tables:
        for column in table.columns:
            if column.name in ("amount", "doubled"):
                column.dtype = "integer"
    intent = {
        "resources": [], "relationships": [{"kind": "value_overlap", "source": "Alpha.label",
            "target": "Beta.label", "metric": "jaccard", "target_overlap": 0.5, "tolerance": 0,
            "rationale": "Missing vocabulary wiring."}],
        "unresolved": ["The label dependency is unclear."],
        "columns": {
            "Alpha.amount": {"kind": "independent", "method_id": "sample_integer",
                             "parameters": {"min": 7, "max": 7}, "rationale": "Fixed input amount."},
            "Alpha.doubled": {"kind": "formula", "sources": [{"attribute_ref": "Alpha.amount"}],
                              "expression": {"op": "multiply", "args": [{"column": "Alpha.amount"}, {"literal": 2}]},
                              "rationale": "Derive from the selected amount."},
            "Alpha.label": {"kind": "copy", "source": {"attribute_ref": "Alpha.label"},
                            "rationale": "Unusable self-copy."},
            "Beta.amount": {"kind": "independent", "method_id": "sample_integer",
                            "parameters": {"min": 9, "max": 2}, "rationale": "Inverted bounds."},
        },
    }
    reg = registry(tmp_path)
    provider = live_response(intent)
    out = tmp_path / "planning"
    planner = Planner(reg, provider, out, planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert len(provider.requests) == 1
    provenance = json.loads((out / "shared_plan_provenance.json").read_text())["model_fallback"]
    assert set(provenance["defaulted_columns"]) == {"Alpha.label", "Beta.amount", "Beta.doubled", "Beta.label"}
    assert provenance["defaulted_columns"]["Alpha.label"] == "self-copy"
    assert any(item["section"] == "relationships" for item in provenance["omitted_model_items"])
    assert json.loads((out / "shared_intent.json").read_text()) == intent
    alpha = results[0].proposal
    by_column = {b.column_id: reg.get(b.contract) for b in alpha.bindings}
    assert by_column["Alpha.label"].evidence.origin == "policy_default"
    assert by_column["Alpha.amount"].evidence.origin == "llm_proposed"
    populate(data, results, reg, tmp_path / "population", row_count=5)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    assert all(row["amount"] == 7 and row["doubled"] == 14 for row in rows["Alpha"])


@pytest.mark.parametrize("names", [
    ("Wells", "Inspections", "Depth", "Recorded", "Depth cm", "Follow-up"),
    ("R", "S", "v1", "v2", "v3", "v4"),
])
def test_shared_dependency_rules_use_units_and_date_paths_under_renaming(tmp_path, names):
    first, second, depth, when, converted, followup = names
    data = bundle([])
    parent, child = data.tables
    parent.name, child.name = first, second
    unit_evidence = Evidence("schema_explicit", "test measurement units")
    parent.columns += [
        InputColumn("depth", depth, "decimal", Identity("urn:well", "urn:depth"),
                    facts=[Fact("unit", "m", unit_evidence)]),
        InputColumn("when", when, "date", Identity("urn:well", "urn:recorded")),
    ]
    child.columns += [
        InputColumn("parent", "related", "integer", parent.columns[0].identity, entity_path=["urn:link"],
                    foreign_table=parent.id, foreign_column=parent.columns[0].id),
        InputColumn("converted", converted, "decimal", Identity("urn:inspection", "urn:depth_cm"),
                    facts=[Fact("unit", "cm", unit_evidence)]),
        InputColumn("followup", followup, "date", Identity("urn:inspection", "urn:follow_up")),
    ]
    source = first + "." + depth
    target = second + "." + converted
    intent = {"resources": [], "relationships": [], "unresolved": [], "columns": {
        source: {"kind": "independent", "method_id": "sample_decimal",
                 "parameters": {"min": 1.25, "max": 1.25, "scale": 2}, "rationale": "Synthetic measurement."},
        first + "." + when: {"kind": "independent", "method_id": "sample_date",
            "parameters": {"start": "2023-02-01", "end": "2023-02-01"}, "rationale": "Observation date."},
        target: {"kind": "formula", "sources": [{"attribute_ref": source}],
                 "expression": {"op": "multiply", "args": [{"column": source}, {"literal": 100}]},
                 "rationale": "Express the linked measurement in centimeters."},
        second + "." + followup: {"kind": "dependent_date", "sources": [{"attribute_ref": first + "." + when}],
            "parameters": {"start": "2023-02-01", "end": "2023-02-02", "min_days": 1},
            "rationale": "The follow-up occurs after the observation."},
    }}
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(intent), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    populate(data, results, reg, tmp_path / "population", row_count=3)
    rows = json.loads((tmp_path / "population/rows.json").read_text())[second]
    assert all(Decimal(row[converted]) == 125 and row[followup] == "2023-02-02" for row in rows)

    wrong = deepcopy(intent)
    wrong["columns"][target] = {"kind": "copy", "source": {"attribute_ref": source},
                                "rationale": "An invalid raw copy of a different unit."}
    isolated = tmp_path / "rejected"
    planner = Planner(registry(isolated), live_response(wrong), isolated, GenerationPolicy(allow_model_defaults=False),
                      planning_mode="shared")
    last = planner.plan_bundle(data)[-1]
    assert not last.validation.executable and any(issue.code == "copy_unit_mismatch" for issue in last.validation.issues)


def test_ranked_rules_use_exact_then_conditional_then_model_backup(tmp_path):
    data = bundle(["start", "exact", "conditional", "backup"])
    columns = {}
    for table in data.tables:
        for column in table.columns[1:]:
            column.dtype = "date"
            day = "2023-01-01" if column.name == "start" else "2023-02-01"
            columns[table.name + "." + column.name] = {
                "kind": "independent", "method_id": "sample_date",
                "parameters": {"start": day, "end": day}, "rationale": "Backup generator."}
    conditional = {"kind": "dependent_date", "sources": [{"attribute_ref": "Alpha.start"}],
                   "parameters": {"start": "2023-01-02", "end": "2023-01-02", "min_days": 1},
                   "rationale": "Sample after the source."}
    exact = {"kind": "copy", "source": {"attribute_ref": "Alpha.start"}, "rationale": "Copy the same event date."}
    unreachable = {"kind": "copy", "source": {"attribute_ref": "Beta.start"},
                   "rationale": "This value has no source relationship path."}
    raw = {"resources": [], "relationships": [], "unresolved": [], "columns": columns,
           "preferred_rules": {"Alpha.exact": [conditional, exact], "Alpha.conditional": [unreachable, conditional],
                               "Alpha.backup": [unreachable]}}
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(raw), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    selection = planner.shared_rule_selection
    assert selection["missing_independent_backups"] == []
    assert selection["targets"]["Alpha.exact"]["law"]["kind"] == "copy"
    assert selection["targets"]["Alpha.conditional"]["law"]["kind"] == "dependent_date"
    assert selection["targets"]["Alpha.backup"]["selected"] == "model_backup"
    assert not planner.shared_fallback["defaulted_columns"]
    populate(data, results, reg, tmp_path / "population", row_count=3)
    rows = json.loads((tmp_path / "population/rows.json").read_text())["Alpha"]
    assert all(row["exact"] == "2023-01-01" and row["conditional"] == "2023-01-02"
               and row["backup"] == "2023-02-01" for row in rows)


def test_typed_domains_constrain_canonical_values_before_rendering(tmp_path):
    data = bundle([])
    fields = [
        ("mass", "decimal", "sample_decimal", {"min": 0, "max": 2000, "scale": 2}),
        ("count", "integer", "sample_integer", {"min": 0, "max": 20}),
        ("day", "date", "sample_date", {"start": "2023-01-01", "end": "2023-01-31"}),
        ("approved", "boolean", "sample_boolean", {"probability_true": 0.5}),
        ("label", "string", "sample_categorical", {"values": ["Blue", "Red"], "weights": [1, 1]}),
        ("calculated", "decimal", "sample_decimal", {"min": 0, "max": 10, "scale": 2}),
    ]
    data.tables[0].columns.extend(InputColumn("Alpha." + name, name, dtype, Identity("urn:Alpha", "urn:" + name))
                                  for name, dtype, _, _ in fields)
    intent = {
        "resources": [], "relationships": [], "unresolved": [],
        "columns": {"Alpha." + name: {"kind": "independent", "method_id": method, "parameters": params,
                                     "rationale": "Synthetic input."} for name, _, method, params in fields},
        "value_domains": {"Alpha.mass": {"min": 1500, "max": 1500, "unit": "g"},
                          "Alpha.count": {"min": 2, "max": 4},
                          "Alpha.day": {"min": "2023-01-12", "max": "2023-01-12"},
                          "Alpha.approved": {"enum": [True]}, "Alpha.label": {"enum": ["Blue"]}},
        "preferred_rules": {"Alpha.calculated": [{
            "kind": "formula", "sources": [{"attribute_ref": "Alpha.mass"}],
            "expression": {"op": "multiply", "args": [{"column": "Alpha.mass"}, {"literal": 2}]},
            "rationale": "Consume the canonical measurement."}]},
        "representations": {"Alpha.mass": {"kind": "unit", "output_unit": "kg", "scale": 3},
                            "Alpha.label": {"kind": "mapping", "mapping": {"Blue": "Bleu"}},
                            "Alpha.count": {"kind": "case", "case": "upper"}},
    }
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(intent), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert planner.shared_plan.value_domains == intent["value_domains"]
    assert set(planner.shared_plan.representations) == {"Alpha.mass", "Alpha.label"}
    assert any(item.get("target") == "Alpha.count" and item["section"] == "representations"
               for item in planner.shared_fallback["omitted_model_items"])
    populate(data, results, reg, tmp_path / "population", row_count=10)
    rows = json.loads((tmp_path / "population/rows.json").read_text())["Alpha"]
    assert all(Decimal(row["mass"]) == Decimal("1.5") and Decimal(row["calculated"]) == 3000 for row in rows)
    assert all(2 <= row["count"] <= 4 and row["day"] == "2023-01-12"
               and row["approved"] is True and row["label"] == "Bleu" for row in rows)


def test_compatible_keyed_copy_and_domain_survive_an_unrelated_structural_conflict(tmp_path):
    data = bundle(["label"])
    parent, child = data.tables
    child.columns.append(InputColumn("Beta.owner", "owner", "integer", parent.columns[0].identity,
        entity_path=["urn:owner"], foreign_table=parent.id, foreign_column=parent.columns[0].id))
    vocabulary = {"resource_id": "labels", "field": "text"}
    intent = {
        "resources": [{"id": "labels", "fields": {"text": "string"}, "rationale": "Shared synthetic labels.",
                       "examples_complete": True, "examples": [{"text": "Amber"}, {"text": "Azure"}]}],
        "columns": {target: {"kind": "independent", "method_id": "synthetic_name",
                             "parameters": {"prefix": "Backup"}, "rationale": "Backup."}
                    for target in ("Alpha.label", "Beta.label")},
        "preferred_rules": {
            "Alpha.label": [{"kind": "vocabulary", **vocabulary, "rationale": "Sample the owner's label."}],
            "Beta.label": [{"kind": "copy", "source": {"attribute_ref": "Alpha.label"},
                            "rationale": "Use the referenced owner's label."}],
        },
        "relationships": [
            {"kind": "keyed_reuse", "source": "Alpha.label", "target": "Beta.label",
             "source_key": "Alpha.id", "target_key": "Beta.owner", "vocabulary": vocabulary,
             "rationale": "Align labels by ownership."},
            {"kind": "keyed_reuse", "source": "Alpha.id", "target": "Beta.owner",
             "source_key": "Alpha.id", "target_key": "Beta.owner", "vocabulary": vocabulary,
             "rationale": "Invalid override of structural identifiers."},
        ],
        "representations": {"Beta.label": {"kind": "method", "method_id": "render_case",
                                            "method_version": "1", "parameters": {"case": "upper"}}},
        "unresolved": [],
    }
    reg = registry(tmp_path)
    planner = Planner(reg, live_response(intent), tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert [r.id for r in planner.shared_plan.resources] == ["labels"]
    assert [r.target for r in planner.shared_plan.relationships] == ["Beta.label"]
    selection = planner.shared_rule_selection["targets"]["Beta.label"]
    assert selection["selected"] == "relationship_keyed_reuse"
    assert selection["law"]["kind"] == "copy"
    assert selection["canonical_sampler"]["resource_id"] == "labels"
    assert any(item["section"] == "relationships" and "structural" in item["reason"]
               for item in planner.shared_fallback["omitted_model_items"])
    populate(data, results, reg, tmp_path / "population", row_counts={"Alpha": 3, "Beta": 8})
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    labels = {row["id"]: row["label"] for row in rows["Alpha"]}
    assert all(row["label"] == labels[row["owner"]].upper() for row in rows["Beta"])


@pytest.mark.parametrize("use_backups", [True, False])
def test_recovery_reuses_shared_canonical_contract(tmp_path, use_backups):
    data = bundle(["label"])
    parent, child = data.tables
    child.columns[1].identity = parent.columns[1].identity = Identity("urn:shared", "urn:label")
    child.columns.extend([
        InputColumn("Beta.owner", "owner", "integer", parent.columns[0].identity,
                    entity_path=["urn:owner"], foreign_table=parent.id, foreign_column=parent.columns[0].id),
        InputColumn("Beta.code", "code", "string", Identity("urn:Beta", "urn:code")),
    ])
    backup = {"kind": "independent", "method_id": "sample_categorical",
              "parameters": {"values": ["Z"], "weights": [1]}, "rationale": "Backup code."}
    raw = {"columns": {}, "resources": [], "relationships": [], "unresolved": []}
    if use_backups:
        raw["columns"]["Beta.code"] = backup
        raw["preferred_rules"] = {"Beta.code": [{"kind": "copy", "source": {"attribute_ref": "Alpha.code"},
                                                  "rationale": "Unknown source column."}]}
        raw["resources"] = [{"id": "labels", "fields": {"value": "string"}, "rationale": "Synthetic labels.",
                             "examples_complete": True, "examples": [{"value": "Amber"}, {"value": "Blue"}]}]
        raw["relationships"] = [{"kind": "keyed_reuse", "source": "Alpha.label", "target": "Beta.label",
                                  "source_key": "Alpha.id", "target_key": "Beta.owner", "rationale": "Use owner label.",
                                  "vocabulary": {"resource_id": "labels", "field": "value"}}]
    reg = registry(tmp_path)
    provider = live_response(raw)
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results)
    assert len(provider.requests) == 1
    bindings = {b.column_id: b.contract for r in results for b in r.proposal.bindings}
    assert bindings["Alpha.label"] == bindings["Beta.label"]
    assert sum(d.id == bindings["Alpha.label"].id for r in results for d in r.proposal.definitions) == 1
    report = populate(data, results, reg, tmp_path / "population", row_count=4)
    defaults = planner.shared_fallback["defaulted_columns"]
    if use_backups:
        assert not defaults
        assert planner.shared_rule_selection["targets"]["Beta.code"]["selected"] == "model_backup"
        assert any(c["kind"] == "keyed_reuse" and c["passed"] for c in report["shared_checks"])
    else:
        assert set(defaults) == {"Alpha.label", "Beta.code"}
        assert next(r for r in planner.shared_plan.column_reviews if r.target == "Beta.label").disposition == "inherited"
        assert not planner.shared_plan.relationships
