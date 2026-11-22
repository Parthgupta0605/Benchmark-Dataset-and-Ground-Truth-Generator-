"""Generic whole-schema resource/overlap/keyed-reuse acceptance tests; no live model."""
from copy import deepcopy
from dataclasses import asdict
import csv
import json
import sqlite3

import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.models import Evidence, Identity, InputBundle, InputColumn, InputTable, OntologyContext, to_json
from contracts.population import populate
from contracts.shared_models import (Vocabulary, SharedPlan, ResourceAssignment,
    ColumnRelationship, SharedRendering)
from contracts.shared_planning import validate_shared
from contracts.vocabularies import record_at, capacity

EV = Evidence("llm_proposed", "offline-reviewed-fixture", "Explicit synthetic resource, not factual population data")


def bundle(fields):
    tables = []
    for name in ("Alpha", "Beta"):
        columns = [InputColumn(name + ".id", "id", "integer", Identity("urn:" + name, "urn:" + name + ":id"), primary_key=True)]
        columns.extend(InputColumn(name + "." + field, field, "string", Identity("urn:" + name, "urn:" + field)) for field in fields)
        tables.append(InputTable(name, name, ["urn:" + name], columns))
    return InputBundle(OntologyContext("synthetic:test", "shared-test-v1"), tables)


def registry(tmp_path):
    value = Registry(tmp_path / "registry.json")
    install_builtins(value)
    return value


def plan_and_run(tmp_path, data, shared, *, chunk=3, rows=None, provider=None):
    reg = registry(tmp_path)
    provider = provider or FakeAdapter([to_json(shared)])
    planner = Planner(reg, provider, tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results), [asdict(r.validation) for r in results]
    report = populate(data, results, reg, tmp_path / "population", row_counts=rows or {"Alpha": 12, "Beta": 18}, chunk_size=chunk, seed=93)
    output = {}
    for table in data.tables:
        path = tmp_path / "population" / "tables" / (table.id + ".csv")
        output[table.id] = list(csv.DictReader(path.open()))
    return reg, planner, results, report, output


def overlap_fixture():
    data = bundle(["code", "locality", "region"])
    resource = Vocabulary("locations", "1", {"code": "string", "locality": "string", "region": "string"}, EV,
        records=[{"code": str(i).zfill(5), "locality": "Locality " + str(i // 2), "region": "Region " + str(i // 4)} for i in range(8)],
        dependencies={"locality": ["code"], "region": ["locality"]})
    assignments = [ResourceAssignment(name + "." + field, "locations", "1", field, "Select compatible fields from one shared location record",
        group="location", anchor=(field == "code")) for name in ("Alpha", "Beta") for field in resource.fields]
    rel = ColumnRelationship("co-location", "value_overlap", "Alpha.code", "Beta.code", "A hypothetical partial common area coverage",
        source_distinct=4, target_distinct=6, target_overlap=0.25, tolerance=0)
    return data, SharedPlan([resource], assignments, [rel], assumptions=["Coverage and records are synthetic."])


def keyed_fixture():
    data = bundle(["key", "label"])
    keys = Vocabulary("keys", "1", {"key": "string"}, EV, records=[{"key": "K" + str(i)} for i in range(4)])
    labels = Vocabulary("labels", "1", {"label": "string"}, EV, kind="composition",
        components={"first": ["Mira", "Nora", "Lena"], "last": ["Stone", "Vale", "Reed"]},
        template="{first} {last}", suffix_capacity=50)
    assignments = [ResourceAssignment(name + ".key", "keys", "1", "key", "Shared key vocabulary with independently assigned rows", group="keys", anchor=True) for name in ("Alpha", "Beta")]
    assignments.append(ResourceAssignment("Alpha.label", "labels", "1", "label", "Assign a compositional label once per business key", group="labels", anchor=True))
    relationships = [ColumnRelationship("key-coverage", "value_overlap", "Alpha.key", "Beta.key", "Full key coverage", source_distinct=4, target_distinct=4, target_overlap=1),
        ColumnRelationship("aligned-label", "keyed_reuse", "Alpha.label", "Beta.label", "Both occurrences describe the same key-owned label",
            source_key="Alpha.key", target_key="Beta.key", rendering=SharedRendering("case", case="upper"))]
    return data, SharedPlan([keys, labels], assignments, relationships, assumptions=["Keys and composed labels are synthetic."])


def test_controlled_overlap_and_structured_fields_end_to_end(tmp_path):
    data, shared = overlap_fixture()
    provider = FakeAdapter([to_json(shared)])
    reg, planner, results, report, rows = plan_and_run(tmp_path, data, shared, provider=provider)
    assert len(provider.requests) == 1  # one schema decision; no per-column model calls
    assert len(reg.data.vocabularies) == 1
    a, b = ({row["code"] for row in rows[t]} for t in ("Alpha", "Beta"))
    assert (len(a), len(b), len(a & b), len(a | b)) == (4, 6, 2, 8)
    assert len(a & b) / len(a | b) == 0.25
    by_code = [{row["code"]: (row["locality"], row["region"]) for row in rows[t]} for t in ("Alpha", "Beta")]
    assert all(by_code[0][code] == by_code[1][code] for code in a & b)
    allowed = {(r["code"], r["locality"], r["region"]) for r in shared.resources[0].records}
    assert all((r["code"], r["locality"], r["region"]) in allowed for table in rows.values() for r in table)
    assert all(check["passed"] for check in report["shared_checks"])
    gt = json.loads((tmp_path / "population/private/ground_truth.json").read_text())
    assert len(gt["pairs"]) == 2 and all(p["kind"] == "analytical" for p in gt["pairs"])
    assert all(p["observations"]["entity_lineage"]["status"] == "not_implied_by_property_alone" for p in gt["pairs"])
    compiled = json.loads((tmp_path / "planning/generation_groups.json").read_text())
    alpha_group = next(g for g in compiled if "Alpha.code" in g["outputs"])
    assert alpha_group["anchor_columns"] == ["Alpha.code"]
    again = Planner(Registry(tmp_path / "registry.json"), FakeAdapter([]), tmp_path / "planning", planning_mode="shared")
    assert all(r.cache_hit for r in again.plan_bundle(data))


def test_keyed_reuse_and_location_overlap_coexist_without_mixing_groups(tmp_path):
    data, shared = keyed_fixture()
    location_data, location_plan = overlap_fixture()
    for table, location_table in zip(data.tables, location_data.tables):
        table.columns.extend(column for column in location_table.columns if column.id != table.id + ".id")
    shared.resources.extend(location_plan.resources)
    shared.assignments.extend(location_plan.assignments)
    shared.relationships.extend(location_plan.relationships)

    _, _, _, report, rows = plan_and_run(tmp_path, data, shared)
    names = {row["key"]: row["label"] for row in rows["Alpha"]}
    assert all(row["label"] == names[row["key"]].upper() for row in rows["Beta"])
    a, b = ({row["code"] for row in rows[table]} for table in ("Alpha", "Beta"))
    assert len(a & b) / len(a | b) == 0.25
    locations = [{row["code"]: (row["locality"], row["region"]) for row in rows[table]} for table in ("Alpha", "Beta")]
    assert all(locations[0][code] == locations[1][code] for code in a & b)
    assert any(check["kind"] == "keyed_reuse" and check["passed"] for check in report["shared_checks"])
    assert all(check["passed"] for check in report["shared_checks"])


def test_value_overlap_requires_anchor_declarations():
    data, shared = overlap_fixture()
    shared.assignments[0].anchor = False
    shared.assignments[1].anchor = True
    with pytest.raises(ValueError, match="declared anchors"):
        validate_shared(data, shared, Registry())


def test_version_three_anchor_error_names_the_unanchored_fields():
    data, shared = overlap_fixture()
    for assignment in shared.assignments:
        if assignment.target.startswith("Alpha."):
            assignment.anchor = False
    with pytest.raises(ValueError, match="Alpha.code"):
        validate_shared(data, shared, Registry())


def test_required_value_overlap_scenario_is_enforced():
    data, shared = overlap_fixture()
    requirement = {
        "source": "Alpha.code",
        "target": "Beta.code",
        "metric": "jaccard",
        "target_overlap": 0.25,
        "tolerance": 0,
    }
    validate_shared(data, shared, Registry(), population_hints={"required_value_overlaps": [requirement]})
    shared.relationships.clear()
    with pytest.raises(ValueError, match="Missing exactly one required value_overlap"):
        validate_shared(data, shared, Registry(), population_hints={"required_value_overlaps": [requirement]})
    data, shared = overlap_fixture()
    requirement["target_overlap"] = 0.3
    with pytest.raises(ValueError, match="Required value_overlap target/metric/tolerance differs"):
        validate_shared(data, shared, Registry(), population_hints={"required_value_overlaps": [requirement]})


def test_keyed_reuse_ignores_local_ordinals_and_preserves_canonical_values(tmp_path):
    data, shared = keyed_fixture()
    reg, _, _, report, rows = plan_and_run(tmp_path, data, shared)
    source = {}
    for row in rows["Alpha"]:
        assert row["label"] == source.setdefault(row["key"], row["label"])
    assert len(source) == 4
    assert any(a["key"] != b["key"] for a, b in zip(rows["Alpha"], rows["Beta"]))
    assert all(row["label"] == source[row["key"]].upper() for row in rows["Beta"])
    with sqlite3.connect(tmp_path / "population/private/canonical.sqlite3") as db:
        canonical = [json.loads(row[0]) for row in db.execute("SELECT canonical FROM rows WHERE tab='Beta'")]
    assert all(row["Beta.label"] == source[row["Beta.key"]] for row in canonical)
    assert any(c["kind"] == "keyed_reuse" and c["passed"] for c in report["shared_checks"])
    gt = json.loads((tmp_path / "population/private/ground_truth.json").read_text())
    pair = next(p for p in gt["pairs"] if p["relationship_id"] == "aligned-label")
    assert pair["join_type"] == "case_normalization"
    assert pair["observations"]["declared_visible_predicate"]["status"] == "measured"
    assert pair["observations"]["key_alignment"]["missed_row_pairs"] == 0
    resource = reg.vocabulary("labels", "1")
    assert capacity(resource) == 450
    assert len({record_at(resource, i)["label"] for i in range(capacity(resource))}) == 450


@pytest.mark.parametrize("fixture", [overlap_fixture, keyed_fixture])
def test_chunk_invariance(fixture, tmp_path):
    data, shared = fixture()
    first = plan_and_run(tmp_path / "small", data, shared, chunk=1)
    second = plan_and_run(tmp_path / "large", data, shared, chunk=19)
    assert first[-1] == second[-1]
    assert first[-2]["shared_checks"] == second[-2]["shared_checks"]


def test_resource_dependencies_and_immutability_are_enforced(tmp_path):
    data, shared = overlap_fixture()
    reg = registry(tmp_path)
    reg.add_vocabulary(shared.resources[0])
    changed = deepcopy(shared.resources[0])
    changed.records[0]["region"] = "different"
    with pytest.raises(ValueError, match="dependency"):
        reg.add_vocabulary(changed)
    changed = deepcopy(shared.resources[0])
    changed.evidence = Evidence("llm_proposed", "changed", "Different content requires a new version")
    with pytest.raises(ValueError, match="Immutable"):
        reg.add_vocabulary(changed)


@pytest.mark.parametrize("change,match", [
    (lambda p: setattr(p.relationships[0], "target_overlap", 0.3), "infeasible"),
    (lambda p: setattr(p.relationships[0], "source_distinct", 9), "insufficient"),
    (lambda p: setattr(p.assignments[0], "null_rate", 0.1), "nonnull"),
    (lambda p: setattr(p.relationships[0], "target", "Unknown.value"), "endpoints"),
])
def test_invalid_overlap_intentions_fail_before_population(change, match, tmp_path):
    data, shared = overlap_fixture()
    change(shared)
    with pytest.raises(ValueError, match=match):
        validate_shared(data, shared, registry(tmp_path))


def test_insufficient_rows_do_not_publish_partial_population(tmp_path):
    data, shared = overlap_fixture()
    reg = registry(tmp_path)
    planner = Planner(reg, None, tmp_path / "planning", planning_mode="shared", shared_plan=shared)
    results = planner.plan_bundle(data)
    with pytest.raises(ValueError, match="Too few entity rows"):
        populate(data, results, reg, tmp_path / "population", row_counts={"Alpha": 2, "Beta": 8})
    assert not (tmp_path / "population").exists()


def test_equivalent_target_cannot_have_a_conflicting_generation_law(tmp_path):
    data, shared = keyed_fixture()
    alternative = deepcopy(shared.resources[1])
    alternative.id = "different-labels"
    shared.resources.append(alternative)
    shared.assignments.append(ResourceAssignment("Beta.label", "different-labels", "1", "label", "Conflicting independent target", group="labels", anchor=True))
    with pytest.raises(ValueError, match="incompatible"):
        validate_shared(data, shared, registry(tmp_path))


def test_partial_shared_plan_leaves_other_laws_to_normal_semantic_planning(tmp_path):
    from jsonschema import Draft202012Validator, validate
    data, shared = overlap_fixture()
    for table in data.tables:
        table.columns.append(InputColumn(table.id + ".amount", "amount", "integer", Identity("urn:" + table.id, "urn:amount")))
    def respond(request):
        Draft202012Validator.check_schema(request.response_schema)
        if "attribute_handles" in request.payload:
            value = asdict(shared)
            from contracts.vocabulary_preparation import resource_description
            value["resources"] = [resource_description(resource) for resource in shared.resources]
            for relation in value["relationships"]:
                for key in ("source_key_path", "target_key_path", "alignment_target"):
                    relation.pop(key, None)
        else:
            assert len(request.payload["targets"]) == 1
            target = request.payload["targets"][0]["target"]
            value = {"decisions": [{"target": target, "kind": "independent", "rationale": "An illustrative bounded count law",
                "method_id": "sample_integer", "parameters": {"min": 1, "max": 9}}]}
        validate(value, request.response_schema)
        return to_json(value)
    provider = FakeAdapter(respond)
    reg = registry(tmp_path)
    planner = Planner(reg, provider, tmp_path / "planning", shared_plan=shared)
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results)
    populate(data, results, reg, tmp_path / "population", row_count=12)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    assert len(provider.requests) == 2  # Explicitly supplied legacy partial plan remains supported.
    assert all(1 <= int(r["amount"]) <= 9 for table in rows.values() for r in table)


def test_existing_resources_are_referenced_without_redeclaring_them(tmp_path):
    data, shared = overlap_fixture()
    reg = registry(tmp_path)
    reg.add_vocabulary(shared.resources[0])
    shared.resources = []
    planner = Planner(reg, None, tmp_path / "planning", planning_mode="shared", shared_plan=shared)
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results)
    report = populate(data, results, reg, tmp_path / "population", row_counts={"Alpha": 10, "Beta": 12})
    assert all(c["passed"] for c in report["shared_checks"])
    # A new planning directory can reuse accepted immutable contracts too.
    another = Planner(reg, None, tmp_path / "another", planning_mode="shared", shared_plan=shared)
    assert all(r.validation.executable for r in another.plan_bundle(data))


def test_missing_aligned_key_fails_without_publishing(tmp_path):
    data, shared = keyed_fixture()
    shared.relationships.pop(0)  # no guarantee that the source contains every target key
    shared.relationships[0].key_coverage = "target_subset"
    shared.assignments[0].weights = [1, 0, 0, 0]
    shared.assignments[1].weights = [0, 1, 0, 0]
    reg = registry(tmp_path)
    results = Planner(reg, None, tmp_path / "planning", planning_mode="shared", shared_plan=shared).plan_bundle(data)
    assert all(r.validation.executable for r in results)
    with pytest.raises(ValueError, match="no canonical source"):
        populate(data, results, reg, tmp_path / "population", row_count=4)
    assert not (tmp_path / "population").exists()


def test_shared_resources_do_not_allow_fabricated_source_provenance(tmp_path):
    data, shared = overlap_fixture()
    shared.resources[0].evidence = Evidence("ontology_explicit", "invented", "Not a supplied enumeration")
    with pytest.raises(ValueError, match="source-backed vocabulary"):
        validate_shared(data, shared, registry(tmp_path))


def test_unrelated_tables_reusing_a_resource_have_separate_entity_assignments(tmp_path):
    data, shared = overlap_fixture()
    shared.relationships = []
    _, _, _, _, rows = plan_and_run(tmp_path, data, shared)
    assert any(a["code"] != b["code"] for a, b in zip(rows["Alpha"], rows["Beta"]))
    gt = json.loads((tmp_path / "population/private/ground_truth.json").read_text())
    assert gt["pairs"] == []  # a shared vocabulary alone never creates a join declaration


def test_overlap_respects_different_positive_weight_supports(tmp_path):
    data, shared = overlap_fixture()
    for assignment in shared.assignments:
        assignment.weights = [1, 1, 1, 1, 1, 1, 0, 0] if assignment.target.startswith("Alpha.") else [0, 0, 1, 1, 1, 1, 1, 1]
    _, _, _, report, rows = plan_and_run(tmp_path, data, shared)
    assert all(int(r["code"]) < 6 for r in rows["Alpha"])
    assert all(int(r["code"]) >= 2 for r in rows["Beta"])
    assert next(c for c in report["shared_checks"] if c["kind"] == "value_overlap")["observed"] == 0.25


def test_keyed_reuse_compares_numeric_keys_by_value(tmp_path):
    data, shared = keyed_fixture()
    shared.relationships.pop(0)
    for table in data.tables:
        next(c for c in table.columns if c.name == "key").dtype = "decimal"
    shared.resources[0].fields["key"] = "decimal"
    shared.resources[0].records = [{"key": "1.0"}]
    alternate = deepcopy(shared.resources[0])
    alternate.id = "alternate-keys"
    alternate.records = [{"key": "1.00"}]
    shared.resources.append(alternate)
    shared.assignments[1].resource_id = "alternate-keys"
    _, _, _, _, rows = plan_and_run(tmp_path, data, shared)
    assert {r["key"] for r in rows["Alpha"]} == {"1.0"}
    assert {r["key"] for r in rows["Beta"]} == {"1.00"}
    assert {r["label"] for r in rows["Beta"]} == {r["label"].upper() for r in rows["Alpha"]}


def test_shared_provider_mode_uses_native_semantic_transport_once(tmp_path):
    from contracts.providers.ollama import OllamaAdapter
    data, shared = overlap_fixture()
    from contracts.models import decode
    from contracts.shared_models import ColumnReview
    from contracts.vocabulary_preparation import resource_description
    resource = decode(Vocabulary, resource_description(shared.resources[0]))
    resource.field_intents = {"code": "identifier", "locality": "categorical", "region": "categorical"}
    shared.resources, shared.version = [resource], "4"
    shared.column_reviews = [ColumnReview(t.name + "." + c.name, "resource", "Reviewed compatible tuple selection")
                             for t in data.tables for c in t.columns if not c.primary_key]
    class OfflineTransport(OllamaAdapter):
        def __init__(self):
            super().__init__(mode="shared")
            self.calls = 0

        def _chat(self, system, payload, schema):
            assert "attribute_handles" in payload
            self.calls += 1
            raw = asdict(shared)
            raw["resources"] = [resource_description(resource)]
            for relation in raw["relationships"]:
                for key in ("source_key_path", "target_key_path", "alignment_target"):
                    relation.pop(key)
            from jsonschema import Draft202012Validator
            Draft202012Validator(schema).validate(raw)
            return to_json(raw), {"model": "offline-transport-fixture"}

    adapter = OfflineTransport()
    planner = Planner(registry(tmp_path), adapter, tmp_path / "planning")
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results)
    assert adapter.calls == 1
    assert planner.shared_provider_metadata[0]["usage"]["api_calls"] == 1
