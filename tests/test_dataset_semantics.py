"""Dataset semantic planning fixtures; no live model, domain-name dispatch or saved-run inputs."""
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal
import json

import pytest
from jsonschema import Draft202012Validator

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.dataset_intent import HumanReviewRequired
from contracts.models import Evidence, Identity, InputBundle, InputColumn, InputTable, OntologyContext, Expression, to_json
from contracts.population import populate
from contracts.semantic import trusted_inventory
from contracts.semantic_models import AggregateFilter, SemanticDecision, SourceRef
from contracts.shared_models import (ColumnRelationship, ColumnReview, GeneratorSuggestion,
    ResourceAssignment, SharedPlan, SharedRendering, Vocabulary, shared_plan_schema)
from contracts.shared_planning import validate_shared
from contracts.vocabulary_preparation import prepare_vocabularies

EV = Evidence("llm_proposed", "offline-model-fixture", "Explicit synthetic assumptions; no factual domain claim")


def fixture(tmp_path):
    def column(table, name, dtype="string", foreign=None):
        return InputColumn(table + "." + name, name, dtype,
            Identity("urn:" + foreign, "urn:" + foreign + ":id") if foreign else Identity("urn:" + table, "urn:" + table + ":" + name),
            primary_key=name == "id", foreign_table=foreign, foreign_column=foreign + ".id" if foreign else None,
            entity_path=["urn:" + table + ":" + name] if foreign else [])
    tables = [InputTable(name, name, ["urn:" + name], [column(name, "id", "integer")])
              for name in ("Snapshots", "Entities", "Events", "Copies")]
    tables[0].columns += [column("Snapshots", "cutoff", "date"), column("Snapshots", "total", "decimal")]
    tables[1].columns += [column("Entities", "snapshot", "integer", "Snapshots"), column("Entities", "label"),
                          column("Entities", "mass", "decimal"), column("Entities", "opened", "date")]
    tables[2].columns += [column("Events", "entity", "integer", "Entities"), column("Events", "label"),
                          column("Events", "when", "date"), column("Events", "count", "integer"),
                          column("Events", "price", "decimal"), column("Events", "amount", "decimal")]
    tables[3].columns += [column("Copies", "entity", "integer", "Entities"), column("Copies", "label"), column("Copies", "mass", "decimal")]
    data = InputBundle(OntologyContext("synthetic:dataset-semantic-test", "dataset-semantic-v4"), tables)
    registry = Registry(tmp_path / "registry.json")
    install_builtins(registry)
    scout = Planner(registry, None, tmp_path / "inventory", planning_mode="semantic")
    inventory = trusted_inventory(scout._payload(data, tables[2]))
    relation = next(ref for ref, value in inventory["relations"].items()
                    if value["from_table"] == "Events" and value["to_table"] == "Entities")
    labels = Vocabulary("lexicon", "1", {"value": "string"}, EV, kind="semantic", domain="open",
        estimated_size=6, field_intents={"value": "composition"},
        generators={"value": GeneratorSuggestion("compose_tokens", {"components": {"x": ["Mira", "Nora", "Lena"],
            "y": ["Vale", "Reed"]}, "template": "{x} {y}"})})
    mass = Vocabulary("quantity", "1", {"value": "decimal"}, EV, kind="semantic", domain="open", estimated_size=10,
        field_intents={"value": "numeric"}, units={"value": "kg"},
        generators={"value": GeneratorSuggestion("sample_decimal", {"min": 1, "max": 5, "scale": 2})})
    provisional = Vocabulary("provisional", "1", {"value": "decimal"}, EV, kind="semantic", domain="closed", estimated_size=1,
        examples_complete=True, examples=[{"value": "999"}], field_intents={"value": "numeric"})
    assignments = [ResourceAssignment(t + ".label", "lexicon", "1", "value", "Same entity-owned label", group="label", anchor=True)
                   for t in ("Entities", "Events", "Copies")]
    assignments += [ResourceAssignment(t + ".mass", "quantity", "1", "value", "Same physical quantity", group="mass", anchor=True)
                    for t in ("Entities", "Copies")]
    assignments += [ResourceAssignment("Events.amount", "provisional", "1", "value", "Provisional independent value", anchor=True)]
    relationships = [ColumnRelationship("label-events", "keyed_reuse", "Entities.label", "Events.label", "Same entity-owned attribute"),
        ColumnRelationship("label-copies", "keyed_reuse", "Entities.label", "Copies.label", "Same entity-owned attribute"),
        ColumnRelationship("mass-copies", "keyed_reuse", "Entities.mass", "Copies.mass", "Same physical measurement")]
    decisions = [
        SemanticDecision("Snapshots.cutoff", "independent", "Explicit fixed snapshot boundary", "sample_date", parameters={"start": "2024-01-15", "end": "2024-01-15"}),
        SemanticDecision("Entities.opened", "independent", "Explicit synthetic opening window", "sample_date", parameters={"start": "2024-01-01", "end": "2024-01-05"}),
        SemanticDecision("Events.when", "dependent_date", "Event cannot precede the linked entity's opening", sources=[SourceRef("Entities.opened", relation)],
            parameters={"start": "2024-01-01", "end": "2024-02-01", "min_days": 0, "max_days": 25}),
        SemanticDecision("Events.count", "independent", "Explicit synthetic multiplicity", "sample_integer", parameters={"min": 2, "max": 5}),
        SemanticDecision("Events.price", "independent", "Explicit synthetic unit charge", "sample_decimal", parameters={"min": 1, "max": 9, "scale": 2}),
        SemanticDecision("Events.amount", "formula", "Count times unit charge, rounded to cents", sources=[SourceRef("Events.count"), SourceRef("Events.price")],
            expression=Expression("multiply", [{"column": "Events.count"}, {"column": "Events.price"}]), parameters={"scale": 2}),
        SemanticDecision("Snapshots.total", "aggregate", "Sum of generated event charges no later than this snapshot boundary", sources=[SourceRef("Events.amount")],
            group_path=["Events.entity", "Entities.snapshot"], parameters={"function": "sum", "scale": 2},
            aggregate_filter=AggregateFilter("Events.when", "Snapshots.cutoff", "le"))]
    targets = {d.target for d in decisions}
    reviews = [ColumnReview(t.name + "." + c.name, "decision" if t.name + "." + c.name in targets else "resource",
                           "Reviewed canonical generation ownership and dependency intent")
               for t in tables for c in t.columns if not c.primary_key and not c.foreign_table]
    plan = SharedPlan([labels, mass, provisional], assignments, relationships, version="4", decisions=decisions,
        column_reviews=reviews, representations={
            "Entities.label": SharedRendering("case", case="upper"), "Events.label": SharedRendering("case", case="lower"),
            "Copies.label": SharedRendering("case", case="title"), "Copies.mass": SharedRendering("unit", output_unit="g", scale=2)})
    return data, registry, plan


@pytest.mark.parametrize("assurance", [False, True])
@pytest.mark.parametrize("supplied", [True, False])
def test_global_decisions_survive_full_resource_coverage_and_execute_as_one_dag(tmp_path, assurance, supplied):
    data, registry, shared = fixture(tmp_path)
    def respond(request):
        from contracts.vocabulary_preparation import resource_description
        raw = asdict(shared)
        raw["resources"] = [resource_description(r) for r in shared.resources]
        for relation in raw["relationships"]:
            for key in ("source_key_path", "target_key_path", "alignment_target"):
                relation.pop(key)
        Draft202012Validator(request.response_schema).validate(raw)
        return to_json(raw)
    provider = FakeAdapter([] if supplied else respond)
    planner = Planner(registry, provider, tmp_path / "planning", shared_plan=shared if supplied else None,
                      planning_mode="shared",
                      population_hints={"default_rows": 24})
    AssuranceSession = pytest.importorskip("contracts.assurance").AssuranceSession if assurance else None
    session = AssuranceSession(tmp_path / "assurance", sample_rows=2) if assurance else None
    active = session.wrap_planner(planner) if session else planner
    results = active.plan_bundle(data)
    assert all(r.validation.executable for r in results), [asdict(r.validation) for r in results]
    assert len(provider.requests) == (0 if supplied else 1)  # No per-table inference may rescue an omitted dependency.
    assert "Events.amount" not in {a.target for a in planner.shared_plan.assignments}
    counts = {"Snapshots": 4, "Entities": 4, "Events": 24, "Copies": 8}
    runner = session.populate if session else populate
    report = runner(data, results, registry, tmp_path / "population", row_counts=counts, seed=31, chunk_size=3)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    entities = {r["id"]: r for r in rows["Entities"]}
    snapshots = {r["id"]: r for r in rows["Snapshots"]}
    assert report["status"] == "complete"
    for event in rows["Events"]:
        entity = entities[event["entity"]]
        assert event["label"].upper() == entity["label"]
        assert event["when"] >= entity["opened"]
        assert Decimal(event["amount"]) == event["count"] * Decimal(event["price"])
    for copy in rows["Copies"]:
        entity = entities[copy["entity"]]
        assert copy["label"].upper() == entity["label"]
        assert Decimal(copy["mass"]) == Decimal(entity["mass"]) * 1000
    included = excluded = 0
    for key, snapshot in snapshots.items():
        events = [r for r in rows["Events"] if entities[r["entity"]]["snapshot"] == key]
        selected = [r for r in events if r["when"] <= snapshot["cutoff"]]
        included += len(selected); excluded += len(events) - len(selected)
        assert Decimal(snapshot["total"]) == sum((Decimal(r["amount"]) for r in selected), Decimal(0))
    assert included and excluded
    assert all(len(name.split()) == 2 for name in (r["label"] for r in rows["Entities"]))
    plan = json.loads((tmp_path / "planning/generation_plan.json").read_text())
    order = {c: i for i, unit in enumerate(plan["execution_units"]) for c in unit["outputs"]}
    assert order["Events.amount"] < order["Snapshots.total"]
    inventory = json.loads((tmp_path / "planning/relationship_inventory.json").read_text())
    assert {r.get("predicate") for r in inventory["relationships"]} >= {"equality", "case_normalized_equality", "unit_conversion"}
    assert any(r.get("operation") == "formula" for r in inventory["relationships"])
    if session:
        assert report["contract_assurance"]["status"] == "verified_with_existing_runtime_checks"


def test_model_response_schema_and_global_review_cannot_downgrade_to_resource_only(tmp_path):
    data, registry, plan = fixture(tmp_path)
    raw = asdict(plan)
    from contracts.vocabulary_preparation import resource_description
    raw["resources"] = [resource_description(resource) for resource in plan.resources]
    for relation in raw["relationships"]:
        for key in ("source_key_path", "target_key_path", "alignment_target"):
            relation.pop(key)
    schema = shared_plan_schema(semantic_only=True, registry=registry)
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(raw)
    raw["column_reviews"] = []
    assert Draft202012Validator(schema).is_valid(raw)  # Structural validity alone cannot prove coverage.
    with pytest.raises(ValueError, match="cover every"):
        validate_shared(data, raw, registry)


def test_uncertain_global_meaning_is_routed_to_human_without_model_repairs(tmp_path):
    data, registry, plan = fixture(tmp_path)
    plan.unresolved = ["The temporal coverage of this summary is unspecified"]
    provider = FakeAdapter([to_json(plan)])
    planner = Planner(registry, provider, tmp_path / "planning", planning_mode="shared")
    with pytest.raises(HumanReviewRequired):
        planner.plan_bundle(data)
    assert len(provider.requests) == 1
    assert not registry.data.contracts
    assert json.loads((tmp_path / "planning/pending_review.json").read_text())["status"] == "needs_human_review"


def test_invalid_multi_hop_path_is_rejected_without_population(tmp_path):
    data, registry, plan = fixture(tmp_path)
    next(d for d in plan.decisions if d.kind == "aggregate").group_path.reverse()
    planner = Planner(registry, FakeAdapter([]), tmp_path / "planning", shared_plan=plan)
    results = planner.plan_bundle(data)
    assert any(not r.validation.executable for r in results)
    assert (tmp_path / "planning/pending_review.json").exists()
    assert not (tmp_path / "population").exists()


def test_categorical_seed_reuse_and_identifier_format_have_no_hash_fallback(tmp_path):
    data, registry, plan = fixture(tmp_path)
    category = Vocabulary("domain", "1", {"value": "string"}, EV, kind="semantic", domain="closed", estimated_size=2,
        field_intents={"value": "categorical"}, examples=[{"value": "A"}, {"value": "B"}], examples_complete=True)
    assignment = ResourceAssignment("Entities.label", "domain", "1", "value", "Finite categorical domain", anchor=True)
    reviews = [ColumnReview("Entities.label", "resource", "Finite categorical semantics reviewed")]
    # A small isolated bundle keeps the coverage assertion meaningful.
    table = deepcopy(data.tables[1]); table.columns = [c for c in table.columns if c.name in ("id", "label")]
    isolated = InputBundle(data.ontology, [table])
    prepared, decisions = prepare_vocabularies(isolated, SharedPlan([category], [assignment], version="4", column_reviews=reviews), registry,
                                               population_hints={"default_rows": 1000})
    assert prepared.resources[0].kind == "records" and len(prepared.resources[0].records) == 2
    assert decisions[0]["strategy"] == "reuse_supplied_values"
    from contracts.method_builder import sample_records
    from contracts.models import ContractRef
    records = sample_records(registry, ContractRef("formatted_identifier", "1"),
        {"alphabet": "0123456789", "width": 4, "prefix": "X-", "suffix": "", "start": 0}, [1, 2, 3], {"seed": 1})
    assert [r["value"] for r in records] == ["X-0000", "X-0001", "X-0002"]
    with pytest.raises(ValueError, match="namespace exhausted"):
        sample_records(registry, ContractRef("formatted_identifier", "1"),
            {"alphabet": "01", "width": 1, "prefix": "", "suffix": "", "start": 0}, [3], {"seed": 1})


@pytest.mark.parametrize("intent,seeds,method", [
    ("composition", ["Mira Vale", "Nora Reed"], "compose_tokens"),
    ("identifier", ["Z-001", "Z-002"], "formatted_identifier"),
    ("categorical", ["A", "B"], "sample_categorical")])
def test_model_seed_intent_selects_generic_expansion_without_domain_labels(tmp_path, intent, seeds, method):
    data, registry, _ = fixture(tmp_path)
    table = deepcopy(data.tables[1]); table.columns = [c for c in table.columns if c.name in ("id", "label")]
    data = InputBundle(data.ontology, [table])
    resource = Vocabulary("generic", "1", {"value": "string"}, EV, kind="semantic", domain="open", estimated_size=100,
        examples=[{"value": value} for value in seeds], field_intents={"value": intent})
    plan = SharedPlan([resource], [ResourceAssignment("Entities.label", "generic", "1", "value", "Declared value intent", anchor=True)],
        version="4", column_reviews=[ColumnReview("Entities.label", "resource", "Declared vocabulary law")])
    prepared, _ = prepare_vocabularies(data, plan, registry, population_hints={"default_rows": 12})
    result = prepared.resources[0]
    assert result.generator.steps[0].method.id == method
    from contracts.vocabularies import records_at
    values = [r["value"] for r in records_at(result, list(range(result.generator.capacity)), registry)]
    if intent == "identifier":
        assert all(value.startswith("Z-") and len(value) == 5 for value in values)
    elif intent == "composition":
        assert set(values) == {"Mira Vale", "Mira Reed", "Nora Vale", "Nora Reed"}
    else:
        assert set(values) <= set(seeds)


def test_renamed_tables_preserve_decisions_and_results(tmp_path):
    data, registry, plan = fixture(tmp_path)
    names = {"Snapshots": "R", "Entities": "Q", "Events": "P", "Copies": "Z"}
    from contracts.models import decode
    text = to_json(plan)
    for old, new in names.items():
        text = text.replace(old + ".", new + ".")
    plan = decode(SharedPlan, json.loads(text))
    for table in data.tables:
        table.name = names[table.name]
        table.columns.reverse()
    data.tables.reverse()
    planner = Planner(registry, FakeAdapter([]), tmp_path / "planning", shared_plan=plan)
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results), [asdict(r.validation) for r in results]
    populate(data, results, registry, tmp_path / "population", row_counts={"R": 4, "Q": 4, "P": 24, "Z": 8}, seed=31)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    assert set(rows) == set(names.values())
    assert all(Decimal(r["amount"]) == r["count"] * Decimal(r["price"]) for r in rows["P"])


def test_live_protocol_cannot_skip_review_by_returning_legacy_version(tmp_path):
    data, registry, _ = fixture(tmp_path)
    provider = FakeAdapter([to_json(SharedPlan())] * 3)
    provider.allow_legacy_shared_plans = False
    planner = Planner(registry, provider, tmp_path / "planning", planning_mode="shared")
    with pytest.raises(ValueError, match="require SharedPlan version 4"):
        planner.plan_shared(data)
    assert not registry.data.contracts
    assert json.loads((tmp_path / "planning/pending_review.json").read_text())["automatic_semantic_fallback"] is False


def test_source_only_view_is_declared_as_normalized_equality(tmp_path):
    data, registry, plan = fixture(tmp_path)
    plan.representations = {"Entities.label": SharedRendering("case", case="upper")}
    planner = Planner(registry, FakeAdapter([]), tmp_path / "planning", shared_plan=plan)
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results)
    populate(data, results, registry, tmp_path / "population", row_count=5)
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    entities = {r["id"]: r for r in rows["Entities"]}
    assert all(r["label"] != entities[r["entity"]]["label"] and r["label"].upper() == entities[r["entity"]]["label"] for r in rows["Events"])
    inventory = json.loads((tmp_path / "planning/relationship_inventory.json").read_text())
    relationship = next(r for r in inventory["relationships"] if r.get("id") == "label-events")
    assert relationship["predicate"] == "case_normalized_equality"


def test_v4_tuple_dependencies_and_overlap_keep_repeats_and_user_target_provenance(tmp_path):
    from tests.test_shared_resources import overlap_fixture
    from contracts.vocabulary_preparation import resource_description
    from contracts.models import decode
    from scripts.pipeline_options import export_contracts
    data, old = overlap_fixture()
    registry = Registry(tmp_path / "registry.json"); install_builtins(registry)
    resource = decode(Vocabulary, resource_description(old.resources[0]))
    resource.field_intents = {"code": "identifier", "locality": "categorical", "region": "categorical"}
    plan = SharedPlan([resource], old.assignments, old.relationships, version="4", column_reviews=[
        ColumnReview(t.name + "." + c.name, "resource", "Explicit compatible tuple and overlap semantics")
        for t in data.tables for c in t.columns if not c.primary_key])
    rel = old.relationships[0]
    hints = {"required_value_overlaps": [{"source": rel.source, "target": rel.target, "metric": rel.metric,
        "target_overlap": rel.target_overlap, "tolerance": rel.tolerance}]}
    planner = Planner(registry, FakeAdapter([]), tmp_path / "planning", shared_plan=plan, population_hints=hints)
    results = planner.plan_bundle(data)
    assert all(r.validation.executable for r in results)
    populate(data, results, registry, tmp_path / "population", row_counts={"Alpha": 12, "Beta": 18})
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    left, right = ({r["code"] for r in rows[t]} for t in ("Alpha", "Beta"))
    assert len(left) == 4 and len(right) == 6 and len(left & right) == 2
    tuples = {}
    for row in rows["Alpha"] + rows["Beta"]:
        value = (row["locality"], row["region"])
        assert row["code"] not in tuples or tuples[row["code"]] == value
        tuples[row["code"]] = value
    export_contracts(tmp_path / "planning", data, results, registry, planner.shared_plan)
    contract = json.loads((tmp_path / "planning/generated_contract.json").read_text())
    overlaps = [r for r in contract["relationship_inventory"]["relationships"] if r["kind"] == "value_overlap"]
    assert overlaps[0]["target_provenance"] == "user_requirement"
