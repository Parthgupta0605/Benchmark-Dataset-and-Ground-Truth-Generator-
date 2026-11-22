"""Structural alignment across a complete equivalence group; no live inference."""
from copy import deepcopy
from dataclasses import asdict
import csv
import json
from pathlib import Path
import sqlite3

import pytest

from contracts import FakeAdapter, Planner
from contracts.models import Identity, InputBundle, InputColumn, InputTable, OntologyContext, GenerationPolicy, decode
from contracts.population import populate
from contracts.shared_models import Vocabulary, ResourceAssignment, ColumnRelationship, SharedRendering, SharedPlan
from contracts.vocabulary_preparation import prepare_vocabularies
from tests.test_shared_resources import EV, registry


def fixture():
    tables = []
    for name in ("Entity", "Snapshot", "Event"):
        tables.append(InputTable(name, name, ["urn:" + name], [
            InputColumn(name + ".id", "id", "integer", Identity("urn:" + name, "urn:" + name + ":id"), primary_key=True),
            InputColumn(name + ".name", "name", "string", Identity("urn:" + name, "urn:name"))]))
    entity, snapshot, event = tables
    entity.columns.append(InputColumn("Entity.snapshot", "snapshot", "integer", snapshot.columns[0].identity,
        entity_path=["urn:snapshot"], foreign_table="Snapshot", foreign_column="Snapshot.id"))
    event.columns.append(InputColumn("Event.entity", "entity", "integer", entity.columns[0].identity,
        entity_path=["urn:entity"], foreign_table="Entity", foreign_column="Entity.id"))
    data = InputBundle(OntologyContext("synthetic:alignment", "group-path-v1"), tables)
    resource = Vocabulary("names", "1", {"name": "string"}, EV, kind="semantic", domain="open",
        estimated_size=1000000, examples=[{"name": "Mira Stone"}, {"name": "Nora Vale"}])
    shared = SharedPlan([resource], [ResourceAssignment("Entity.name", "names", "1", "name", "An entity-owned shared name", anchor=True)], [
        ColumnRelationship("snapshot-name", "keyed_reuse", "Snapshot.name", "Entity.name", "Same name through the snapshot FK",
            rendering=SharedRendering("case", case="upper")),
        ColumnRelationship("event-name", "keyed_reuse", "Entity.name", "Event.name", "Same name through the entity FK",
            rendering=SharedRendering("case", case="lower"))])
    return data, shared


def test_whole_group_chooses_one_coordinate_and_orders_all_path_inputs(tmp_path):
    data, shared = fixture()
    planner = Planner(registry(tmp_path), FakeAdapter([]), tmp_path / "plan", shared_plan=shared)
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results), [asdict(result.validation) for result in results]
    relations = planner.shared_plan.relationships
    assert {relation.alignment_target for relation in relations} == {"Snapshot.id"}
    assert (relations[0].target_key, relations[1].source_key) == ("Entity.snapshot", "Entity.snapshot")
    assert relations[1].target_key_path == ["Event.entity", "Entity.snapshot"]
    graph = json.loads((tmp_path / "plan/generation_plan.json").read_text())
    assert len(graph["generation_groups"]) == 1
    group = graph["generation_groups"][0]
    assert set(group["inputs"]) == {"Snapshot.id", "Entity.snapshot", "Event.entity"}
    assert set(group["outputs"]) == {"Entity.name", "Snapshot.name", "Event.name"}
    positions = {unit["id"]: i for i, unit in enumerate(graph["execution_units"])}
    assert all(positions[a] < positions[b] for a, b in graph["dependency_edges"])
    assert shared.relationships[0].source_key is None  # Original semantic intent remains intact.


@pytest.mark.parametrize("chunk", [1, 3])
def test_mixed_fk_paths_generate_consistent_names_using_actual_fk_values(tmp_path, chunk):
    data, shared = fixture()
    reg = registry(tmp_path)
    planner = Planner(reg, FakeAdapter([]), tmp_path / "plan", shared_plan=shared)
    plans = planner.plan_bundle(data)
    report = populate(data, plans, reg, tmp_path / "population", row_counts={"Entity": 7, "Snapshot": 4, "Event": 11}, seed=93, chunk_size=chunk)
    rows = {table: list(csv.DictReader((tmp_path / "population/tables" / (table + ".csv")).open()))
            for table in ("Entity", "Snapshot", "Event")}
    snapshots = {row["id"]: row["name"] for row in rows["Snapshot"]}
    entities = {row["id"]: row["name"] for row in rows["Entity"]}
    assert all(row["name"] == snapshots[row["snapshot"]].upper() for row in rows["Entity"])
    assert all(row["name"] == entities[row["entity"]].lower() for row in rows["Event"])
    assert any(row["id"] != row["snapshot"] for row in rows["Entity"])
    assert all(check["passed"] for check in report["shared_checks"])
    assert report["execution"]["canonical_lookup_copies"] == 0
    assert report["execution"]["peak_group_entities"] <= 3 * chunk
    with sqlite3.connect(tmp_path / "population/private/canonical.sqlite3") as db:
        names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "shared_key_values" not in names and "shared_alignment_keys" not in names


def test_relation_order_does_not_change_group_coordinates(tmp_path):
    data, shared = fixture()
    first, _ = prepare_vocabularies(data, shared, registry(tmp_path / "first"))
    shared.relationships.reverse()
    second, _ = prepare_vocabularies(data, shared, registry(tmp_path / "second"))
    assert {rel.id: (rel.source_key, rel.target_key, rel.alignment_target, rel.source_key_path, rel.target_key_path)
            for rel in first.relationships} == {
        rel.id: (rel.source_key, rel.target_key, rel.alignment_target, rel.source_key_path, rel.target_key_path)
        for rel in second.relationships}


def test_exact_saved_qwen_account_group_gets_consistent_coordinates(tmp_path):
    root = Path(__file__).resolve().parents[1] / "contract_runs/retail_shared_v3_qwen_semantic_20261121_v2"
    source = root / "proposals/response-0.json"
    if not source.exists():
        pytest.skip("Preserved live proposal is an optional local integration fixture")
    data = decode(InputBundle, json.loads((root / "source/input.json").read_text()))
    shared = decode(SharedPlan, json.loads(source.read_text()))
    from contracts.entity_alignment import align_group_keys
    align_group_keys(data, shared)
    names = [r for r in shared.relationships if "account" in r.id]
    assert len(names) == 2 and len({r.alignment_target for r in names}) == 1
    assert any(len(r.source_key_path) > 1 or len(r.target_key_path) > 1 for r in names)


def test_identical_semantic_resource_aliases_can_share_one_group(tmp_path):
    data, shared = fixture()
    alias = deepcopy(shared.resources[0])
    alias.id = "other_name_resource"
    shared.resources.append(alias)
    shared.assignments.append(ResourceAssignment("Snapshot.name", alias.id, "1", "name", "Same semantic declaration under another ID", anchor=True))
    prepared, trace = prepare_vocabularies(data, shared, registry(tmp_path))
    assert len(prepared.resources) == 1
    assert len({assignment.resource_id for assignment in prepared.assignments}) == 1
    assert trace[0]["coalesced_from"] == [[alias.id, "1"]]
