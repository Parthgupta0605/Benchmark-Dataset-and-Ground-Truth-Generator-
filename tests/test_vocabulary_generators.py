"""Model chooses a recipe; planner generates reusable banks without model rows."""
from copy import deepcopy
from dataclasses import asdict
import json

import pytest
from jsonschema import Draft202012Validator, ValidationError

from contracts import FakeAdapter, Planner
from contracts.assurance import AssuranceError, AssuranceSession
from contracts.models import ContractRef, Fact, Evidence, to_json
from contracts.shared_models import Vocabulary, VocabularyGenerator, VocabularyStep, shared_plan_schema
from contracts.vocabularies import capacity, finite_records, record_at, records_at
from tests.test_shared_resources import EV, bundle, keyed_fixture, overlap_fixture, registry, plan_and_run


def labels(identifier="labels", *, materialize=False, size=10**9):
    return Vocabulary(identifier, "1", {"label": "string"}, EV, kind="generator",
        generator=VocabularyGenerator(size, [VocabularyStep("labels", ContractRef("synthetic_name", "1"),
            {"label": "value"}, {"prefix": "Synthetic label"})], seed=71, materialize=materialize))


def correlated(*, materialize=False, size=100):
    return Vocabulary("correlated", "1", {"code": "integer", "label": "string"}, EV, kind="generator",
        dependencies={"label": ["code"]}, generator=VocabularyGenerator(size, [
            VocabularyStep("code", ContractRef("sample_integer", "1"), {"code": "value"}, {"min": 1, "max": 3}),
            VocabularyStep("label", ContractRef("synthetic_name", "1"), {"label": "value"},
                           {"prefix": "Category"}, key_fields=["code"])], materialize=materialize))


def test_virtual_billion_slot_resource_needs_no_seed_records_or_full_bank(tmp_path):
    reg, resource = registry(tmp_path), labels()
    reg.add_vocabulary(resource)
    assert capacity(resource) == 10**9 and resource.records == [] and resource.components == {}
    indices = [0, 17, 10**9 - 1, 17]
    batch = records_at(resource, indices, reg)
    assert batch == [record_at(resource, index, reg) for index in indices]
    assert batch[1] == batch[3]
    assert reg.vocabulary_cache == {}
    reg.save()
    from contracts import Registry
    restored = Registry(tmp_path / "registry.json")
    assert records_at(restored.vocabulary("labels", "1"), indices, restored) == batch


def test_generated_dependency_holds_across_indices_and_batch_orders(tmp_path):
    reg, resource = registry(tmp_path), correlated()
    reg.add_vocabulary(resource)
    whole = records_at(resource, list(range(40)), reg)
    reverse = records_at(resource, list(reversed(range(40))), reg)
    assert whole == list(reversed(reverse))
    assert whole == [record_at(resource, index, reg) for index in range(40)]
    values = {}
    for row in whole:
        assert row["label"] == values.setdefault(row["code"], row["label"])
    assert len(values) == 3


def test_materialized_bank_is_built_once_and_reused(tmp_path, monkeypatch):
    from contracts import vocabulary_generators
    resource, reg = labels(materialize=True, size=12), registry(tmp_path)
    reg.add_vocabulary(resource)
    original, calls = vocabulary_generators.generate_records, []
    def tracked(*args):
        calls.append(list(args[1]))
        return original(*args)
    monkeypatch.setattr(vocabulary_generators, "generate_records", tracked)
    bank = finite_records(resource, reg)
    assert len(bank) == 12
    assert records_at(resource, [4, 0, 4], reg) == [bank[4], bank[0], bank[4]]
    assert finite_records(resource, reg) is bank
    assert calls == [list(range(12))]


def test_joint_method_outputs_are_generated_together(tmp_path):
    from contracts.models import MethodSpec
    from contracts.method_builder import accept_method
    reg = registry(tmp_path)
    spec = MethodSpec("joint_labels", "1", "Reviewed synthetic joint tuple", {"a": "string", "b": "integer"},
        {"type": "object", "properties": {}, "additionalProperties": False},
        implementation="def generate(context, parameters, entity_keys):\n    return [{'a': 'L' + str(k), 'b': k % 3} for k in entity_keys]\n")
    assert accept_method(reg, spec, {})["passed"]
    resource = Vocabulary("joint", "1", {"label": "string", "category": "integer"}, EV, kind="generator",
        generator=VocabularyGenerator(100, [VocabularyStep("joint", ContractRef(spec.id, "1"), {"label": "a", "category": "b"})]))
    reg.add_vocabulary(resource)
    assert records_at(resource, [0, 4], reg) == [{"label": "L1", "category": 1}, {"label": "L5", "category": 2}]


@pytest.mark.parametrize("inconsistent", [False, True])
def test_materialized_joint_recipe_dependencies_are_checked_on_the_bank(tmp_path, inconsistent):
    from contracts.models import MethodSpec
    from contracts.method_builder import accept_method
    reg = registry(tmp_path)
    spec = MethodSpec("joint_dependency", "1", "Synthetic joint dependency fixture", {"code": "integer", "label": "string"},
        {"type": "object", "properties": {"bad": {"type": "boolean"}}, "required": ["bad"], "additionalProperties": False},
        implementation="def generate(context, parameters, entity_keys):\n    return [{'code': k % 3, 'label': 'L' + str(k if parameters['bad'] else k % 3)} for k in entity_keys]\n")
    assert accept_method(reg, spec, {"bad": False})["passed"]
    resource = Vocabulary("joint", "1", {"code": "integer", "label": "string"}, EV, kind="generator",
        dependencies={"label": ["code"]}, generator=VocabularyGenerator(12, [
            VocabularyStep("joint", ContractRef(spec.id, "1"), {"code": "code", "label": "label"}, {"bad": inconsistent})], materialize=True))
    reg.add_vocabulary(resource)
    if inconsistent:
        with pytest.raises(ValueError, match="violates dependency"):
            finite_records(resource, reg)
    else:
        assert len(finite_records(resource, reg)) == 12


@pytest.mark.parametrize("bad", ["missing_method", "output_type", "parameter", "cycle", "fd", "missing_field", "mixed_content"])
def test_incomplete_or_unsound_recipes_are_rejected(tmp_path, bad):
    reg, resource = registry(tmp_path), correlated()
    if bad == "missing_method":
        resource.generator.steps[0].method = ContractRef("not_reviewed", "1")
    elif bad == "output_type":
        resource.fields["code"] = "string"
    elif bad == "parameter":
        resource.generator.steps[0].parameters = {"min": 1}
    elif bad == "cycle":
        resource.generator.steps[0].key_fields = ["label"]
    elif bad == "fd":
        resource.generator.steps[1].key_fields = []
    elif bad == "missing_field":
        resource.generator.steps.pop()
    else:
        resource.records = [{"code": 1, "label": "A"}]
    with pytest.raises(ValueError):
        reg.add_vocabulary(resource)


def test_model_schema_requires_executable_resource_content():
    schema = shared_plan_schema()
    Draft202012Validator.check_schema(schema)
    data, shared = keyed_fixture()
    shared.resources[1] = labels()
    valid = asdict(shared)
    Draft202012Validator(schema).validate(valid)
    invalid = deepcopy(valid)
    invalid["resources"][1] = {key: value for key, value in invalid["resources"][1].items()
                               if key in ("id", "version", "fields", "evidence")}
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(invalid)
    invalid = deepcopy(valid)
    invalid["resources"][1] = asdict(Vocabulary("empty", "1", {"label": "string"}, EV))
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(invalid)


def test_keyed_group_generation_and_case_rendering_use_virtual_resource(tmp_path):
    data, shared = keyed_fixture()
    shared.resources[1] = labels()
    reg, _, _, report, rows = plan_and_run(tmp_path, data, shared)
    values = {row["key"]: row["label"] for row in rows["Alpha"]}
    assert all(row["label"] == values[row["key"]].upper() for row in rows["Beta"])
    assert report["execution"]["canonical_lookup_copies"] == 0
    assert reg.vocabulary_cache == {}
    snapshot = json.loads((tmp_path / "population/private/generation_inputs.json").read_text())
    assert any(m["spec"]["id"] == "synthetic_name" for m in snapshot["methods"])
    manifest = json.loads((tmp_path / "population/manifest.json").read_text())
    assert any(m["id"] == "synthetic_name" for m in manifest["generators"])


def test_generated_bounded_bank_supports_controlled_overlap(tmp_path):
    data, shared = overlap_fixture()
    shared.resources = [Vocabulary("locations", "1", {"code": "string", "locality": "string", "region": "string"}, EV,
        kind="generator", dependencies={"locality": ["code"], "region": ["locality"]},
        generator=VocabularyGenerator(8, [
            VocabularyStep("codes", ContractRef("synthetic_name", "1"), {"code": "value"}, {"prefix": "C"}),
            VocabularyStep("localities", ContractRef("synthetic_name", "1"), {"locality": "value"}, {"prefix": "L"}, key_fields=["code"]),
            VocabularyStep("regions", ContractRef("synthetic_name", "1"), {"region": "value"}, {"prefix": "R"}, key_fields=["locality"]),
        ], materialize=True))]
    reg, _, _, report, rows = plan_and_run(tmp_path, data, shared)
    left, right = ({row["code"] for row in rows[table]} for table in ("Alpha", "Beta"))
    assert (len(left), len(right), len(left & right)) == (4, 6, 2)
    assert all(check["passed"] for check in report["shared_checks"])
    assert len(reg.vocabulary_cache) == 1
    banks = json.loads((tmp_path / "planning/materialized_vocabularies.json").read_text())
    assert len(banks[0]["records"]) == 8 and banks[0]["recipe"]["steps"]


def test_source_unique_identifiers_use_distinct_slots_without_model_unique_flag(tmp_path):
    from contracts.shared_models import SharedPlan, ResourceAssignment
    data = bundle(["label"])
    for table in data.tables:
        table.columns[1].facts.extend([
            Fact("unique", True, Evidence("schema_explicit", "test scalar identifier")),
            Fact("nullable", False, Evidence("schema_explicit", "test scalar identifier"))])
    shared = SharedPlan([labels(materialize=True, size=100)], [
        ResourceAssignment(table.name + ".label", "labels", "1", "label", "Shared generated identifier domain", anchor=True) for table in data.tables])
    reg, _, _, report, rows = plan_and_run(tmp_path, data, shared, rows={"Alpha": 100, "Beta": 100}, chunk=7)
    assert all(len({row["label"] for row in values}) == 100 for values in rows.values())
    assert report["execution"]["canonical_lookup_copies"] == 0


def test_weighted_unique_slot_selection_is_chunk_invariant_and_excludes_zero_weight(tmp_path):
    from contracts.vocabularies import sample_indices
    reg, resource = registry(tmp_path), labels(materialize=True, size=5)
    reg.add_vocabulary(resource)
    params = {"resource_id": "labels", "resource_version": "1", "field": "label", "group": "unique-test", "weights": [0, 1, 2, 3, 4]}
    whole = sample_indices(reg, params, [1, 2, 3, 4], {"seed": 42}, unique=True)
    assert set(whole) == {1, 2, 3, 4}
    assert whole == sum([sample_indices(reg, params, keys, {"seed": 42}, unique=True) for keys in ([1, 2], [3, 4])], [])


def test_assurance_covers_recipes_and_pins_the_underlying_methods(tmp_path):
    data, shared = keyed_fixture()
    shared.resources[1] = labels()
    reg = registry(tmp_path)
    session = AssuranceSession(tmp_path / "assurance", mode="enforce", sample_rows=2)
    planner = session.wrap_planner(Planner(reg, FakeAdapter([]), tmp_path / "planning", shared_plan=shared))
    results = planner.plan_bundle(data)
    assert any(c["id"].startswith("resource_method:labels:") and c["status"] == "construction_verified" for c in session.claims)
    report = session.populate(data, results, reg, tmp_path / "population", row_counts={"Alpha": 12, "Beta": 18})
    assert report["contract_assurance"]["status"] == "verified_with_existing_runtime_checks"
    reg.method(ContractRef("synthetic_name", "1")).spec.purpose += " changed"
    with pytest.raises(AssuranceError, match="changed"):
        session.populate(data, results, reg, tmp_path / "changed", row_counts={"Alpha": 12, "Beta": 18})


def test_missing_generator_recipe_is_routed_to_review_with_resource_id(tmp_path):
    data, shared = keyed_fixture()
    shared.resources[1] = Vocabulary("missing_labels", "1", {"label": "string"}, EV)
    session = AssuranceSession(tmp_path / "assurance")
    planner = session.wrap_planner(Planner(registry(tmp_path), FakeAdapter([]), tmp_path / "planning", shared_plan=shared))
    with pytest.raises(ValueError, match="missing_labels.*missing executable content"):
        planner.plan_shared(data)
    assert session.reviews
