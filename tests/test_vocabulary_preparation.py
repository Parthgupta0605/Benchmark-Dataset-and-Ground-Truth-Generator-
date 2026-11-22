"""Offline semantic contract/preparation checks; no live model or ontology runs."""
from copy import deepcopy
from dataclasses import asdict
import json

import pytest
from jsonschema import Draft202012Validator, ValidationError

from contracts import FakeAdapter, Planner, GeneratorSuggestion
from contracts.models import ContractRef, Evidence, Fact, Identity, InputColumn, to_json
from contracts.shared_models import Vocabulary, ResourceAssignment, SharedPlan, ColumnRelationship, shared_plan_schema
from contracts.vocabulary_preparation import prepare_vocabularies, resource_description, suggestion_catalog
from contracts.vocabularies import records_at
from tests.test_shared_resources import EV, bundle, registry, overlap_fixture


def concept(*, domain="open", size=1000000, complete=False, fields=None, examples=None, generators=None, dependencies=None):
    return Vocabulary("concept", "1", fields or {"label": "string"}, EV,
        kind="semantic", domain=domain, estimated_size=size, examples_complete=complete,
        examples=examples if examples is not None else [{"label": "Mira Stone"}, {"label": "Nora Vale"}],
        generators=generators or {}, dependencies=dependencies or {})


def plan(resource, data):
    return SharedPlan([resource], [ResourceAssignment(table.name + "." + field, resource.id, resource.version, field,
        "Model-declared reusable concept", anchor=(index == 0))
        for table in data.tables for index, field in enumerate(resource.fields)])


def test_model_schema_exposes_intent_without_executable_recipes():
    data = bundle(["label"])
    resource = concept()
    schema = shared_plan_schema(semantic_only=True, version="3")
    Draft202012Validator.check_schema(schema)
    proposal = asdict(plan(resource, data))
    proposal["resources"] = [resource_description(resource)]
    Draft202012Validator(schema).validate(proposal)
    props = schema["properties"]["resources"]["items"]["properties"]
    assert not {"generator", "records", "components", "template"} & set(props)
    assert "sample_resource_string" not in {entry["id"] for entry in suggestion_catalog(registry_without_disk())["generators"]}
    invalid = deepcopy(proposal)
    invalid["resources"][0]["generator"] = {"outputs": {"value": "label"}}
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(invalid)
    invalid = deepcopy(proposal)
    invalid["resources"][0]["evidence"]["rationale"] = ""
    assert not Draft202012Validator(schema).is_valid(invalid)


def test_semantic_schema_requires_complete_overlap_support_and_rejects_key_coverage():
    proposal = {
        "version": "3",
        "resources": [],
        "assignments": [],
        "relationships": [{
            "id": "zip-overlap",
            "kind": "value_overlap",
            "source": "Restaurant.zip",
            "target": "Hospital.zip",
            "rationale": "Independent populations share area values",
            "source_distinct": 10,
            "target_distinct": 12,
            "target_overlap": 0.25,
            "metric": "jaccard",
            "tolerance": 0,
        }],
        "assumptions": [],
        "unresolved": [],
    }
    schema = shared_plan_schema(semantic_only=True, version="3")
    assert Draft202012Validator(schema).is_valid(proposal)
    invalid = deepcopy(proposal)
    invalid["relationships"][0]["key_coverage"] = "overlap"
    assert not Draft202012Validator(schema).is_valid(invalid)
    invalid = deepcopy(proposal)
    del invalid["relationships"][0]["target_overlap"]
    assert not Draft202012Validator(schema).is_valid(invalid)


def registry_without_disk():
    from contracts import Registry, install_builtins
    from contracts.registry import install_shared_methods
    reg = Registry()
    install_builtins(reg)
    install_shared_methods(reg)
    return reg


@pytest.mark.parametrize("complete", [False, True])
def test_closed_values_are_reused_without_inventing_categories(tmp_path, complete):
    data, reg = bundle(["label"]), registry(tmp_path)
    resource = concept(domain="closed", size=200, complete=complete)
    prepared, decisions = prepare_vocabularies(data, plan(resource, data), reg, population_hints={"default_rows": 1000000})
    assert prepared.resources[0].records == resource.examples
    assert prepared.resources[0].generator is None
    assert decisions[0]["strategy"] == "reuse_supplied_values"
    assert decisions[0]["estimated_domain_size"] == 200
    assert decisions[0]["domain_coverage"] == ("complete" if complete else "supplied_subset")
    assert resource.kind == "semantic" and resource.records == []


def test_enough_open_examples_need_no_artificial_expansion(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    prepared, decisions = prepare_vocabularies(data, plan(concept(size=2), data), reg)
    assert prepared.resources[0].kind == "records"
    assert decisions[0]["prepared_slots"] == 2


def test_unknown_assignment_field_is_rejected_before_demand_scanning(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    resource = concept()
    proposal = plan(resource, data)
    proposal.assignments[0].field = "active"
    with pytest.raises(ValueError, match="references unknown resource field"):
        prepare_vocabularies(data, proposal, reg)


def test_open_examples_expand_virtually_with_no_model_output_wiring(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    resource = concept(size=10**9)
    prepared, decisions = prepare_vocabularies(data, plan(resource, data), reg,
        population_hints={"default_rows": 10**9})
    compiled = prepared.resources[0]
    reg.add_vocabulary(compiled)
    assert compiled.generator.capacity == 10**9 and not compiled.generator.materialize
    assert compiled.generator.steps[0].outputs == {"label": "value"}
    values = records_at(compiled, [0, 9, 10**9 - 1, 9], reg)
    assert values == [records_at(compiled, [index], reg)[0] for index in [0, 9, 10**9 - 1, 9]]
    assert values[1] == values[3] and len({row["label"] for row in values}) == 3
    assert reg.vocabulary_cache == {}
    assert decisions[0]["strategy"] == "generate_virtual_vocabulary"


def test_source_uniqueness_can_require_more_than_the_model_estimate(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    for table in data.tables:
        table.columns[1].facts.append(Fact("unique", True, Evidence("schema_explicit", "unit test")))
    prepared, decisions = prepare_vocabularies(data, plan(concept(size=2), data), reg,
        population_hints={"default_rows": 20})
    assert prepared.resources[0].generator.capacity == 20
    assert decisions[0]["required_distinct_support"] == 20


def test_open_strings_can_be_generated_without_any_seed_list(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    prepared, _ = prepare_vocabularies(data, plan(concept(examples=[]), data), reg)
    compiled = prepared.resources[0]
    assert compiled.generator.steps[0].method == ContractRef("synthetic_name", "1")
    reg.add_vocabulary(compiled)
    assert records_at(compiled, [0, 1], reg)[0] != records_at(compiled, [0, 1], reg)[1]


@pytest.mark.parametrize("complete", [False, True])
def test_closed_domain_shortage_does_not_fabricate_new_categories(tmp_path, complete):
    data, reg = bundle(["label"]), registry(tmp_path)
    for table in data.tables:
        table.columns[1].facts.append(Fact("unique", True, Evidence("schema_explicit", "unit test")))
    with pytest.raises(ValueError, match="complete supplied domain|closed-domain values are insufficient"):
        prepare_vocabularies(data, plan(concept(domain="closed", complete=complete), data), reg,
            population_hints={"default_rows": 20})


def test_field_generators_and_dependencies_compile_to_a_local_dag(tmp_path):
    data, reg = bundle(["code", "label"]), registry(tmp_path)
    for table in data.tables:
        table.columns[1].dtype = "integer"
    resource = concept(fields={"code": "integer", "label": "string"},
        examples=[{"code": 1, "label": "A"}, {"code": 2, "label": "B"}],
        generators={"code": GeneratorSuggestion("sample_integer", {"min": 1, "max": 3})},
        dependencies={"label": ["code"]})
    prepared, _ = prepare_vocabularies(data, plan(resource, data), reg)
    compiled = prepared.resources[0]
    reg.add_vocabulary(compiled)
    assert compiled.generator.steps[0].outputs == {"code": "value"}
    assert compiled.generator.steps[1].key_fields == ["code"]
    rows = records_at(compiled, list(range(30)), reg)
    labels = {}
    for row in rows:
        assert row["label"] == labels.setdefault(row["code"], row["label"])


def test_real_cycles_between_dependent_fields_are_reported(tmp_path):
    data, reg = bundle(["left", "right"]), registry(tmp_path)
    resource = concept(fields={"left": "string", "right": "string"},
        examples=[{"left": "A", "right": "B"}], dependencies={"left": ["right"], "right": ["left"]})
    with pytest.raises(ValueError, match="cyclic vocabulary"):
        prepare_vocabularies(data, plan(resource, data), reg)


def test_joint_method_is_bound_once_and_internal_dependencies_use_bounded_bank(tmp_path):
    from contracts.models import MethodSpec
    from contracts.method_builder import accept_method
    reg, data = registry(tmp_path), bundle(["code", "label"])
    for table in data.tables:
        table.columns[1].dtype = "integer"
    method = MethodSpec("joint_fixture", "1", "Synthetic joint unit test", {"code": "integer", "label": "string"},
        {"type": "object", "properties": {}, "additionalProperties": False},
        implementation="def generate(context, parameters, entity_keys):\n    return [{'code': k % 3, 'label': 'L' + str(k % 3)} for k in entity_keys]\n")
    assert accept_method(reg, method, {})["passed"]
    resource = concept(size=12, fields={"code": "integer", "label": "string"}, examples=[],
        generators={field: GeneratorSuggestion(method.id) for field in method.outputs}, dependencies={"label": ["code"]})
    prepared, decisions = prepare_vocabularies(data, plan(resource, data), reg)
    compiled = prepared.resources[0]
    assert len(compiled.generator.steps) == 1 and compiled.generator.materialize
    assert compiled.generator.steps[0].outputs == {"code": "code", "label": "label"}
    reg.add_vocabulary(compiled)
    assert len(records_at(compiled, list(range(12)), reg)) == 12
    assert decisions[0]["strategy"] == "generate_bounded_bank"


def test_empty_dependency_lists_mean_independence_and_no_unknown_generators_are_guessed(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    resource = concept(dependencies={"label": []})
    prepared, _ = prepare_vocabularies(data, plan(resource, data), reg)
    assert prepared.resources[0].dependencies == {}
    resource.generators = {"label": GeneratorSuggestion("missing_capability")}
    with pytest.raises(ValueError, match="unavailable generator"):
        prepare_vocabularies(data, plan(resource, data), reg)


def test_planner_retains_intent_preparation_and_cache_reuse(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    proposal = plan(concept(), data)
    raw = asdict(proposal)
    raw["resources"] = [resource_description(proposal.resources[0])]
    provider = FakeAdapter([json.dumps(raw)])
    planner = Planner(reg, provider, tmp_path / "plan", planning_mode="shared", population_hints={"default_rows": 20})
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results)
    assert len(provider.requests) == 1
    assert json.loads((tmp_path / "plan/shared_intent.json").read_text()) == raw
    assert json.loads((tmp_path / "plan/shared_plan.json").read_text())["resources"][0]["kind"] == "generator"
    assert json.loads((tmp_path / "plan/vocabulary_preparation.json").read_text())[0]["prepared_slots"] == 20
    from contracts import Registry
    again = Planner(Registry(tmp_path / "registry.json"), FakeAdapter([]), tmp_path / "plan", planning_mode="shared", population_hints={"default_rows": 20})
    assert all(result.cache_hit for result in again.plan_bundle(data))


def test_declared_equivalence_uses_unambiguous_fk_and_one_sorted_group(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    parent, child = data.tables
    child.columns.append(InputColumn("Beta.parent", "parent", "integer", parent.columns[0].identity,
        entity_path=["urn:parent"], foreign_table=parent.id, foreign_column=parent.columns[0].id))
    resource = concept()
    proposal = SharedPlan([resource], [ResourceAssignment("Alpha.label", "concept", "1", "label", "Reusable label", anchor=True)],
        [ColumnRelationship("same", "keyed_reuse", "Alpha.label", "Beta.label", "Model declares the same parent-owned attribute")])
    planner = Planner(reg, FakeAdapter([]), tmp_path / "plan", shared_plan=proposal)
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results), [asdict(result.validation) for result in results]
    relation = planner.shared_plan.relationships[0]
    assert (relation.source_key, relation.target_key) == ("Alpha.id", "Beta.parent")
    compiled = json.loads((tmp_path / "plan/generation_plan.json").read_text())
    groups = compiled["generation_groups"]
    assert len(groups) == 1 and set(groups[0]["outputs"]) == {"Alpha.label", "Beta.label"}
    positions = {unit["id"]: i for i, unit in enumerate(compiled["execution_units"])}
    assert all(positions[a] < positions[b] for a, b in compiled["dependency_edges"])


def test_semantic_overlap_prepares_shared_support_without_model_recipe(tmp_path):
    data, proposal = overlap_fixture()
    previous = proposal.resources[0]
    proposal.resources = [Vocabulary(previous.id, previous.version, previous.fields, EV,
        kind="semantic", domain="closed", estimated_size=8, examples_complete=True,
        examples=previous.records, dependencies=previous.dependencies)]
    reg = registry(tmp_path)
    planner = Planner(reg, FakeAdapter([]), tmp_path / "plan", shared_plan=proposal)
    assert all(result.validation.executable for result in planner.plan_bundle(data))
    decision = json.loads((tmp_path / "plan/vocabulary_preparation.json").read_text())[0]
    assert decision["required_distinct_support"] == 8
    assert decision["strategy"] == "reuse_supplied_values"


def test_ambiguous_fk_alignment_requires_explicit_semantic_keys(tmp_path):
    data, reg = bundle(["label"]), registry(tmp_path)
    parent, child = data.tables
    for role in ("first", "second"):
        child.columns.append(InputColumn("Beta." + role, role, "integer", parent.columns[0].identity,
            entity_path=["urn:" + role], foreign_table=parent.id, foreign_column=parent.columns[0].id))
    proposal = SharedPlan([concept()], [ResourceAssignment("Alpha.label", "concept", "1", "label", "Shared label", anchor=True)],
        [ColumnRelationship("same", "keyed_reuse", "Alpha.label", "Beta.label", "Explicit equivalent attribute")])
    from contracts.shared_planning import validate_shared
    with pytest.raises(ValueError, match="explicit source and target keys"):
        validate_shared(data, proposal, reg)
    assert proposal.relationships[0].source_key is None and proposal.relationships[0].target_key is None


def test_planner_separates_different_vocabularies_without_model_group_wiring(tmp_path):
    data, reg = bundle(["label", "tag"]), registry(tmp_path)
    labels = concept()
    tags = concept(domain="closed", fields={"tag": "string"}, examples=[{"tag": "A"}, {"tag": "B"}])
    tags.id = "tags"
    proposal = SharedPlan([labels, tags], [
        ResourceAssignment(table.name + "." + field, resource.id, "1", field, "Declared reusable concept", anchor=True)
        for table in data.tables for resource, field in ((labels, "label"), (tags, "tag"))])
    planner = Planner(reg, FakeAdapter([]), tmp_path / "plan", shared_plan=proposal)
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results), [asdict(result.validation) for result in results]
    groups = json.loads((tmp_path / "plan/generation_groups.json").read_text())
    assert len(groups) == 4
    assert len({assignment.group for assignment in planner.shared_plan.assignments}) == 2
    assert all(assignment.group == "default" for assignment in proposal.assignments)


def test_multifield_preparation_is_stable_after_json_key_reordering(tmp_path):
    data, reg = bundle(["zeta", "alpha"]), registry(tmp_path)
    resource = concept(fields={"zeta": "string", "alpha": "string"},
        examples=[{"zeta": "Z", "alpha": "A"}])
    declaration = plan(resource, data)
    first, _ = prepare_vocabularies(data, declaration, reg)
    reordered = json.loads(to_json(declaration))
    second, _ = prepare_vocabularies(data, reordered, reg)
    assert asdict(first) == asdict(second)
    reg.add_vocabulary(first.resources[0])
    first_values = records_at(first.resources[0], [0, 1, 2], reg)
    reg.add_vocabulary(second.resources[0])
    assert records_at(second.resources[0], [0, 1, 2], reg) == first_values
