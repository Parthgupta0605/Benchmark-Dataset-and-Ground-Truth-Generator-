"""Declared functional laws construct stable associations without pair tables."""
from copy import deepcopy

import pytest

from contracts.models import Evidence, Fact
from contracts.shared_models import GeneratorSuggestion, ResourceAssignment, SharedPlan, Vocabulary
from contracts.vocabularies import records_at
from contracts.vocabulary_generators import _normalized, check_dependencies, field_capacities
from contracts.vocabulary_preparation import prepare_vocabularies
from tests.test_shared_resources import bundle, registry, EV


def declaration():
    fields = {"code": "string", "family": "string", "label": "string", "alias": "string",
              "band": "integer", "enabled": "boolean", "opened": "date", "observed": "datetime", "follow_up": "date"}
    resource = Vocabulary("concept", "1", fields, EV, kind="semantic", domain="open", estimated_size=10**9,
        generators={
            "code": GeneratorSuggestion("formatted_identifier", {"alphabet": "0123456789", "width": 10, "prefix": "ID-", "suffix": "", "start": 0}),
            "family": GeneratorSuggestion("sample_categorical", {"values": ["A", "B", "Excluded"], "weights": [1, 3, 0]}),
            "label": GeneratorSuggestion("compose_tokens", {"components": {"x": ["North", "South"], "y": ["One", "Two"]}, "template": "{x} {y}"}),
            "alias": GeneratorSuggestion("formatted_identifier", {"alphabet": "01", "width": 2, "prefix": "A-", "suffix": "", "start": 1}),
            "band": GeneratorSuggestion("sample_integer", {"min": 1, "max": 9}),
            "enabled": GeneratorSuggestion("sample_boolean", {"probability_true": 0.2}),
            "opened": GeneratorSuggestion("sample_date", {"start": "2020-01-01", "end": "2020-12-31"}),
            "observed": GeneratorSuggestion("sample_datetime", {"start": "2021-01-01T00:00:00Z", "end": "2021-12-31T00:00:00Z", "step_seconds": 60}),
            "follow_up": GeneratorSuggestion("sample_conditional_date", {"start": "2020-01-01", "end": "2021-01-10", "min_days": 1, "max_days": 3}, inputs={"parent_date": "opened"})},
        dependencies={"family": ["code"], "label": ["code"], "alias": ["family"], "band": ["family"],
                      "enabled": ["family", "band"], "opened": ["code"], "observed": ["code"], "follow_up": ["opened"]})
    data = bundle(list(fields))
    for table in data.tables:
        for column in table.columns[1:]:
            column.dtype = fields[column.name]
        table.columns[1].facts.append(Fact("unique", True, Evidence("schema_explicit", "synthetic fixture")))
    assignments = [ResourceAssignment(table.name + "." + field, "concept", "1", field,
        "Model-selected generator and declared determinants", anchor=field == "code")
        for table in data.tables for field in fields]
    return data, SharedPlan([resource], assignments)


def test_generated_associations_cover_types_composite_and_chained_dependencies_without_a_bank(tmp_path, monkeypatch):
    data, proposal = declaration(); reg = registry(tmp_path)
    prepared, trace = prepare_vocabularies(data, proposal, reg, population_hints={"default_rows": 10**9})
    resource = prepared.resources[0]; reg.add_vocabulary(resource)
    assert not resource.generator.materialize and resource.generator.capacity == 10**9
    assert resource.examples == resource.records == []
    assert field_capacities(resource, reg)["family"] == 2
    assert field_capacities(resource, reg)["alias"] == 2
    assert trace[0]["field_support_upper_bounds"]["code"] == 10**9

    import contracts.method_builder as builder
    original = builder.sample_records; calls = []
    def sample(registry, method, parameters, keys, context):
        calls.append((method.id, len(keys), context["contract_id"]))
        return original(registry, method, parameters, keys, context)
    monkeypatch.setattr(builder, "sample_records", sample)
    indices = list(range(200)) + [10**9 - 1]
    whole = records_at(resource, indices, reg)
    check_dependencies(resource, whole)
    assert len({row["code"] for row in whole}) == len(whole)
    assert {row["family"] for row in whole} <= {"A", "B"}
    assert all(row["opened"] < row["follow_up"] for row in whole)
    alias_step = next(s.id for s in resource.generator.steps if "alias" in s.outputs)
    alias_calls = [count for method, count, context in calls if context.endswith(":" + alias_step)]
    assert alias_calls == [len({row["family"] for row in whole})]
    assert whole == list(reversed(records_at(resource, list(reversed(indices)), reg)))
    assert whole == sum([records_at(resource, indices[start:start + 13], reg) for start in range(0, len(indices), 13)], [])
    assert reg.vocabulary_cache == {}
    reg.save()
    from contracts import Registry
    restored = Registry(tmp_path / "registry.json")
    assert records_at(restored.vocabulary("concept", "1"), indices, restored) == whole
    assert restored.vocabulary_cache == {}


def test_composite_determinant_order_is_not_a_different_law(tmp_path):
    data, proposal = declaration(); reg = registry(tmp_path)
    prepared, _ = prepare_vocabularies(data, proposal, reg)
    resource = prepared.resources[0]; reg.add_vocabulary(resource)
    first = records_at(resource, list(range(30)), reg)
    changed = deepcopy(resource)
    step = next(s for s in changed.generator.steps if "enabled" in s.outputs)
    step.key_fields.reverse()
    assert records_at(changed, list(range(30)), reg) == first


def test_unique_dependent_field_cannot_exceed_its_determinants_support(tmp_path):
    data, proposal = declaration(); reg = registry(tmp_path)
    for assignment in proposal.assignments:
        if assignment.field == "alias":
            assignment.unique = True
    with pytest.raises(ValueError, match="unique field alias.*support is at most 2"):
        prepare_vocabularies(data, proposal, reg, population_hints={"default_rows": 10})


def test_two_tables_reuse_associations_through_the_planner_and_population(tmp_path):
    from contracts import FakeAdapter, Planner
    from contracts.population import populate
    import json

    data, proposal = declaration()
    reg = registry(tmp_path)
    planner = Planner(reg, FakeAdapter([]), tmp_path / "planning", shared_plan=proposal,
                      population_hints={"default_rows": 40})
    results = planner.plan_bundle(data)
    assert all(result.validation.executable for result in results), [result.validation for result in results]
    columns = {column.name: column for column in data.tables[0].columns}
    for field, support in {"code": 40, "family": 2, "alias": 2}.items():
        definition = reg.find(columns[field].identity)
        assert definition.generation.cardinality.value["capacity"] == support
    for chunk_size in (3, 17):
        destination = tmp_path / f"population-{chunk_size}"
        populate(data, results, reg, destination, row_count=40, chunk_size=chunk_size)
        rows = json.loads((destination / "rows.json").read_text())
        if chunk_size == 3:
            first = rows
        else:
            assert rows == first
    left, right = ({row["code"]: row for row in first[table]} for table in ("Alpha", "Beta"))
    assert len(left) == len(right) == 40
    assert left.keys() == right.keys()
    for code, row in left.items():
        assert all(value == right[code][field] for field, value in row.items() if field != "id")
    assert reg.vocabulary_cache == {}


def test_supplied_records_use_typed_determinant_equality(tmp_path):
    reg = registry(tmp_path)
    resource = Vocabulary("typed", "1", {"coordinate": "decimal", "output": "string"}, EV,
        records=[{"coordinate": "-0.00", "output": "A"}, {"coordinate": "0", "output": "B"}],
        dependencies={"output": ["coordinate"]})
    with pytest.raises(ValueError, match="violates declared dependency"):
        reg.add_vocabulary(resource)


def test_decimal_coordinates_preserve_digits_beyond_default_decimal_precision():
    left = "1.1234567890123456789012345678901234567891"
    right = "1.1234567890123456789012345678901234567892"
    assert _normalized(left, "decimal") != _normalized(right, "decimal")
    assert _normalized("1.000", "decimal") == _normalized("1", "decimal")
