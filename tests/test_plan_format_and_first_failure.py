"""Exact model serialization and single-attempt defaults, without live inference."""
import json
from types import SimpleNamespace

from jsonschema import Draft202012Validator
import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.demo import demo_bundle
from contracts.models import GenerationPolicy
from contracts.shared_models import shared_plan_schema
from contracts.shared_planning import SHARED_PROMPT
from contracts.semantic import SEMANTIC_PROMPT
from contracts.llm import SYSTEM_PROMPT
from scripts.pipeline_options import generation_policy


def decision_validator():
    return Draft202012Validator(shared_plan_schema(semantic_only=True)["properties"]["decisions"]["items"])


def aggregate():
    return {"target": "Summary.result", "kind": "aggregate", "rationale": "A mechanical format fixture; the test chooses the law.",
            "sources": [{"attribute_ref": "Observations.measure"}], "parameters": {"function": "sum", "scale": 2},
            "group_path": ["Observations.owner", "Owners.summary"]}


def test_shared_aggregate_schema_accepts_model_selected_functions_and_both_path_formats():
    validator = decision_validator()
    for function in ("sum", "count", "min", "max", "mean"):
        value = aggregate(); value["parameters"]["function"] = function
        assert validator.is_valid(value)
    direct = aggregate(); direct.pop("group_path"); direct["group_ref"] = "Observations.summary"
    assert validator.is_valid(direct)


@pytest.mark.parametrize("missing", ["sources", "parameters", "group_path"])
def test_incomplete_aggregate_is_not_offered_as_a_schema_valid_response(missing):
    value = aggregate(); value.pop(missing)
    assert not decision_validator().is_valid(value)


def test_misplaced_aggregate_fields_and_textual_paths_are_rejected_by_output_schema():
    validator = decision_validator()
    misplaced = {"target": "Summary.result", "kind": "aggregate", "rationale": "Incomplete format fixture",
                 "parameter_bindings": {"function": "sum", "scale": ".2", "group_path": "a -> b"}}
    assert not validator.is_valid(misplaced)
    bad_path = aggregate(); bad_path["group_path"] = "a -> b"
    assert not validator.is_valid(bad_path)
    bad_scale = aggregate(); bad_scale["parameters"]["scale"] = ".2"
    assert not validator.is_valid(bad_scale)


def test_formula_schema_requires_the_model_to_supply_inputs_and_expression():
    validator = decision_validator()
    value = {"target": "Observations.result", "kind": "formula", "rationale": "Mechanical format test",
             "sources": [{"attribute_ref": "Observations.a"}, {"attribute_ref": "Observations.b"}],
             "expression": {"op": "add", "args": [{"column": "Observations.a"}, {"column": "Observations.b"}]}}
    assert validator.is_valid(value)
    value["expression"]["op"] = "multiply"
    assert validator.is_valid(value)  # The interface does not choose the business operation.
    value.pop("expression")
    assert not validator.is_valid(value)


def test_older_policy_file_does_not_silently_enable_repairs(tmp_path):
    path = tmp_path / "policy.json"; path.write_text(json.dumps({"repair_budget": 2}))
    args = SimpleNamespace(policy=path, repair_budget=None, max_resources=None, max_resource_items=None)
    assert GenerationPolicy().repair_budget == generation_policy(args).repair_budget == 0
    args.repair_budget = 1
    assert generation_policy(args).repair_budget == 1


def test_first_global_failure_is_saved_and_does_not_request_a_repair(tmp_path):
    registry = Registry(); install_builtins(registry)
    provider = FakeAdapter([{"version": "4", "unexpected": "malformed mechanical fixture"}])
    planner = Planner(registry, provider, tmp_path, planning_mode="shared")
    with pytest.raises(ValueError):
        planner.plan_shared(demo_bundle())
    assert len(list((tmp_path / "shared_planning").glob("*/request-*.json"))) == 1
    assert len(list((tmp_path / "shared_planning").glob("*/response-*.txt"))) == 1
    assert (tmp_path / "pending_review.json").exists()
    assert not list((tmp_path / "shared_planning").glob("*/request-1.json"))


def test_bundle_stops_before_calling_a_model_for_later_tables_after_failure(tmp_path):
    registry = Registry(); install_builtins(registry)
    provider = FakeAdapter([{"unrecognized": "invalid proposal"}])
    planner = Planner(registry, provider, tmp_path)
    results = planner.plan_bundle(demo_bundle())
    assert len(results) == 1 and not results[0].validation.executable
    assert (tmp_path / "pending_review.json").exists()


def test_active_prompts_have_no_retail_formula_or_target_rules():
    for prompt in (SHARED_PROMPT, SEMANTIC_PROMPT, SYSTEM_PROMPT):
        lower = prompt.lower()
        assert not any(text in lower for text in ("purchase total", "sale.sale amount", "quantity*price", "customer account"))
    assert 'column_reviews.disposition="decision"' in SHARED_PROMPT
    assert "parameters.function" in SHARED_PROMPT and "parameter_bindings" in SHARED_PROMPT
