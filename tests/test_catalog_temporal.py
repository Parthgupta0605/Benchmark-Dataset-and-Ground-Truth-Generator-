import copy
from datetime import timedelta

import pytest
from rdflib import Graph

from contracts import FakeAdapter, Planner, Registry, adapt_schema, generator_catalog, install_builtins
from contracts.catalog import TYPE_POLICY
from contracts.demo import demo_bundle, reviewed_profile, reviewed_response
from contracts.llm import build_request
from contracts.method_builder import accept_method, mechanically_validate, sample_attribute, typed
from contracts.models import (PROTOTYPE_TYPES, AttributeContract, Binding, ContractRef, Evidence,
    Identity, InputBundle, InputColumn, InputTable, MethodSpec, OntologyContext, Parameter, Proposal)
from contracts.profiles import distribution_sample_report, profile_issues
from contracts.registry import contract_id
from contracts.temporal import parse_timestamp, temporal_grid
from contracts.validator import check_feasibility, validate
from core.model import Column, SchemaSet, TableSchema
from examples.contracts.saved_response_provider import input_fingerprint

EV = Evidence("llm_proposed", "reviewed-temporal-fixture", "Explicit synthetic bounds for mechanical testing")


@pytest.fixture
def registry():
    registry = Registry()
    install_builtins(registry)
    return registry


def definition(dtype, params=None):
    identity = Identity("urn:test:Event", "urn:test:" + dtype)
    if dtype == "date":
        params = params or {"start": "2024-02-28", "end": "2024-03-01"}
        family, pattern = "uniform_date", {"kind": "iso_date", "format": "YYYY-MM-DD"}
        capacity = temporal_grid(dtype, params)[2]
    elif dtype == "datetime":
        params = params or {"start": "2024-02-29T23:59:00+05:30", "end": "2024-03-01T00:01:00+05:30", "step_seconds": 30}
        family, pattern = "uniform_datetime", {"kind": "iso_datetime", "timezone": "UTC", "precision": "second"}
        capacity = temporal_grid(dtype, params)[2]
    else:
        params = params or {"probability_true": 0.7}
        family, pattern = "bernoulli", {"kind": "boolean"}
        capacity = 2 if 0 < params["probability_true"] < 1 else 1
    profile = reviewed_profile(family, {name: name for name in params}, pattern,
        "A declared synthetic prior; the example establishes execution, not real-world timing or frequencies.", EV, capacity=capacity)
    return AttributeContract(contract_id(identity), "1", identity, dtype, "temporal" if dtype != "boolean" else "flag",
        EV, ContractRef("sample_" + dtype, "1"), parameters={k: Parameter(v, EV) for k, v in params.items()}, generation=profile)


def bundle_and_proposal(definitions):
    columns = [InputColumn("events." + d.dtype, d.dtype, d.dtype, d.identity) for d in definitions]
    bundle = InputBundle(OntologyContext("reviewed-test", "v1"), [InputTable("events", "Events", ["urn:test:Event"], columns)])
    proposal = Proposal("events", definitions, [], [Binding(c.id, ContractRef(d.id, d.version), "base") for c, d in zip(columns, definitions)],
        assumptions=["Bounds and probabilities are explicit synthetic choices."], row_meaning=Parameter("one event per entity", EV))
    return bundle, proposal


@pytest.mark.parametrize("dtype", ["date", "datetime", "boolean"])
def test_supported_generators_execute_their_profiles(registry, dtype):
    d = definition(dtype)
    bundle, proposal = bundle_and_proposal([d])
    report = validate(proposal, bundle, registry)
    assert report.executable, report
    assert not profile_issues(d)
    registry.add_contract(d)
    ref = ContractRef(d.id, "1")
    values = sample_attribute(registry, ref, list(range(3000)), 42)
    assert all(typed(v, dtype) for v in values)
    assert distribution_sample_report(d, values)["passed"]
    assert sample_attribute(registry, ref, [9, 1, 9], 42) == [values[9], values[1], values[9]]
    if dtype == "date":
        assert set(values) == {"2024-02-28", "2024-02-29", "2024-03-01"}
    if dtype == "datetime":
        start = parse_timestamp(d.parameters["start"].value)
        assert len(set(values)) == 5
        assert all((parse_timestamp(v) - start) % timedelta(seconds=30) == timedelta(0) for v in values)
        assert all(v.endswith("Z") for v in values)


@pytest.mark.parametrize("dtype,params,expected", [
    ("date", {"start": "2024-02-29", "end": "2024-02-29"}, "2024-02-29"),
    ("datetime", {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T00:00:01Z", "step_seconds": 5}, "2024-01-01T00:00:00Z"),
    ("boolean", {"probability_true": 0}, False),
    ("boolean", {"probability_true": 1}, True),
])
def test_singleton_domains_are_exact(registry, dtype, params, expected):
    d = definition(dtype, params)
    registry.add_contract(d)
    assert sample_attribute(registry, ContractRef(d.id, "1"), [1, 2, 3], 99) == [expected] * 3


@pytest.mark.parametrize("dtype,value", [
    ("date", "2023-02-29"), ("date", "2024-2-29"), ("date", "20240229"),
    ("datetime", "2024-02-29"), ("datetime", "2024-02-29T12:00:00"),
    ("datetime", "2024-02-29T12:00:00+05:30"), ("datetime", "2024-02-29T12:00:00.1Z"),
    ("datetime", "2024-02-30T12:00:00Z"), ("boolean", 1), ("number", 1.2), ("json", {}),
])
def test_noncanonical_or_unsupported_outputs_are_rejected(dtype, value):
    assert not typed(value, dtype)


@pytest.mark.parametrize("dtype,change", [
    ("date", {"start": "2023-02-29"}), ("date", {"end": "2024-01-01"}),
    ("datetime", {"start": "2024-02-29T23:59:00"}), ("datetime", {"step_seconds": 0}),
    ("datetime", {"step_seconds": 1.5}), ("boolean", {"probability_true": 1.1}),
])
def test_invalid_parameters_never_become_ready(registry, dtype, change):
    d = definition(dtype)
    d.parameters.update({name: Parameter(v, EV) for name, v in change.items()})
    bundle, proposal = bundle_and_proposal([d])
    report = validate(proposal, bundle, registry)
    assert not report.executable
    assert {"generation_profile", "parameters"} & {i.code for i in report.issues}
    assert not mechanically_validate(registry.method(d.method).spec, {k: v.value for k, v in d.parameters.items()})["passed"]


def test_timestamp_equivalent_bounds_do_not_depend_on_machine_timezone(registry):
    a = definition("datetime", {"start": "2024-02-29T23:59:00+05:30", "end": "2024-03-01T00:01:00+05:30", "step_seconds": 30})
    b = copy.deepcopy(a)
    b.parameters["start"].value = "2024-02-29T18:29:00Z"
    b.parameters["end"].value = "2024-02-29T18:31:00Z"
    registry.add_contract(a)
    expected = sample_attribute(registry, ContractRef(a.id, "1"), list(range(100)), 17)
    other = Registry()
    install_builtins(other)
    other.add_contract(b)
    assert sample_attribute(other, ContractRef(b.id, "1"), list(range(100)), 17) == expected


def test_temporal_constraints_and_finite_unique_capacity_are_enforced(registry):
    d = definition("date")
    d.constraints = {"min": Parameter("2024-02-29", EV), "max": Parameter("2024-03-01", EV)}
    bundle, proposal = bundle_and_proposal([d])
    assert "bounds" in {i.code for i in validate(proposal, bundle, registry).issues}
    registry.add_contract(d)
    with pytest.raises(ValueError, match="bounds"):
        sample_attribute(registry, ContractRef(d.id, "1"), list(range(100)), 42)
    d.constraints = {"unique": Parameter(True, EV)}
    d.generation.duplicates.value["policy"] = "unique_per_entity"
    assert check_feasibility(proposal, registry, 4)[0].code == "finite_domain"


def test_timestamp_profile_must_state_zone_precision_and_grid_capacity(registry):
    d = definition("datetime")
    d.generation.pattern.value.pop("timezone")
    d.generation.cardinality.value["capacity"] = 1000
    assert len(profile_issues(d)) == 2


def test_catalog_contains_accepted_methods_and_remains_extensible(registry):
    spec = MethodSpec("pending_name", "1", "Awaiting checks", {"value": "string"}, {"type": "object"})
    registry.add_method(spec)
    catalog = generator_catalog(registry)
    assert catalog["extensible"] is True
    assert set(catalog["type_policy"]["supported_types"]) == set(PROTOTYPE_TYPES)
    ids = {entry["id"] for entry in catalog["generators"]}
    assert {"sample_date", "sample_datetime", "sample_boolean"} <= ids
    assert "pending_name" not in ids
    assert catalog["pending_generators"][0]["id"] == "pending_name"
    assert all("implementation" not in entry for entry in catalog["generators"])
    catalog["type_policy"]["supported_types"].clear()
    assert TYPE_POLICY["supported_types"]  # request mutation cannot change future catalogs


def test_provider_request_restricts_output_types_but_allows_new_methods(registry, tmp_path):
    bundle = demo_bundle()
    payload = Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0])
    request = build_request(payload)
    assert request.payload["generator_catalog"]["extensible"]
    props = request.response_schema["properties"]
    assert props["definitions"]["items"]["properties"]["dtype"]["enum"] == list(PROTOTYPE_TYPES)
    assert props["methods"]["items"]["properties"]["outputs"]["additionalProperties"]["enum"] == list(PROTOTYPE_TYPES)
    assert "methods" in props and "implementation" in props["methods"]["items"]["properties"]


@pytest.mark.parametrize("dtype", ["number", "json"])
def test_unsupported_input_stops_before_model_inference(registry, tmp_path, dtype):
    bundle = demo_bundle()
    bundle.tables[0].columns[1].dtype = dtype
    provider = FakeAdapter([])
    result = Planner(registry, provider, tmp_path).plan(bundle, "persons")
    assert result.validation.status == "needs_resolution"
    assert result.validation.issues[0].code == "unsupported_type"
    assert not provider.requests and not registry.data.contracts


def test_input_adapter_maps_temporal_types_without_coercing_floats():
    schema = SchemaSet({"Event": TableSchema("Event", [
        Column("Day", "urn:test:day", "xsd:date", source_concept="urn:test:Event"),
        Column("Moment", "urn:test:moment", "xsd:dateTime", source_concept="urn:test:Event"),
        Column("Stamp", "urn:test:stamp", "xsd:dateTimeStamp", source_concept="urn:test:Event"),
        Column("Float", "urn:test:float", "xsd:double", source_concept="urn:test:Event"),
    ], ["urn:test:Event"])})
    bundle = adapt_schema(schema, Graph())
    assert [c.dtype for c in bundle.tables[0].columns] == ["date", "datetime", "datetime", "number"]


def test_new_python_method_is_pending_then_available_and_reusable(registry, tmp_path):
    bundle = demo_bundle()
    request = build_request(Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0]))
    proposal = reviewed_response(request)
    spec = MethodSpec("reviewed_new_name", "1", "Entity-stable synthetic name", {"value": "string"},
        {"type": "object", "properties": {"prefix": {"type": "string"}}, "required": ["prefix"], "additionalProperties": False},
        implementation='def generate(context, parameters, entity_keys):\n    return [{"value": parameters["prefix"] + str(key)} for key in entity_keys]\n')
    proposal.methods = [spec]
    proposal.definitions[1].method = ContractRef(spec.id, "1")
    assert validate(proposal, bundle, registry).status == "needs_resolution"
    report = accept_method(registry, spec, {"prefix": "Person"})
    assert report["passed"], report
    result = Planner(registry, FakeAdapter([proposal]), tmp_path).plan(bundle, "persons")
    assert result.validation.executable
    entry = next(e for e in generator_catalog(registry)["generators"] if e["id"] == spec.id)
    assert entry["implementation_hash"] and "implementation" not in entry
    assert entry["outputs"] == {"value": "string"}


def test_saved_proposals_allow_catalog_growth_but_reject_type_policy_changes(registry, tmp_path):
    bundle = demo_bundle()
    payload = Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0])
    fingerprint = input_fingerprint(payload)
    changed = copy.deepcopy(payload)
    changed["generator_catalog"]["generators"].clear()
    assert input_fingerprint(changed) == fingerprint
    changed["generator_catalog"]["type_policy"]["supported_types"].remove("date")
    assert input_fingerprint(changed) != fingerprint
