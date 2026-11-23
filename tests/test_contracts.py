import copy
import json
import os
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import pytest
from rdflib import Graph

from contracts import FakeAdapter, Planner, Registry, adapt_schema, install_builtins
from contracts.demo import NS, demo_bundle, reviewed_response, reviewed_profile
from contracts.expressions import evaluate
from contracts.llm import build_request
from contracts.method_builder import accept_method, mechanically_validate, sample_attribute, sample_binding
from contracts.models import (AttributeContract, ContractRef, Dependency, Evidence, Expression,
    Fact, GenerationPolicy, Identity, InputColumn, InputTable, MethodSpec, Parameter, Proposal,
    Resource, decode, json_schema)
from contracts.registry import contract_id
from contracts.validator import check_feasibility, validate
from ontology.parser import parse_ontology
from ontology.schema_builder import BuildConfig, build_schemata

ONTOLOGIES = Path(__file__).resolve().parents[1] / "ontologies"


@pytest.fixture
def registry():
    result = Registry()
    install_builtins(result)
    return result


def proposal_for(bundle, table_id, registry):
    planner = Planner(registry, None, ".unused-test-output")
    table = next(t for t in bundle.tables if t.id == table_id)
    return reviewed_response(build_request(planner._payload(bundle, table)))


def codes(report):
    return {i.code for i in report.issues}


def test_full_example_reuses_contracts_and_entity_values(tmp_path, registry):
    bundle = demo_bundle()
    provider = FakeAdapter(reviewed_response)
    planner = Planner(registry, provider, tmp_path)
    results = planner.plan_bundle(bundle)
    assert all(r.validation.executable for r in results)
    assert all(r.validation.status == "ready_with_assumptions" for r in results)
    person, account, organization, orders = [r.proposal for r in results]
    name = next(b for b in person.bindings if b.column_id == "persons.name")
    holder = next(b for b in account.bindings if b.column_id == "accounts.holder_name")
    assert name.contract == holder.contract
    assert name.contract != organization.bindings[0].contract
    assert account.definitions[0].identity.owner_iri == NS + "Account"
    assert len(account.definitions) == 1
    values = sample_binding(registry, holder, [10, 20, 30], {NS + "accountHolder": {10: 7, 20: 9, 30: 7}}, 42)
    assert values[0] == values[2]
    assert values[0] == sample_attribute(registry, name.contract, [7], 42)[0]
    assert values[0] != values[1]
    groups = results[-1].validation.execution_order
    positions = {c: i for i, group in enumerate(groups) for c in group}
    assert positions["orders.quantity"] < positions["orders.subtotal"]
    assert positions["orders.unit_price"] < positions["orders.subtotal"]
    assert evaluate(orders.dependencies[0].expression,
                    {"orders.quantity": 3, "orders.unit_price": "1.005"}, 2) == Decimal("3.02")
    assert list(tmp_path.glob("runs/*/accounts/bindings.json"))


def test_cache_works_across_providers_and_population_settings(tmp_path, registry):
    bundle = demo_bundle()
    provider = FakeAdapter(reviewed_response)
    planner = Planner(registry, provider, tmp_path)
    first = planner.plan_bundle(bundle)
    calls = len(provider.requests)
    # A different provider with no responses would fail if called.
    reused = Planner(registry, FakeAdapter([]), tmp_path).plan_bundle(bundle)
    assert all(r.cache_hit for r in reused)
    assert len(provider.requests) == calls
    assert all(not check_feasibility(r.proposal, registry, 100) for r in reused)
    assert all(not check_feasibility(r.proposal, registry, 1000) for r in reused)
    assert first[0].proposal.definitions
    assert not reused[0].proposal.definitions


def test_registry_reuse_without_a_plan_cache(tmp_path, registry):
    bundle = demo_bundle()
    Planner(registry, FakeAdapter(reviewed_response), tmp_path / "one").plan_bundle(bundle)
    provider = FakeAdapter(reviewed_response)
    results = Planner(registry, provider, tmp_path / "two").plan_bundle(bundle)
    assert all(not r.proposal.definitions for r in results)
    assert all(not request.payload["missing_contract_ids"] for request in provider.requests)
    # Dependency inspection is still allowed; reused attribute inference is not requested.
    assert results[-1].proposal.dependencies


def test_registry_disk_roundtrip_and_immutable_versions(tmp_path, registry):
    registry.path = tmp_path / "registry.json"
    result = Planner(registry, FakeAdapter(reviewed_response), tmp_path).plan(demo_bundle(), "persons")
    reloaded = Registry(registry.path)
    definition = copy.deepcopy(result.proposal.definitions[1])
    assert reloaded.get(ContractRef(definition.id, definition.version)) == definition
    definition.parameters["prefix"].value = "Changed"
    with pytest.raises(ValueError, match="immutable"):
        reloaded.add_contract(definition)


@pytest.mark.parametrize("mutation,expected", [
    (lambda p: p.bindings.pop(), "coverage"),
    (lambda p: p.bindings.append(copy.deepcopy(p.bindings[0])), "duplicate_binding"),
    (lambda p: p.definitions[0].constraints.pop("unique"), "primary_key"),
    (lambda p: setattr(p.definitions[0], "dtype", "string"), "dtype"),
])
def test_malformed_and_incompatible_contracts_fail(registry, mutation, expected):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "persons", registry)
    mutation(proposal)
    report = validate(proposal, bundle, registry)
    assert report.status == "failed" and expected in codes(report)


def test_repair_receives_previous_response_and_precise_errors(tmp_path, registry):
    def respond(request):
        if "repair" not in request.payload:
            return '{"table_id": "persons"}'
        assert request.payload["repair"]["errors"][0]["code"] == "response_format"
        assert "persons" in request.payload["repair"]["previous_response"]
        return reviewed_response(request)
    provider = FakeAdapter(respond)
    result = Planner(registry, provider, tmp_path, GenerationPolicy(repair_budget=1)).plan(demo_bundle(), "persons")
    assert result.repairs == 1 and result.validation.executable
    assert len(provider.requests) == 2


def test_repair_budget_is_bounded(tmp_path, registry):
    provider = FakeAdapter(["not json"] * 3)
    result = Planner(registry, provider, tmp_path, GenerationPolicy(repair_budget=2)).plan(demo_bundle(), "persons")
    assert result.validation.status == "failed" and result.repairs == 2
    assert len(provider.requests) == 3
    assert not registry.data.contracts


def test_explicit_vs_assumed_formula_and_rounding(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "order_lines", registry)
    assert validate(proposal, bundle, registry).executable
    proposal.dependencies[0].evidence = Evidence("schema_explicit", "invented-input-fact")
    assert "provenance" in codes(validate(proposal, bundle, registry))
    bundle.tables[-1].facts = []
    proposal.dependencies[0].evidence = Evidence("llm_proposed", "synthetic multiplication", "Tax treatment is unknown")
    assert validate(proposal, bundle, registry).status == "ready_with_assumptions"
    assert validate(proposal, bundle, registry, GenerationPolicy(allow_synthetic_assumptions=False)).status == "needs_resolution"
    proposal.dependencies[0].inputs.pop()
    assert "expression_inputs" in codes(validate(proposal, bundle, registry))


def test_units_and_explicit_numeric_bounds(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "order_lines", registry)
    operation = proposal.dependencies[0]
    operation.expression.op = "add"
    for column, definition, unit in zip(bundle.tables[-1].columns[:2], proposal.definitions[:2], ["USD", "years"]):
        column.identity.context["unit"] = unit
        definition.id = contract_id(definition.identity)
        for binding in proposal.bindings:
            if binding.column_id == column.id:
                binding.contract = ContractRef(definition.id, "1")
    assert "units" in codes(validate(proposal, bundle, registry))
    bundle = demo_bundle()
    bundle.tables[-1].columns[0].facts.append(Fact("min", 5, Evidence("schema_explicit", "quantity-minimum")))
    proposal = proposal_for(bundle, "order_lines", registry)
    assert "explicit_constraint" in codes(validate(proposal, bundle, registry))
    proposal.definitions[0].constraints["min"] = Parameter(5, Evidence("schema_explicit", "quantity-minimum"))
    assert "bounds" in codes(validate(proposal, bundle, registry))


def test_entity_path_cannot_be_rewritten(registry):
    bundle = demo_bundle()
    person = proposal_for(bundle, "persons", registry)
    for definition in person.definitions:
        registry.add_contract(definition)
    account = proposal_for(bundle, "accounts", registry)
    account.bindings[-1].entity_path = []
    assert "entity_path" in codes(validate(account, bundle, registry))
    bundle.tables[1].columns[1].foreign_column = "missing"
    assert "foreign_endpoint" in codes(validate(account, bundle, registry))


def test_pending_method_and_missing_resource_are_not_executable(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "persons", registry)
    spec = MethodSpec("domain_name", "1", "Domain-specific name", {"value": "string"},
        {"type": "object", "properties": {"prefix": {"type": "string"}}}, resources=["missing-dictionary"])
    proposal.methods = [spec]
    proposal.definitions[1].method = ContractRef(spec.id, spec.version)
    report = validate(proposal, bundle, registry)
    assert report.status == "needs_resolution" and not report.executable
    assert {"method_pending", "resource_missing"} <= codes(report)


@pytest.mark.skipif(os.name != "posix", reason="generated worker needs POSIX resource limits")
def test_new_method_requires_mechanical_acceptance(registry):
    spec = MethodSpec("custom_label", "1", "Reviewed synthetic label", {"value": "string"},
        {"type": "object", "properties": {"prefix": {"type": "string"}}, "required": ["prefix"], "additionalProperties": False},
        implementation='def generate(context, parameters, entity_keys):\n    return [{"value": parameters["prefix"] + str(key)} for key in entity_keys]\n')
    registry.add_method(spec)
    assert registry.method(ContractRef(spec.id, "1")).state == "proposed"
    report = accept_method(registry, spec, {"prefix": "Example "})
    assert report["passed"], report
    assert registry.method(ContractRef(spec.id, "1")).state == "accepted"
    assert registry.method(ContractRef(spec.id, "1")).implementation_hash


@pytest.mark.parametrize("source", [
    'def generate(context, parameters, entity_keys):\n    return [{"value": "a"}, {"value": "b"}, {"value": "c"}]',
    'def generate(context, parameters, entity_keys):\n    return [{"value": 7} for key in entity_keys]',
    'import os\ndef generate(context, parameters, entity_keys):\n    return []',
    'def generate(context, parameters, entity_keys):\n    return open("secret").read()',
    'def generate(context, parameters, entity_keys):\n    while True:\n        pass',
])
def test_bad_methods_fail_without_acceptance(source, registry):
    spec = MethodSpec("bad", "1", "Invalid implementation", {"value": "string"}, {"type": "object"}, implementation=source)
    report = accept_method(registry, spec, {})
    assert not report["passed"]
    assert registry.method(ContractRef("bad", "1")).state == "proposed"


@pytest.mark.skipif(os.name != "posix", reason="generated worker needs POSIX resource limits")
def test_unknown_validation_conditions_require_local_validator():
    spec = MethodSpec("domain_check", "1", "Needs domain validator", {"value": "string"}, {"type": "object"},
        implementation='def generate(context, parameters, entity_keys):\n    return [{"value": str(key)} for key in entity_keys]',
        validation_conditions=["valid_real_code"])
    assert not mechanically_validate(spec, {})["passed"]
    assert mechanically_validate(spec, {}, checks={"valid_real_code": lambda records, params, context: True})["passed"]


def test_cycles_require_resolution(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "order_lines", registry)
    proposal.dependencies.append(Dependency("cycle", "formula", ["orders.subtotal"], ["orders.quantity"],
        Evidence("llm_proposed", "cycle-demo"), expression=Expression("add", [{"column": "orders.subtotal"}, {"literal": 1}])))
    proposal.definitions[0].generation.dependencies.value = [{"kind": "formula", "inputs": [proposal.definitions[2].id]}]
    report = validate(proposal, bundle, registry)
    assert report.status == "needs_resolution" and "cycle" in codes(report)
    assert not report.execution_order


def test_aggregate_scope_is_not_row_local(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "order_lines", registry)
    operation = proposal.dependencies[0]
    operation.kind, operation.scope, operation.expression = "aggregate", "row", None
    assert "aggregate_scope" in codes(validate(proposal, bundle, registry))
    operation.scope, operation.source_table = "cross_table", "order_lines"
    operation.phase = "after_source_population"
    operation.group_keys = ["orders.quantity"]
    operation.parameters = {"function": Parameter("sum", Evidence("llm_proposed", "example-sum"))}
    assert "aggregate_scope" not in codes(validate(proposal, bundle, registry))


def test_finite_domain_check_is_runtime_only(registry):
    proposal = proposal_for(demo_bundle(), "order_lines", registry)
    proposal.definitions[0].constraints["unique"] = Parameter(True, Evidence("policy_default", "example-uniqueness"))
    assert not check_feasibility(proposal, registry, 20)
    assert check_feasibility(proposal, registry, 21)[0].code == "finite_domain"


def test_json_schema_and_decoder_agree_on_basic_structure():
    schema = json_schema(Proposal)
    assert schema["additionalProperties"] is False and "bindings" in schema["required"]
    with pytest.raises(ValueError):
        decode(GenerationPolicy, {"repair_budget": True})
    with pytest.raises(ValueError):
        decode(GenerationPolicy, {"model": "hardcoded"})


def test_input_adapter_keeps_unknowns_and_owl_semantics():
    path = ONTOLOGIES / "toy_merge_direction.ttl"
    schema = build_schemata(parse_ontology(path))
    bundle = adapt_schema(schema, path)
    assert len(bundle.tables) == len(schema.tables)
    person = next(t for t in bundle.tables if t.name == "Person")
    gender = next(c for c in person.columns if c.name == "Gender")
    assert gender.identity.property_iri.endswith("#gender")
    assert not any(f.predicate in ("unique", "nullable") for f in gender.facts)
    assert person.row_meaning is None
    assert bundle.ontology.reasoning == "none" and bundle.ontology.content_hash
    again = adapt_schema(schema, path)
    assert asdict(bundle) == asdict(again)


def test_restrictions_retained_without_global_sql_inference():
    path = ONTOLOGIES / "toy_restriction.ttl"
    bundle = adapt_schema(build_schemata(parse_ontology(path)), path)
    instrument = next(t for t in bundle.tables if t.name == "Instrument")
    assert any(f.predicate.endswith("onProperty") for f in instrument.facts)
    assert any(f.predicate.endswith("someValuesFrom") for f in instrument.facts)


def test_unresolved_imports_and_missing_identity_are_reported(tmp_path):
    path = tmp_path / "ontology.ttl"
    path.write_text('@prefix owl: <http://www.w3.org/2002/07/owl#> . <https://example.org/root> a owl:Ontology; owl:imports <https://example.org/missing> .')
    from core.model import Column, SchemaSet, TableSchema
    schema = SchemaSet()
    schema.add(TableSchema("Unknown", [Column("value")]))
    bundle = adapt_schema(schema, path)
    assert bundle.ontology.unresolved_imports == ["https://example.org/missing"]
    assert bundle.tables[0].columns[0].identity is None
    assert bundle.unresolved


def test_explicit_formula_cannot_change_while_retaining_its_source(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "order_lines", registry)
    proposal.dependencies[0].expression.op = "add"
    assert "explicit_formula" in codes(validate(proposal, bundle, registry))


def test_joint_contract_fields_share_one_entity_namespace(tmp_path, registry):
    spec = MethodSpec("coherent_address", "1", "Reviewed synthetic compatible tuples", 
        {"city": "string", "state": "string", "country": "string"}, {"type": "object"},
        implementation="def generate(context, parameters, entity_keys):\n    return [{'city': 'Example City', 'state': 'Example State', 'country': 'Example Country'} for key in entity_keys]\n")
    if os.name != "posix":
        pytest.skip("generated worker needs POSIX resource limits")
    assert accept_method(registry, spec, {})["passed"]
    bundle = demo_bundle()
    columns = [InputColumn("addresses." + field, field, "string", Identity(NS + "Address", NS + field))
               for field in spec.outputs]
    table = InputTable("addresses", "Addresses", [NS + "Address"], columns)
    bundle.tables.append(table)
    ev = Evidence("llm_proposed", "synthetic address tuples")
    definitions = [AttributeContract(contract_id(c.identity), "1", c.identity, "string", "structured_value", ev,
        ContractRef(spec.id, "1"), output_field=c.name, joint_group="address-components",
        generation=reviewed_profile("joint", {}, {"kind": "synthetic_address_component"},
            "These fictional address components are one coherent reviewed tuple, not real geography.", ev)) for c in columns]
    from contracts.models import Binding
    bindings = [Binding(c.id, ContractRef(d.id, "1"), "base") for c, d in zip(columns, definitions)]
    operation = Dependency("address-components", "joint", [], [c.id for c in columns], ev, "entity",
        method=ContractRef(spec.id, "1"), output_fields={c.id: c.name for c in columns})
    proposal = Proposal(table.id, definitions, [], bindings, [operation], assumptions=["Synthetic tuples"],
        row_meaning=Parameter("one row per address", ev))
    report = validate(proposal, bundle, registry)
    assert report.executable, report
    assert sorted(c.id for c in columns) == report.execution_order[0]
    for definition in definitions:
        registry.add_contract(definition)
    assert [sample_attribute(registry, b.contract, [7])[0] for b in bindings] == ["Example City", "Example State", "Example Country"]
    proposal.dependencies[0].output_fields.pop("addresses.country")
    assert "operation_output_mapping" in codes(validate(proposal, bundle, registry))


def test_external_and_factual_resources_cannot_self_certify(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "persons", registry)
    proposal.resources = [Resource("translations", "translation", Evidence("llm_proposed", "model dictionary"),
        items=[{"US": "United States"}], resolved=True, assurance="model says correct")]
    assert "semantic_resource" in codes(validate(proposal, bundle, registry))
    proposal.resources[0].kind = "dictionary"
    proposal.resources[0].location = "https://example.org/data.json"
    assert "resource_unavailable" in codes(validate(proposal, bundle, registry))


def test_invalid_parameter_schema_and_bounds_fail_cleanly(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "order_lines", registry)
    proposal.definitions[0].parameters["max"].value = -1
    assert "bounds" in codes(validate(proposal, bundle, registry))
    spec = MethodSpec("broken_schema", "1", "Malformed schema", {"value": "integer"}, {"type": []})
    proposal.methods = [spec]
    proposal.definitions[0].method = ContractRef(spec.id, "1")
    assert "parameters" in codes(validate(proposal, bundle, registry))


def test_normalized_ids_survive_display_name_changes():
    path = ONTOLOGIES / "toy_paper_fig1.ttl"
    schema = build_schemata(parse_ontology(path))
    original = adapt_schema(schema, path)
    table = schema.tables.pop("Organization")
    table.name = "Issuer Display Name"
    schema.tables[table.name] = table
    from core.model import ForeignKey
    for candidate in schema.tables.values():
        for column in candidate.columns:
            column.name = "Renamed " + column.name
            if column.foreign_key:
                fk = column.foreign_key
                column.foreign_key = ForeignKey(table.name if fk.table == "Organization" else fk.table, "Renamed " + fk.column)
    renamed = adapt_schema(schema, path)
    before = {c.property_iri: c.id for t in original.tables for c in t.columns}
    after = {c.property_iri: c.id for t in renamed.tables for c in t.columns}
    assert before == after


def test_unknown_json_fields_and_nonfinite_values_are_rejected(registry):
    data = asdict(proposal_for(demo_bundle(), "persons", registry))
    data["bindings"][0]["contract"]["dummy"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        decode(Proposal, data)
    data = asdict(proposal_for(demo_bundle(), "order_lines", registry))
    data["definitions"][0]["parameters"]["max"]["value"] = float("nan")
    with pytest.raises(ValueError):
        decode(Proposal, data)


def test_response_cannot_switch_the_requested_table(tmp_path, registry):
    def wrong_table(request):
        proposal = reviewed_response(request)
        proposal.table_id = "organizations"
        return proposal
    result = Planner(registry, FakeAdapter(wrong_table), tmp_path,
                     GenerationPolicy(repair_budget=0)).plan(demo_bundle(), "persons")
    assert result.validation.status == "failed"
    assert "response_table" in codes(result.validation)
    assert not registry.data.contracts


def test_cross_table_cycle_is_reported_even_with_independent_ids(registry):
    bundle = demo_bundle()
    bundle.tables[0].columns.append(InputColumn("persons.account_id", "Account ID", "integer",
        Identity(NS + "Account", NS + "id"), NS + "account", [NS + "account"],
        foreign_table="accounts", foreign_column="accounts.id"))
    proposal = proposal_for(bundle, "persons", registry)
    assert "cross_table_cycle" in codes(validate(proposal, bundle, registry))


def test_new_reference_contract_cannot_omit_its_canonical_generator(registry):
    bundle = demo_bundle()
    proposal = proposal_for(bundle, "accounts", registry)
    report = validate(proposal, bundle, registry)
    assert not report.executable
    assert "method_missing" in codes(report)


def test_inherited_attributes_keep_the_declaring_owner():
    path = ONTOLOGIES / "toy_restriction.ttl"
    schema = build_schemata(parse_ontology(path), BuildConfig(subclass_strategy="duplicate"))
    bundle = adapt_schema(schema, path)
    instrument = next(t for t in bundle.tables if t.name == "Instrument")
    bond = next(t for t in bundle.tables if t.name == "Bond")
    original = next(c for c in instrument.columns if c.name == "ISIN")
    inherited = next(c for c in bond.columns if c.name == "ISIN")
    assert original.identity == inherited.identity
    assert inherited.entity_path == ["rdfs:subClassOf"]
    assert any(f.predicate == "inherited_binding" for f in inherited.facts)


def test_subclass_pk_binding_uses_the_actual_reference_property():
    path = ONTOLOGIES / "toy_restriction.ttl"
    bundle = adapt_schema(build_schemata(parse_ontology(path)), path)
    bond = next(t for t in bundle.tables if t.name == "Bond")
    pk = next(c for c in bond.columns if c.primary_key)
    assert pk.entity_path == ["rdfs:subClassOf"]


@pytest.mark.skipif(os.name != "posix", reason="generated worker needs POSIX resource limits")
def test_pending_plan_becomes_executable_after_method_acceptance(tmp_path, registry):
    spec = MethodSpec("custom_person_name", "1", "Reviewed synthetic name method", {"value": "string"},
        {"type": "object", "properties": {"prefix": {"type": "string"}}, "required": ["prefix"]},
        implementation="def generate(context, parameters, entity_keys):\n    return [{'value': parameters['prefix'] + str(key)} for key in entity_keys]\n")
    def response(request):
        proposal = reviewed_response(request)
        proposal.definitions[1].method = ContractRef(spec.id, "1")
        proposal.methods = [spec]
        return proposal
    provider = FakeAdapter(response)
    planner = Planner(registry, provider, tmp_path)
    pending = planner.plan(demo_bundle(), "persons")
    assert pending.validation.status == "needs_resolution"
    assert pending.repairs == 0 and not registry.data.contracts
    assert list(tmp_path.glob("runs/*/persons/methods.json"))
    assert accept_method(registry, spec, {"prefix": "Person "})["passed"]
    executable = planner.plan(demo_bundle(), "persons")
    assert executable.validation.executable
    assert registry.get(executable.proposal.bindings[1].contract).method == ContractRef(spec.id, "1")


def test_alternate_adapter_ids_cannot_escape_artifact_directory():
    from contracts.planner import artifact_name
    for value in ("../../outside", "C:\\outside", "CON", "PRN.txt", "../.git/config", "https://example.org/table"):
        name = artifact_name(value)
        assert name.startswith("table_") and "/" not in name and "\\" not in name
    assert artifact_name("persons") == "persons"
