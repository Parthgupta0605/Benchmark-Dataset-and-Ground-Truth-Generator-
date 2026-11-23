import copy
import statistics
from dataclasses import asdict
from pathlib import Path

import pytest

from contracts import FakeAdapter, Planner, Registry, adapt_schema, install_builtins
from contracts.demo import demo_bundle, reviewed_profile, reviewed_response
from contracts.llm import build_request
from contracts.method_builder import sample_attribute, sample_binding
from contracts.models import (AttributeContract, Binding, ContractRef, Evidence, Fact, GenerationPolicy, Identity,
                              Parameter, Proposal)
from contracts.profiles import distribution_sample_report, profile_issues
from contracts.registry import contract_id
from contracts.validator import validate
from ontology.parser import parse_ontology
from ontology.schema_builder import build_schemata

ONTOLOGIES = Path(__file__).resolve().parents[1] / "ontologies"
EV = Evidence("llm_proposed", "reviewed-profile-test", "Synthetic test parameters, not empirical domain evidence")


def numeric(registry, method="sample_normal", params=None, family=None, null_rate=0):
    params = params or {"mean": 110, "stddev": 14, "scale": 4}
    family = family or ("truncated_normal" if "min" in params or "max" in params else "normal")
    bindings = {name: name for name in params if name != "scale"}
    profile = reviewed_profile(family, bindings, {"kind": "decimal", "scale": params["scale"]},
        "A reviewed measurement-distribution test; this is not an inferred real-world law.", EV)
    profile.nulls.value["rate"] = null_rate
    identity = Identity("urn:test:Measurement", "urn:test:value:" + method)
    definition = AttributeContract(contract_id(identity), "1", identity, "decimal", "measurement", EV,
        ContractRef(method, "1"), parameters={k: Parameter(v, EV) for k, v in params.items()}, generation=profile)
    registry.add_contract(definition)
    return definition


@pytest.fixture
def registry():
    registry = Registry()
    install_builtins(registry)
    return registry


def test_normal_sample_agrees_with_declared_shape_and_is_order_independent(registry):
    definition = numeric(registry)
    ref = ContractRef(definition.id, "1")
    values = sample_attribute(registry, ref, list(range(4000)), 42)
    report = distribution_sample_report(definition, values)
    assert report["passed"], report
    assert abs(report["mean"] - 110) < 1
    assert abs(report["stddev"] - 14) < 1
    assert sample_attribute(registry, ref, [7, 2, 7], 42) == [values[7], values[2], values[7]]
    # Same range alone is insufficient: an incorrect uniform law must fail.
    wrong = [str(55 + i * 110 / 4000) for i in range(4000)]
    assert distribution_sample_report(definition, wrong)["passed"] is False


def test_truncated_normal_does_not_clip_mass_onto_bounds(registry):
    definition = numeric(registry, params={"mean": 0, "stddev": 1, "min": -1, "max": 1, "scale": 4})
    values = sample_attribute(registry, ContractRef(definition.id, "1"), list(range(4000)), 23)
    assert all(-1 <= float(v) <= 1 for v in values)
    assert sum(abs(float(v)) == 1 for v in values) / len(values) < 0.01
    assert distribution_sample_report(definition, values)["passed"]


def test_lognormal_sample_has_declared_log_space_shape(registry):
    definition = numeric(registry, "sample_lognormal", {"mu": 2, "sigma": 0.6, "min": 0.5, "max": 80, "scale": 4}, "truncated_lognormal")
    values = sample_attribute(registry, ContractRef(definition.id, "1"), list(range(4000)), 29)
    assert distribution_sample_report(definition, values)["passed"]
    numbers = [float(v) for v in values]
    assert min(numbers) >= 0.5 and max(numbers) <= 80
    assert statistics.mean(numbers) > statistics.median(numbers)


def test_weighted_categories_do_not_fall_back_to_uniform(registry):
    identity = Identity("urn:test:Entity", "urn:test:category")
    profile = reviewed_profile("categorical", {"values": "values", "weights": "weights"}, {"kind": "category"},
        "An explicitly unequal synthetic frequency prior with an excluded category.", EV, capacity=2)
    definition = AttributeContract(contract_id(identity), "1", identity, "string", "categorical", EV,
        ContractRef("sample_categorical", "1"), parameters={"values": Parameter(["A", "B", "excluded"], EV),
        "weights": Parameter([0.8, 0.2, 0], EV)}, generation=profile)
    assert not profile_issues(definition)
    registry.add_contract(definition)
    values = sample_attribute(registry, ContractRef(definition.id, "1"), list(range(4000)), 42)
    assert "excluded" not in values
    assert 0.75 < values.count("A") / len(values) < 0.85
    assert distribution_sample_report(definition, values)["passed"]


def test_null_rate_is_entity_stable_and_matches_profile(registry):
    definition = numeric(registry, null_rate=0.2)
    ref = ContractRef(definition.id, "1")
    values = sample_attribute(registry, ref, list(range(4000)), 42)
    assert 0.17 < values.count(None) / len(values) < 0.23
    assert distribution_sample_report(definition, values)["passed"]
    assert sample_attribute(registry, ref, [30, 12, 30], 42) == [values[30], values[12], values[30]]


def sector_bundle():
    path = ONTOLOGIES / "toy_paper_fig1.ttl"
    schema = build_schemata(parse_ontology(path))
    schema.tables = {name: table for name, table in schema.tables.items() if name != "Postal Address"}
    for table in schema.tables.values():
        table.columns = [c for c in table.columns if c.name in ("ID", "Sector")]
    schema.references = []
    return adapt_schema(schema, path)


def test_shared_sector_reuses_exact_profile_and_infers_it_only_once(tmp_path, registry):
    bundle = sector_bundle()
    sectors = [next(c for c in table.columns if c.name == "Sector") for table in bundle.tables]
    assert sectors[0].identity == sectors[1].identity
    assert sectors[0].semantic_owner_iri != sectors[1].semantic_owner_iri
    inferred = []
    def respond(request):
        definitions, reused, bindings = [], {}, []
        fixed = {d["id"]: d for d in request.payload["fixed_definitions"]}
        for value in request.payload["table"]["columns"]:
            identity = next(c.identity for t in bundle.tables for c in t.columns if c.id == value["id"])
            id = contract_id(identity)
            version = request.payload["expected_contract_versions"][id]
            ref = ContractRef(id, version)
            if id in fixed:
                reused[id] = ref
            else:
                inferred.append(id)
                if value["primary_key"]:
                    constraints = {"unique": Parameter(True, Evidence("schema_conversion", value["id"])),
                                   "nullable": Parameter(False, Evidence("schema_conversion", value["id"]))}
                    method, parameters = "entity_identifier", {}
                    profile = reviewed_profile("deterministic", {}, {"kind": "integer_identifier"}, "Converter entity key.", EV, unique=True)
                else:
                    constraints, method = {}, "sample_categorical"
                    parameters = {"values": Parameter(["Technology", "Energy"], EV), "weights": Parameter([0.7, 0.3], EV)}
                    profile = reviewed_profile("categorical", {"values": "values", "weights": "weights"}, {"kind": "sector_label"},
                        "Shared sector vocabulary with explicit synthetic frequency weights.", EV, capacity=2)
                definitions.append(AttributeContract(id, version, identity, value["dtype"], "identifier" if value["primary_key"] else "categorical", EV,
                    ContractRef(method, "1"), parameters=parameters, constraints=constraints, generation=profile))
            bindings.append(Binding(value["id"], ref, "base", entity_owner_iri=value["semantic_owner_iri"]))
        return Proposal(request.payload["table"]["id"], definitions, list(reused.values()), bindings,
            assumptions=["Synthetic test weights"], row_meaning=Parameter("one row per entity", EV))
    results = Planner(registry, FakeAdapter(respond), tmp_path).plan_bundle(bundle)
    assert all(r.validation.executable for r in results), [r.validation for r in results]
    bindings = [next(b for b in r.proposal.bindings if b.column_id == c.id) for r, c in zip(results, sectors)]
    assert bindings[0].contract == bindings[1].contract
    assert inferred.count(bindings[0].contract.id) == 1
    assert len(registry.data.contracts) == 3
    left = sample_binding(registry, bindings[0], list(range(100)), {}, 9)
    right = sample_binding(registry, bindings[1], list(range(100)), {}, 9)
    assert left != right  # unrelated owners with the same integer row IDs are not the same entity
    assert left == sample_binding(registry, bindings[0], list(range(100)), {}, 9)
    changed = copy.deepcopy(results[1].proposal)
    reused = copy.deepcopy(registry.get(bindings[0].contract))
    reused.parameters["weights"].value = [0.1, 0.9]
    changed.reused.remove(bindings[0].contract)
    changed.definitions = [reused]
    assert "shared_conflict" in {i.code for i in validate(changed, bundle, registry).issues}


def test_local_restrictions_prevent_unsafe_shared_identity():
    from rdflib import BNode, Literal, OWL, RDF, RDFS, URIRef
    path = ONTOLOGIES / "toy_paper_fig1.ttl"
    from rdflib import Graph
    graph = Graph().parse(path)
    restriction = BNode()
    graph.add((URIRef("http://example.org/toy-fibo#Organization"), RDFS.subClassOf, restriction))
    graph.add((restriction, RDF.type, OWL.Restriction))
    graph.add((restriction, OWL.onProperty, URIRef("http://example.org/toy-fibo#sector")))
    graph.add((restriction, OWL.maxCardinality, Literal(1)))
    schema = build_schemata(parse_ontology(path))
    bundle = adapt_schema(schema, graph)
    sectors = [c for t in bundle.tables for c in t.columns if c.name == "Sector"]
    assert sectors[0].identity != sectors[1].identity


def test_missing_profile_is_repaired_instead_of_accepted(tmp_path, registry):
    def respond(request):
        proposal = reviewed_response(request)
        if "repair" not in request.payload:
            proposal.definitions[0].generation = None
        else:
            assert any(i["code"] == "generation_profile" for i in request.payload["repair"]["errors"])
        return proposal
    result = Planner(registry, FakeAdapter(respond), tmp_path, GenerationPolicy(repair_budget=1)).plan(demo_bundle(), "persons")
    assert result.validation.executable and result.repairs == 1


def test_legacy_contract_upgrade_keeps_old_version_immutable(tmp_path, registry):
    bundle = demo_bundle()
    planner = Planner(registry, None, tmp_path)
    original = reviewed_response(build_request(planner._payload(bundle, bundle.tables[0]))).definitions[1]
    original.generation = None
    registry.add_contract(original)
    original_snapshot = asdict(registry.get(ContractRef(original.id, "1")))
    provider = FakeAdapter(reviewed_response)
    result = Planner(registry, provider, tmp_path).plan(bundle, "persons")
    assert result.validation.executable, result.validation
    assert provider.requests[0].payload["expected_contract_versions"][original.id] == "2"
    assert registry.reusable(original.identity).version == "2"
    assert asdict(registry.get(ContractRef(original.id, "1"))) == original_snapshot
    assert any(i.code == "legacy_upgrade" for i in result.validation.issues)


@pytest.mark.parametrize("change", [
    lambda d: setattr(d.generation.domain_rationale, "value", ""),
    lambda d: setattr(d.generation.distribution.family, "value", "uniform"),
    lambda d: setattr(d.parameters["stddev"], "value", 0),
    lambda d: d.generation.nulls.value.update(rate=1.2),
    lambda d: d.generation.distribution.parameter_bindings.update(stddev="missing"),
    lambda d: setattr(d.generation.nulls, "value", []),
    lambda d: d.generation.pattern.value.update(scale="two"),
    lambda d: d.parameters.update(min=Parameter("invalid", EV)),
])
def test_invalid_profiles_cannot_claim_ready(registry, change):
    definition = numeric(registry)
    change(definition)
    assert profile_issues(definition)


def test_explicit_generation_fact_cannot_be_replaced_by_an_assumption(registry):
    bundle = demo_bundle()
    bundle.tables[0].columns[1].facts.append(Fact("distribution_family", "categorical", Evidence("ontology_explicit", "declared-category-law")))
    planner = Planner(registry, None, ".unused-output")
    proposal = reviewed_response(build_request(planner._payload(bundle, bundle.tables[0])))
    report = validate(proposal, bundle, registry)
    assert "explicit_generation_fact" in {i.code for i in report.issues}


def test_pattern_is_checked_against_sampled_values(registry):
    definition = numeric(registry)
    definition.generation.pattern.value["regex"] = "[A-Z]+"
    registry.data.contracts = []
    registry.add_contract(definition)
    with pytest.raises(ValueError, match="value pattern"):
        sample_attribute(registry, ContractRef(definition.id, "1"), [1], 42)


def test_claimed_dependency_requires_an_executable_operation(registry):
    bundle = demo_bundle()
    proposal = reviewed_response(build_request(Planner(registry, None, ".unused-output")._payload(bundle, bundle.tables[0])))
    name = proposal.definitions[1]
    name.generation.dependencies.value = [{"kind": "conditional", "inputs": [proposal.definitions[0].id]}]
    name.generation.distribution.conditioning = [proposal.definitions[0].id]
    codes = {i.code for i in validate(proposal, bundle, registry).issues}
    assert {"profile_dependency", "profile_conditioning"} <= codes


def test_profile_uniqueness_is_enforced_without_a_duplicate_sql_constraint(registry):
    definition = numeric(registry, params={"mean": 0, "stddev": 0.01, "scale": 0})
    definition.generation.duplicates.value["policy"] = "unique_per_entity"
    registry.data.contracts = []
    registry.add_contract(definition)
    with pytest.raises(ValueError, match="uniqueness"):
        sample_attribute(registry, ContractRef(definition.id, "1"), list(range(10)), 42)
