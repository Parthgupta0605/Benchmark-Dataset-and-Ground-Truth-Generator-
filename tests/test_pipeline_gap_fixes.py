"""Regressions for the fourteen audited basic-pipeline gaps."""
import copy
import hashlib
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pytest
from rdflib import Graph

from contracts import FakeAdapter, Planner
from contracts.decisions import GenerationDecision, assemble_proposal
from contracts.demo import demo_bundle
from contracts.ground_truth import export_ground_truth
from contracts.input_adapter import adapt_schema
from contracts.method_builder import accept_method, sample_attribute, sample_records, validate_values
from contracts.models import ContractRef, Dependency, MethodSpec, Parameter
from contracts.population import populate
from contracts.registry import atomic_json
from contracts.validator import validate
from contracts.value_rules import decimal_grid
from examples.contracts.population_scan import EV, fixture
from ontology.parser import build_ontology
from ontology.schema_builder import build_schemata
from scripts.export_public_tables import export_public
from scripts.run_pipeline import load_pipeline_inputs

PREFIX = '''@prefix ex: <https://fix.example/#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n'''


def generated(path, *, names=False, chunk=7):
    bundle, results, registry = fixture(include_names=names)
    report = populate(bundle, results, registry, path, row_counts={"Accounts": 12}, chunk_size=chunk)
    return bundle, results, registry, report


@pytest.mark.parametrize("low,high,scale,expected", [(1.005, 1.035, 2, (101, 103)), (-1.035, -1.005, 2, (-103, -101)), (-0.005, 0.005, 2, (0, 0))])
def test_decimal_grid_uses_correct_ceiling_floor(low, high, scale, expected):
    lower, upper, _ = decimal_grid({"min": low, "max": high, "scale": scale})
    assert (lower, upper) == expected


def test_empty_decimal_grid_is_rejected_before_output(tmp_path):
    bundle, results, registry = fixture()
    d = registry.get(results[0].proposal.bindings[1].contract)
    d.parameters.update(min=Parameter(50.0005, EV), max=Parameter(50.0005, EV), scale=Parameter(3, EV))
    assert not validate(results[0].proposal, bundle, registry).executable
    with pytest.raises(ValueError, match="empty representable grid"):
        populate(bundle, results, registry, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_unknown_constraints_and_hard_value_support_are_not_ignored():
    bundle, results, registry = fixture()
    d = registry.get(results[1].proposal.bindings[3].contract)
    with pytest.raises(ValueError, match="generator support bounds"):
        validate_values(d, [1], [100])
    d.constraints["unknown_business_rule"] = Parameter(True, EV)
    assert any(i.code == "constraints" for i in validate(results[1].proposal, bundle, registry).issues)
    with pytest.raises(ValueError, match="Unsupported constraints"):
        validate_values(d, [1], [1])


def test_operation_cannot_override_its_contract():
    bundle, results, registry = fixture()
    p = results[1].proposal
    p.dependencies.append(Dependency("bad_quantity", "conditional", [], ["transaction.quantity"], EV,
        method=ContractRef("sample_integer", "1"), parameters={"min": Parameter(100, EV), "max": Parameter(100, EV)},
        output_fields={"transaction.quantity": "value"}))
    report = validate(p, bundle, registry)
    assert not report.executable
    assert {"operation_inputs", "operation_contract"} <= {i.code for i in report.issues}


@pytest.mark.parametrize("table_names", [False, True])
def test_duplicate_names_fail_without_materialization(tmp_path, table_names):
    bundle, results, registry = fixture()
    if table_names:
        bundle.tables[1].name = bundle.tables[0].name
    else:
        bundle.tables[1].columns[4].name = "Quantity"
    with pytest.raises(ValueError, match="names must be unique"):
        populate(bundle, results, registry, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_common_import_graph_contains_imported_tables(tmp_path):
    root, child = tmp_path / "root.ttl", tmp_path / "child.ttl"
    root.write_text(PREFIX + 'ex:root a owl:Ontology; owl:imports ex:child . ex:Person a owl:Class . ex:name a owl:DatatypeProperty; rdfs:domain ex:Person; rdfs:range xsd:string . ex:email a owl:DatatypeProperty; rdfs:domain ex:Person; rdfs:range xsd:string .')
    child.write_text(PREFIX + 'ex:child a owl:Ontology . ex:City a owl:Class . ex:label a owl:DatatypeProperty; rdfs:domain ex:City; rdfs:range xsd:string . ex:code a owl:DatatypeProperty; rdfs:domain ex:City; rdfs:range xsd:string .')
    schema, bundle, audit, report = load_pipeline_inputs(root, {"https://fix.example/#child": str(child)})
    assert set(schema.tables) == {"Person", "City"}
    assert {t.name for t in bundle.tables} == set(schema.tables) and audit.ok
    assert len(report.files_loaded) == 2 and not bundle.ontology.unresolved_imports
    with pytest.raises(ValueError, match="imports/parsing"):
        load_pipeline_inputs(root)


def restricted_bundle(facet="minInclusive"):
    text = PREFIX + '''ex:Person a owl:Class; rdfs:subClassOf [a owl:Restriction; owl:onProperty ex:age;
      owl:allValuesFrom [a rdfs:Datatype; owl:onDatatype xsd:integer; owl:withRestrictions ([xsd:FACET 18] [xsd:maxInclusive 65])]] .
    ex:age a owl:DatatypeProperty; rdfs:domain ex:Person; rdfs:range xsd:integer .
    ex:name a owl:DatatypeProperty; rdfs:domain ex:Person; rdfs:range xsd:string .'''.replace("FACET", facet)
    graph = Graph().parse(data=text, format="turtle")
    return adapt_schema(build_schemata(build_ontology(graph)), graph)


def test_scoped_owl_bounds_are_enforced_and_valid_choices_execute(tmp_path):
    bundle = restricted_bundle()
    table = bundle.tables[0]
    age = next(c for c in table.columns if c.property_iri.endswith("#age"))
    assert {f.predicate: f.value for f in age.facts if f.predicate in ("min", "max")} == {"min": 18, "max": 65}
    _, _, registry = fixture()
    def proposal(lower):
        payload = Planner(registry, None, tmp_path)._payload(bundle, table)
        from dataclasses import asdict
        choices = {c.id: asdict(GenerationDecision("sample_integer", {"min": lower, "max": 65}, "Reviewed bounds", {}, 0, False)
            if c.id == age.id else GenerationDecision("synthetic_name", {"prefix": "Person"}, "Reviewed labels", {}, 0, False))
            for c in table.columns if not c.primary_key}
        return assemble_proposal(payload, choices, "test-provider")
    assert not validate(proposal(0), bundle, registry).executable
    result = Planner(registry, FakeAdapter([proposal(18)]), tmp_path / "planning").plan(bundle, table.id)
    assert result.validation.executable
    populate(bundle, [result], registry, tmp_path / "population", row_count=20)
    rows = json.loads((tmp_path / "population" / "rows.json").read_text())
    assert all(18 <= r[age.name] <= 65 for r in rows[table.name])


def test_unsupported_owl_facet_is_unresolved():
    bundle = restricted_bundle("minExclusive")
    assert any("minExclusive" in issue for issue in bundle.unresolved)


def test_known_inherited_lookup_is_compiled_without_another_model_call(tmp_path):
    bundle = demo_bundle()
    _, _, registry = fixture()
    payload = Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[1])
    from dataclasses import asdict
    choice = asdict(GenerationDecision("synthetic_name", {"prefix": "Person"}, "Reviewed label", {}, 0, False))
    proposal = assemble_proposal(payload, {"accounts.holder_name": choice}, "test-provider")
    assert validate(proposal, bundle, registry).executable
    lookup = proposal.dependencies[0]
    assert lookup.kind == "lookup" and lookup.outputs == ["accounts.holder_name"]
    assert "persons.name" in lookup.inputs


def test_typed_method_acceptance_inputs_align_for_permutation_and_chunks():
    _, _, registry = fixture()
    spec = MethodSpec("input_boolean", "1", "Typed conditional", {"value": "boolean"}, {"type": "object"},
        inputs={"n": "integer"}, implementation='def generate(context, parameters, entity_keys):\n    return [{"value": r["n"] > 0} for r in context["inputs"]]\n')
    assert not accept_method(registry, spec, {})["passed"]
    report = accept_method(registry, spec, {}, context={"seed": 17, "inputs": [{"n": 1}, {"n": -2}, {"n": 1}]})
    assert report["passed"]
    assert sample_records(registry, ContractRef(spec.id, "1"), {}, [1], {"inputs": [{"n": -1}]}) == [{"value": False}]
    with pytest.raises(ValueError, match="typed, nonnull"):
        sample_records(registry, ContractRef(spec.id, "1"), {}, [1], {"inputs": [{"n": None}]})


def test_uniform_finite_unique_sampling_is_constructive_and_chunk_invariant():
    bundle, results, registry = fixture()
    d = registry.get(results[1].proposal.bindings[3].contract)
    d.generation.duplicates.value["policy"] = "unique_per_entity"
    ref = ContractRef(d.id, d.version)
    values = sample_attribute(registry, ref, list(range(1, 9)), 91)
    assert set(values) == set(range(1, 9))
    assert values == sample_attribute(registry, ref, [1, 2], 91) + sample_attribute(registry, ref, list(range(3, 9)), 91)


def test_mixed_units_rejected_but_cell_abbreviations_generated(tmp_path):
    bundle, results, registry = fixture()
    weight = registry.get(results[0].proposal.bindings[1].contract)
    weight.variation_scope = "row"
    assert not validate(results[0].proposal, bundle, registry).executable
    _, _, _, report = generated(tmp_path / "names", names=True)
    manifest = json.loads((tmp_path / "names" / "manifest.json").read_text())
    assert set(manifest["variations"]["transaction.label"]["row_selection_counts"]) == {"full", "abbreviated"}
    assert manifest["variations"]["transaction.weight"]["scope"] == "column"
    truth = json.loads((tmp_path / "names" / "private" / "ground_truth.json").read_text())
    assert {r["join_type"] for r in truth["pairs"]} == {"exact", "unit_conversion", "row_mixture"}
    assert report["ground_truth"]["directed_pairs"] == 6


@pytest.mark.parametrize("change", ["metadata", "contract", "lineage"])
def test_ground_truth_reexport_rejects_changed_generation_snapshot(tmp_path, change):
    bundle, results, registry, report = generated(tmp_path)
    previous = (tmp_path / "private" / "ground_truth.json").read_bytes()
    if change == "metadata":
        path = tmp_path / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["variations"]["transaction.weight"]["selected"] = "invented"
        atomic_json(path, manifest)
    elif change == "contract":
        registry.get(results[0].proposal.bindings[1].contract).parameters["max"] = Parameter(1000, EV)
    else:
        with sqlite3.connect(tmp_path / "private" / "canonical.sqlite3") as db:
            db.execute("UPDATE rows SET representations='{}' WHERE tab='transactions'")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        export_ground_truth(bundle, [r.proposal for r in results], registry, tmp_path)
    assert (tmp_path / "private" / "ground_truth.json").read_bytes() == previous


def test_join_mechanism_is_separate_from_relationship_kind(tmp_path):
    generated(tmp_path)
    truth = json.loads((tmp_path / "private" / "ground_truth.json").read_text())
    forward = next(r for r in truth["pairs"] if r["source"]["column_ids"] == ["account.weight"])
    reverse = next(r for r in truth["pairs"] if r["source"]["column_ids"] == ["transaction.weight"])
    assert forward["kind"] == "attribute_correspondence" and forward["join_type"] == "unit_conversion"
    assert forward["predicate"]["factor"] == "2.20462262185"
    assert abs(float(reverse["predicate"]["factor"]) - 1 / 2.20462262185) < 1e-12


def test_directory_publication_rolls_back_on_interruption(tmp_path):
    path = tmp_path / "population"
    bundle, results, registry, report = generated(path)
    before = {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    import os
    replace = os.replace
    def interrupted(source, destination):
        if Path(source).name.startswith(".population-") and Path(destination) == path:
            raise OSError("injected failure")
        return replace(source, destination)
    with patch("contracts.publication.os.replace", side_effect=interrupted):
        with pytest.raises(OSError, match="injected"):
            populate(bundle, results, registry, path, row_counts={"Accounts": 12}, seed=43)
    assert before == {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_sanitized_public_export_has_no_contract_or_lineage_metadata(tmp_path):
    generated(tmp_path / "population")
    tables = export_public(tmp_path / "population", tmp_path / "public")
    assert len(tables) == 2
    files = sorted(str(p.relative_to(tmp_path / "public")) for p in (tmp_path / "public").rglob("*") if p.is_file())
    assert files == ["metadata.json", "tables/accounts.csv", "tables/transactions.csv"]
    metadata = (tmp_path / "public" / "metadata.json").read_text()
    assert all(word not in metadata for word in ("contract", "canonical", "entity_path", "ground_truth"))


def test_self_reference_and_local_cardinality_do_not_silently_disappear(tmp_path):
    text = PREFIX + '''ex:Employee a owl:Class .
    ex:name a owl:DatatypeProperty; rdfs:domain ex:Employee; rdfs:range xsd:string .
    ex:email a owl:DatatypeProperty; rdfs:domain ex:Employee; rdfs:range xsd:string .
    ex:manager a owl:ObjectProperty, owl:FunctionalProperty; rdfs:domain ex:Employee; rdfs:range ex:Employee .'''
    graph = Graph().parse(data=text, format="turtle")
    bundle = adapt_schema(build_schemata(build_ontology(graph)), graph)
    assert any("self-reference" in message for message in bundle.unresolved)
    graph = Graph().parse(data=text.replace(', owl:FunctionalProperty', '') + '\nex:Employee rdfs:subClassOf [a owl:Restriction; owl:onProperty ex:manager; owl:maxCardinality 1] .', format="turtle")
    parsed = build_ontology(graph)
    assert not parsed.object_properties["https://fix.example/#manager"].functional
    assert any("class-scoped object cardinality" in x for x in parsed.warnings)


def test_full_cli_reuses_cache_and_failed_rerun_preserves_snapshot(tmp_path, monkeypatch):
    from dataclasses import asdict
    from contracts import demo
    from scripts import run_pipeline
    ontology = tmp_path / "simple.ttl"
    ontology.write_text(PREFIX + 'ex:Person a owl:Class . ex:name a owl:DatatypeProperty; rdfs:domain ex:Person; rdfs:range xsd:string . ex:email a owl:DatatypeProperty; rdfs:domain ex:Person; rdfs:range xsd:string .')
    calls = []
    def factory():
        def respond(request):
            calls.append(request)
            choices = {c["id"]: asdict(GenerationDecision("synthetic_name", {"prefix": "Person"}, "Reviewed synthetic labels", {}, 0, False))
                       for c in request.payload["table"]["columns"] if not c["primary_key"]}
            return assemble_proposal(request.payload, choices, "explicit-test-provider")
        return FakeAdapter(respond)
    monkeypatch.setattr(demo, "gap_test_provider", factory, raising=False)
    out = tmp_path / "run"
    argv = ["run_pipeline", "--ontology", str(ontology), "--out", str(out), "--provider", "contracts.demo:gap_test_provider", "--rows", "5"]
    monkeypatch.setattr("sys.argv", argv)
    assert run_pipeline.main() == 0 and len(calls) == 1
    assert run_pipeline.main() == 0 and len(calls) == 1
    before = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    def fail(*args, **kwargs):
        raise ValueError("injected input failure")
    monkeypatch.setattr(run_pipeline, "load_pipeline_inputs", fail)
    assert run_pipeline.main() == 1
    assert before == {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert (tmp_path / "run.last_failure.json").exists()


def test_population_and_ground_truth_never_call_an_llm(tmp_path, monkeypatch):
    from contracts.providers.ollama import OllamaAdapter
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected inference outside contract generation")
    monkeypatch.setattr(OllamaAdapter, "complete", forbidden)
    monkeypatch.setattr(OllamaAdapter, "api", forbidden)
    bundle, results, registry, _ = generated(tmp_path)
    export_ground_truth(bundle, [r.proposal for r in results], registry, tmp_path)


def test_runtime_custom_conditions_are_checked_on_actual_values():
    _, _, registry = fixture()
    spec = MethodSpec("checked_value", "1", "Reviewed local validation test", {"value": "integer"}, {"type": "object"},
        implementation='def generate(context, parameters, entity_keys):\n    return [{"value": key} for key in entity_keys]\n',
        validation_conditions=["positive"])
    assert accept_method(registry, spec, {}, checks={"positive": lambda rows, params, context: all(r["value"] > 0 for r in rows)})["passed"]
    assert sample_records(registry, ContractRef(spec.id, "1"), {}, [1], {}) == [{"value": 1}]
    with pytest.raises(ValueError, match="validation condition failed"):
        sample_records(registry, ContractRef(spec.id, "1"), {}, [-1], {})
    registry.runtime_checks.clear()
    with pytest.raises(ValueError, match="runtime validator is unavailable"):
        sample_records(registry, ContractRef(spec.id, "1"), {}, [1], {})


def test_repeated_fks_do_not_consume_parent_unique_capacity(tmp_path):
    from contracts.demo import reviewed_profile
    bundle, results, registry = fixture()
    bundle.tables[0].columns[0].dtype = "integer"
    bundle.tables[1].columns[1].dtype = "integer"
    d = registry.get(results[0].proposal.bindings[0].contract)
    d.dtype, d.method = "integer", ContractRef("sample_integer", "1")
    d.parameters = {"min": Parameter(1, EV), "max": Parameter(12, EV)}
    d.generation = reviewed_profile("discrete_uniform", {"min": "min", "max": "max"}, {"kind": "integer"},
        "Reviewed finite identifiers", EV, unique=True, capacity=12)
    report = populate(bundle, results, registry, tmp_path, row_counts={"Accounts": 12, "Transactions": 100},
        scenario={"memberships": {"transaction.account": {"distinct_parents": 8}}})
    rows = json.loads((tmp_path / "rows.json").read_text())
    assert report["total_rows"] == 112
    assert len({r["Account ID"] for r in rows["Transactions"]}) == 8
