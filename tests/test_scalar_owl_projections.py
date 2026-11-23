"""General scalar OWL mappings, policy boundaries and independently read CSVs."""
from copy import deepcopy
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest
from rdflib import Graph, OWL, RDF, RDFS, URIRef

from contracts import FakeAdapter, Planner, Registry, adapt_schema, install_builtins
from contracts.models import GenerationPolicy, MembershipRule, Parameter, Evidence
from contracts.population import populate, table_order
from contracts.population_config import reference_cardinality
from contracts.semantic import SemanticDecision, SemanticPlan, semantic_context
from contracts.validator import validate
from ontology.parser import build_ontology
from ontology.schema_builder import build_schemata
from scripts.run_pipeline import load_pipeline_inputs

HERE = Path(__file__).resolve().parents[1]
SOURCE = (HERE / "examples/generalization/scalar_keys_inverse.ttl").read_text()
NS = "urn:certificates:"


def inputs(text=SOURCE):
    graph = Graph().parse(data=text, format="turtle")
    schema = build_schemata(build_ontology(graph))
    bundle = adapt_schema(schema, graph)
    return graph, schema, bundle


def plans(bundle, tmp_path):
    registry = Registry(tmp_path / "registry.json")
    install_builtins(registry)
    def respond(request):
        decisions = []
        for target in request.payload["targets"]:
            if target["canonical_law"] != "needs_decision":
                continue
            attr = next(a for a in request.payload["attributes"] if a["attribute_ref"] == target["target"])
            method, params = {
                "string": ("synthetic_name", {"prefix": "Item"}),
                "integer": ("sample_integer", {"min": 1, "max": 100}),
                "decimal": ("sample_decimal", {"min": 1, "max": 100, "scale": 2}),
                "boolean": ("sample_boolean", {"probability_true": .7}),
                "date": ("sample_date", {"start": "2024-01-01", "end": "2024-12-31"}),
                "datetime": ("sample_datetime", {"start": "2024-01-01T00:00:00Z", "end": "2024-12-31T00:00:00Z", "step_seconds": 1})}[attr["dtype"]]
            decisions.append(SemanticDecision(target["target"], "independent",
                "Explicit offline mechanical law; not model inference or calibrated domain data.", method, parameters=params))
        return SemanticPlan(decisions)
    provider = FakeAdapter(respond)
    result = Planner(registry, provider, tmp_path / "planning", GenerationPolicy(repair_budget=1), planning_mode="semantic").plan_bundle(bundle)
    assert all(r.validation.executable for r in result), [asdict(r.validation) for r in result]
    from contracts.registry import atomic_json
    atomic_json(tmp_path / "input.json", bundle)
    atomic_json(tmp_path / "planning_results.json", [asdict(r) for r in result])
    return result, registry, provider


def csvs(folder, report):
    data = {}
    for table in report["tables"]:
        with (folder / table["path"]).open(encoding="utf-8", newline="") as handle:
            data[table["name"]] = list(csv.DictReader(handle))
    return data


def test_supported_keys_and_inverse_pair_preserve_source_and_avoid_cycle(tmp_path):
    graph, schema, bundle = inputs()
    assert not bundle.unresolved
    assert len(schema.references) == 2
    assert {r.property_iri for r in schema.references} == {NS + "certificateFor", NS + "atDepot"}
    assert len(table_order(bundle)) == 3
    assert len(bundle.ontology_evidence["statements"]) == len(graph)
    assert len([c for t in bundle.tables for c in t.columns if reference_cardinality(c)]) == 1
    keys = [f for t in bundle.tables for c in t.columns for f in c.facts if f.predicate == "owl_key_projection"]
    assert len(keys) == 3 and all(not k.value["sql_uniqueness_entailed_without_policy"] for k in keys)
    policies = schema.mapping_policy["supported_scalar_OWL"]
    assert policies["references"][0]["property_iri"] == NS + "certificateFor"
    assert policies["references"][0]["orientation_policy"] == "mandatory_direction_then_property_IRI"
    registry = Registry(); install_builtins(registry)
    context = semantic_context(Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0]))
    assert "supported_scalar_OWL" in context["ontology_evidence"]["mapping_policy"]


@pytest.mark.parametrize("seed", [1, 42, 999])
def test_partial_one_to_one_and_keys_from_independent_csvs(tmp_path, seed):
    _, _, bundle = inputs()
    results, registry, _ = plans(bundle, tmp_path)
    folder = tmp_path / "population"
    report = populate(bundle, results, registry, folder, row_counts={"Artifact": 7, "Certificate": 4, "Depot": 2}, seed=seed, chunk_size=2)
    rows = csvs(folder, report)
    artifacts = {r["ID"] for r in rows["Artifact"]}
    references = [r["certificateFor"] for r in rows["Certificate"]]
    assert len(references) == len(set(references)) == 4 and set(references) <= artifacts
    for table, name in (("Artifact", "serial"), ("Certificate", "number"), ("Depot", "depotCode")):
        values = [r[name] for r in rows[table]]
        assert len(values) == len(set(values)) and all(values)
    checked = next(c for c in report["fk_checks"] if c["column"] == "certificateFor")
    assert checked["source_cardinality_checked"] and checked["distinct_referenced_parents"] == 4
    truth = json.loads((folder / "private/ground_truth.json").read_text())
    pairs = [p for p in truth["pairs"] if p["source"]["column_names"] == ["certificateFor"]]
    assert pairs and all(p["observations"]["declared_cardinality"] == "one_to_one" for p in pairs)


def test_additional_one_to_one_parent_is_injective_and_chunk_invariant(tmp_path):
    _, _, bundle = inputs()
    results, registry, _ = plans(bundle, tmp_path)
    table = next(t for t in bundle.tables if t.name == "Certificate")
    driver = next(c for c in table.columns if c.property_iri == NS + "atDepot")
    scenario = {"driving_relationships": {table.id: driver.id}}
    data = []
    for chunk in (1, 3, 20):
        out = tmp_path / str(chunk)
        report = populate(bundle, results, registry, out, row_counts={"Artifact": 9, "Certificate": 5, "Depot": 2}, scenario=scenario, chunk_size=chunk)
        rows = csvs(out, report)
        assert len({r["certificateFor"] for r in rows["Certificate"]}) == 5
        data.append(rows)
    assert data[0] == data[1] == data[2]


def test_shared_copy_uses_one_inverse_reference_for_multiple_fields(tmp_path):
    _, _, bundle = inputs(SOURCE + """
        :certificateNumber a owl:DatatypeProperty ; rdfs:domain :Artifact ;
            rdfs:range xsd:string ; rdfs:label "certificateNumber" .
        :artifactScore a owl:DatatypeProperty ; rdfs:domain :Artifact ;
            rdfs:range xsd:integer ; rdfs:label "artifactScore" .
        :certificateScore a owl:DatatypeProperty ; rdfs:domain :Certificate ;
            rdfs:range xsd:integer ; rdfs:label "certificateScore" .
    """)
    copies = {"Artifact.certificateNumber": "Certificate.number",
              "Artifact.description": "Certificate.remarks"}

    def respond(request):
        routes = request.payload["relation_paths"].values()
        inverse = [p for p in routes if p["from_table"] == "Artifact" and p["to_table"] == "Certificate"]
        assert len(inverse) == 1 and inverse[0]["reverse_fk_handles"] == ["Certificate.certificateFor"]
        assert not any(p["from_table"] == "Depot" and p["to_table"] == "Certificate" for p in routes)
        columns = {}
        for target in request.payload["column_requirements"]:
            name = target["target"]
            if name in copies:
                columns[name] = {"kind": "copy", "source": {"attribute_ref": copies[name]},
                                 "rationale": "Copy from the certificate linked to this artifact."}
            elif name == "Artifact.artifactScore":
                source = "Certificate.certificateScore"
                columns[name] = {"kind": "formula", "sources": [{"attribute_ref": source}],
                                 "expression": {"op": "add", "args": [{"column": source}, {"literal": 1}]},
                                 "rationale": "Derive a score through the same certificate link."}
            elif name == "Certificate.certificateScore":
                columns[name] = {"kind": "independent", "method_id": "sample_integer",
                                 "parameters": {"min": 10, "max": 50}, "rationale": "Supply source scores."}
            else:
                columns[name] = {"kind": "independent", "method_id": "synthetic_name",
                                 "parameters": {"prefix": "Item"}, "rationale": "Supply source values."}
        return {"columns": columns, "resources": [], "relationships": [], "unresolved": []}

    provider = FakeAdapter(respond)
    provider.allow_legacy_shared_plans = False
    registry = Registry(tmp_path / "registry.json")
    install_builtins(registry)
    planner = Planner(registry, provider, tmp_path / "planning", planning_mode="shared")
    results = planner.plan_bundle(bundle)
    assert all(result.validation.executable for result in results)
    fk = next(c for t in bundle.tables for c in t.columns if reference_cardinality(c))
    folder = tmp_path / "population"
    report = populate(bundle, results, registry, folder, row_counts={"Artifact": 7, "Certificate": 4, "Depot": 2},
                      seed=42, chunk_size=2)
    rows = csvs(folder, report)
    certificates = {row["certificateFor"]: row for row in rows["Certificate"]}
    assert len(certificates) == 4
    for artifact in rows["Artifact"]:
        certificate = certificates.get(artifact["ID"], {})
        assert artifact["certificateNumber"] == certificate.get("number", "\\N")
        assert artifact["description"] == certificate.get("remarks", "\\N")
        assert artifact["artifactScore"] == (str(int(certificate["certificateScore"]) + 1) if certificate else "\\N")
    with sqlite3.connect(folder / "private" / "canonical.sqlite3") as db:
        assert db.execute("SELECT fk, COUNT(*) FROM reverse_references GROUP BY fk").fetchall() == [(fk.id, 4)]


def test_membership_override_cannot_break_one_to_one(tmp_path):
    _, _, bundle = inputs()
    results, registry, _ = plans(bundle, tmp_path)
    column = next(c for t in bundle.tables for c in t.columns if reference_cardinality(c))
    rule = MembershipRule(children_per_parent=2)
    owner = next(r for r in results if any(b.column_id == column.id for b in r.proposal.bindings))
    bad = deepcopy(owner.proposal); bad.memberships[column.id] = rule
    assert not validate(bad, bundle, registry).executable
    with pytest.raises(ValueError, match="one-to-one"):
        populate(bundle, results, registry, tmp_path / "bad", row_count=4,
            scenario={"memberships": {column.id: asdict(rule)}})
    assert not (tmp_path / "bad/private/ground_truth.json").exists()


def test_too_many_children_rejected_before_output(tmp_path):
    _, _, bundle = inputs()
    results, registry, _ = plans(bundle, tmp_path)
    with pytest.raises(ValueError, match="exceeds available"):
        populate(bundle, results, registry, tmp_path / "bad", row_counts={"Artifact": 2, "Certificate": 3, "Depot": 2})


def test_both_mandatory_inverse_ends_require_full_coverage(tmp_path):
    _, _, bundle = inputs(SOURCE + ':Artifact rdfs:subClassOf [a owl:Restriction; owl:onProperty :artifactCertificate; owl:cardinality 1] .')
    results, registry, _ = plans(bundle, tmp_path)
    policy = next(reference_cardinality(c) for t in bundle.tables for c in t.columns if reference_cardinality(c))
    assert policy["parent_participation_required"]
    with pytest.raises(ValueError, match="row counts must agree"):
        populate(bundle, results, registry, tmp_path / "bad", row_counts={"Artifact": 5, "Certificate": 3, "Depot": 2})
    report = populate(bundle, results, registry, tmp_path / "good", row_counts={"Artifact": 5, "Certificate": 5, "Depot": 2})
    assert any(c.get("parent_participation_required") for c in report["fk_checks"])


def test_key_null_policy_and_omitted_constraint_are_not_relaxed(tmp_path):
    _, _, bundle = inputs()
    results, registry, _ = plans(bundle, tmp_path)
    key = next(c for t in bundle.tables for c in t.columns if any(f.predicate == "owl_key_projection" for f in c.facts))
    owner = next(r for r in results if any(b.column_id == key.id for b in r.proposal.bindings))
    bad = deepcopy(owner.proposal)
    ref = next(b.contract for b in bad.bindings if b.column_id == key.id)
    definition = deepcopy(registry.get(ref)); definition.constraints.pop("unique")
    bad.definitions.append(definition)
    bad.reused = [r for r in bad.reused if r != ref]
    assert not validate(bad, bundle, registry).executable


def test_inconsistent_key_generator_contract_cannot_publish_population(tmp_path):
    _, _, bundle = inputs()
    # An executable sampler that claims uniqueness but repeats values must fail;
    # no population-time model call or silent regeneration is permitted.
    results, registry, _ = plans(bundle, tmp_path)
    key = next(c for t in bundle.tables for c in t.columns if c.property_iri == NS + "serial")
    ref = next(b.contract for r in results for b in r.proposal.bindings if b.column_id == key.id)
    definition = registry.get(ref)
    # Runtime mutation is deliberately adversarial; normal registry APIs forbid it.
    from contracts.models import ContractRef
    definition.method = ContractRef("sample_categorical", "1")
    definition.parameters = {"values": Parameter(["DUPLICATE"], Evidence("policy_default", "adversarial-test")),
        "weights": Parameter([1], Evidence("policy_default", "adversarial-test"))}
    with pytest.raises(ValueError):
        populate(bundle, results, registry, tmp_path / "bad", row_counts={"Artifact": 5, "Certificate": 3, "Depot": 2})
    assert not (tmp_path / "bad/private/ground_truth.json").exists()


@pytest.mark.parametrize("replacement", ["owl:hasKey (:serial :description)", "owl:hasKey (:artifactCertificate)", "owl:hasKey ()"])
def test_composite_object_or_empty_keys_still_block(replacement):
    _, _, bundle = inputs(SOURCE.replace("owl:hasKey (:serial)", replacement))
    assert any("hasKey" in line for line in bundle.unresolved)


@pytest.mark.parametrize("axiom", [":certificateFor owl:inverseOf :unknown .",
    ":Certificate rdfs:subClassOf [a owl:Restriction; owl:onProperty :certificateFor; owl:cardinality 2] .",
    ":Certificate rdfs:subClassOf [a owl:Restriction; owl:onProperty :certificateFor; owl:hasValue :specificArtifact] .",
    ":Certificate rdfs:subClassOf [a owl:Restriction; owl:onProperty :certificateFor; owl:allValuesFrom :SpecialArtifact] ."])
def test_unsupported_inverse_variants_remain_explicit(axiom):
    _, _, bundle = inputs(SOURCE + axiom)
    assert bundle.unresolved


def test_cyclic_key_list_is_preserved_but_not_executed():
    text = SOURCE.replace("owl:hasKey (:serial)", "owl:hasKey :broken")
    text += ':broken rdf:first :serial; rdf:rest :broken .'
    text = '@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n' + text
    graph, _, bundle = inputs(text)
    assert any("hasKey" in u for u in bundle.unresolved)
    assert len(bundle.ontology_evidence["statements"]) == len(graph)


def test_single_key_class_is_materialized_instead_of_merged():
    _, schema, bundle = inputs(SOURCE.replace(':address a owl:DatatypeProperty ; rdfs:domain :Depot ; rdfs:range xsd:string .', ''))
    assert "Depot" in schema.tables and not bundle.unresolved


def test_single_functional_inverse_functional_object_property(tmp_path):
    text = SOURCE.replace(' ; owl:inverseOf :certificateFor', '')
    # Remove the other view; one functional + inverse-functional role alone is sufficient.
    text = '\n'.join(line for line in text.splitlines() if not line.startswith(':artifactCertificate a'))
    _, _, bundle = inputs(text)
    assert not bundle.unresolved
    assert len([c for t in bundle.tables for c in t.columns if reference_cardinality(c)]) == 1


def test_reordering_serialization_and_headers_preserve_mapping(tmp_path):
    graph, schema, bundle = inputs()
    second = Graph().parse(data=graph.serialize(format="xml"), format="xml")
    other_schema = build_schemata(build_ontology(second))
    assert schema.to_dict() == other_schema.to_dict()
    for table in schema.tables.values():
        if not table.foreign_keys:
            for c in table.columns:
                if not c.is_primary_key:
                    c.name = "Renamed_" + str(table.columns.index(c))
    renamed = adapt_schema(schema, graph)
    assert not renamed.unresolved
    assert {c.id for t in bundle.tables for c in t.columns} == {c.id for t in renamed.tables for c in t.columns}


def test_original_retail_owl_now_converts_and_populates_offline(tmp_path):
    source = HERE / "examples/generalization/retail_inventory_final.owl"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "97fae99f6d9a54d92c7dae6b5d5b8203e2746505253fd5a3f09b6d18b142f2b1"
    schema, bundle, *_ = load_pipeline_inputs(source)
    assert not bundle.unresolved and len(schema.references) == 3
    assert {r.property_iri.rsplit("#", 1)[-1] for r in schema.references} == {"forProduct", "suppliedBy", "describesProduct"}
    results, registry, provider = plans(bundle, tmp_path)
    report = populate(bundle, results, registry, tmp_path / "population",
        row_counts={"Supplier": 4, "Product": 8, "ProductSpecification": 8, "InventoryRecord": 12}, chunk_size=3)
    rows = csvs(tmp_path / "population", report)
    assert report["total_rows"] == 32 and len(provider.requests) == 4
    spec_refs = [r["describesProduct"] for r in rows["ProductSpecification"]]
    assert len(set(spec_refs)) == 8
    for table, key in (("Supplier", "supplierCode"), ("Product", "SKU"), ("ProductSpecification", "specificationCode")):
        assert len({r[key] for r in rows[table]}) == len(rows[table])


def test_natural_membership_uses_realized_count_not_unused_default_target(tmp_path):
    _, _, bundle = inputs()
    results, registry, _ = plans(bundle, tmp_path)
    table = next(t for t in bundle.tables if t.name == "Certificate")
    fk = next(c for c in table.columns if reference_cardinality(c))
    scenario = {"driving_relationships": {table.id: fk.id}, "memberships": {fk.id: {"children_per_parent": 1}}}
    report = populate(bundle, results, registry, tmp_path / "population", row_count=100,
        row_counts={"Artifact": 7, "Depot": 2}, scenario=scenario)
    rows = csvs(tmp_path / "population", report)
    assert len(rows["Certificate"]) == 7 and len({r["certificateFor"] for r in rows["Certificate"]}) == 7


@pytest.mark.parametrize("declaration", ["owl:DatatypeProperty", "owl:DatatypeProperty, owl:ObjectProperty, owl:FunctionalProperty"])
def test_nonfunctional_or_mixed_property_key_is_not_misinterpreted(declaration):
    _, _, bundle = inputs(SOURCE.replace(":serial a owl:DatatypeProperty, owl:FunctionalProperty", ":serial a " + declaration))
    assert any("hasKey" in u for u in bundle.unresolved)


def test_decimal_key_checks_value_space_not_just_lexical_spelling(tmp_path):
    from contracts.method_builder import accept_method
    from contracts.models import ContractRef, MethodSpec, PlanResult
    from contracts.semantic import compile_semantic
    text = '''@prefix : <urn:numeric-keys:> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        :Record a owl:Class; rdfs:label "Record"; owl:hasKey (:code) .
        :code a owl:DatatypeProperty,owl:FunctionalProperty; rdfs:domain :Record; rdfs:range xsd:decimal; rdfs:label "Code" .'''
    _, _, bundle = inputs(text)
    registry = Registry(); install_builtins(registry)
    spec = MethodSpec("decimal_spelling", "1", "Mechanical fixture: equal decimals with different lexical forms.", {"value": "decimal"},
        {"type": "object", "properties": {}, "additionalProperties": False},
        implementation='def generate(context, parameters, entity_keys):\n    return [{"value": "1.0" if key % 2 else "1.00"} for key in entity_keys]\n')
    assert accept_method(registry, spec, {})["passed"]
    planner = Planner(registry, None, tmp_path)
    raw = planner._payload(bundle, bundle.tables[0])
    decision = SemanticDecision("Record.Code", "independent", "Adversarial numeric equality fixture; not a valid unique law.", "decimal_spelling", family="algorithmic")
    proposal, _ = compile_semantic(raw, SemanticPlan([decision]), "offline-adversarial-fixture")
    validation = validate(proposal, bundle, registry)
    assert validation.executable, asdict(validation)
    for definition in proposal.definitions:
        registry.add_contract(definition)
    with pytest.raises(ValueError, match="value-space collision"):
        populate(bundle, [PlanResult(bundle.tables[0].id, proposal, validation)], registry, tmp_path / "bad", row_count=2, chunk_size=1)
    assert not (tmp_path / "bad/private/ground_truth.json").exists()
