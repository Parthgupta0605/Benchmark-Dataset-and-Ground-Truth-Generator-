"""Executable source relationships; offline laws are explicitly mechanical."""
import csv
import json
from pathlib import Path

import pytest
from rdflib import Graph

from contracts import adapt_schema
from contracts.population import populate
from ontology.audit import audit
from ontology.parser import build_ontology
from ontology.schema_builder import BuildConfig, build_schemata
from tests.test_scalar_owl_projections import plans


PREFIXES = """
@prefix : <urn:relations:> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
SOURCE = PREFIXES + """
:A a owl:Class ; rdfs:subClassOf :Agent ; owl:equivalentClass <urn:external:Alias> ;
    owl:disjointWith :B ; owl:hasKey (:code) .
:B a owl:Class . :Role a owl:Class . :Event a owl:Class .
:Restricted a owl:Class ; rdfs:subClassOf :A ;
    owl:equivalentClass [owl:intersectionOf (:A [a owl:Restriction; owl:onProperty :connect; owl:allValuesFrom :B])] .
:code a owl:DatatypeProperty ; rdfs:domain :A ; rdfs:range xsd:string ; rdfs:subPropertyOf <urn:external:code> .
:connect a owl:ObjectProperty ; rdfs:domain :A ; rdfs:range :B ; owl:inverseOf :connectedFrom .
:connectedFrom a owl:ObjectProperty ; rdfs:domain :B ; rdfs:range :A .
:special a owl:ObjectProperty ; rdfs:domain :A ; rdfs:range :B ; rdfs:subPropertyOf :connect .
:parent a owl:ObjectProperty, owl:TransitiveProperty ; rdfs:domain :A ; rdfs:range :A .
:reports a owl:ObjectProperty ; rdfs:domain [owl:unionOf (:A :B)] ; rdfs:range [owl:unionOf (:A :B)] .
:role a owl:ObjectProperty ; rdfs:domain [owl:unionOf (:A :B)] ; rdfs:range :Role .
:chosen a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain :A ; rdfs:range [owl:unionOf (:B :Role)] .
:oneFor a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain :A ; rdfs:range :B ; owl:inverseOf :forOne .
:forOne a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain :B ; rdfs:range :A .
:atEvent a owl:ObjectProperty ; rdfs:domain :A ; rdfs:range :Event .
:causedBy a owl:ObjectProperty ; rdfs:domain :Event ; rdfs:range :B .
:derived owl:propertyChainAxiom (:atEvent :causedBy) .
"""


def convert(source=SOURCE):
    graph = Graph().parse(data=source, format="turtle")
    schema = build_schemata(build_ontology(graph), BuildConfig(relationship_projection="relational"))
    bundle = adapt_schema(schema, graph)
    return graph, schema, bundle


def read_views(out):
    with (out / "relationships/edges.csv").open(newline="", encoding="utf-8") as handle:
        edges = {(row["subject_entity"], row["property_iri"], row["object"], row["object_kind"]) for row in csv.DictReader(handle)}
    with (out / "relationships/memberships.csv").open(newline="", encoding="utf-8") as handle:
        members = {(row["class_iri"], row["entity"]) for row in csv.DictReader(handle)}
    return edges, members


def test_projection_is_generic_and_keeps_external_references_as_identity_only():
    graph, schema, bundle = convert()
    assert not bundle.unresolved and audit(schema).ok
    spec = schema.mapping_policy["relational_projection"]
    assert any(rule["referenced_only"] and "urn:relations:Agent" in rule["class_iris"] for rule in spec["entities"])
    assert not any(reference.child_table == reference.parent_table for reference in schema.references)
    reports = [rule for rule in spec["assertion_tables"] if rule["property_iri"] == "urn:relations:reports"]
    assert len(reports) == 4
    owners = [rule for rule in spec["assertion_tables"] if rule["property_iri"] in ("urn:relations:connect", "urn:relations:connectedFrom")]
    assert len(owners) == 1
    assert len(bundle.ontology_evidence["statements"]) == len(graph)
    assert spec["literal_keys"][0]["owner_table"]
    assert not build_ontology(graph).data_properties["urn:relations:code"].functional


@pytest.mark.parametrize("chunk", [1, 3])
def test_population_materializes_consistent_relationship_views_without_assurance(tmp_path, chunk):
    _, schema, bundle = convert()
    results, registry, _ = plans(bundle, tmp_path)
    out = tmp_path / "population"
    report = populate(bundle, results, registry, out, row_count=4, seed=19, chunk_size=chunk)
    assert report["execution"]["engine"] == "column_group_dag"
    assert report["ontology_relationships"]["attribute_value_copies"] == 0
    edges, members = read_views(out)
    def pairs(prop):
        return {(s, o) for s, p, o, kind in edges if p == "urn:relations:" + prop and kind == "entity"}
    assert pairs("connect") and pairs("connectedFrom") == {(o, s) for s, o in pairs("connect")}
    assert pairs("special") <= pairs("connect")
    assert {(a, d) for a, b in pairs("parent") for c, d in pairs("parent") if b == c} <= pairs("parent")
    assert {(a, d) for a, b in pairs("atEvent") for c, d in pairs("causedBy") if b == c} <= pairs("derived")
    assert all(("urn:relations:A", s) in members and ("urn:relations:A", o) in members for s, o in pairs("parent"))
    assert {e for c, e in members if c == "urn:relations:A"} == {e for c, e in members if c == "urn:external:Alias"}
    assert not ({e for c, e in members if c == "urn:relations:A"} & {e for c, e in members if c == "urn:relations:B"})
    for prop in ("chosen", "oneFor", "forOne"):
        assert len(pairs(prop)) == len({s for s, _ in pairs(prop)})
    assert all(("urn:relations:B", o) in members for s, o in pairs("connect") if ("urn:relations:Restricted", s) in members)
    literal_pairs = {(s, o) for s, p, o, kind in edges if p == "urn:relations:code" and kind == "literal"}
    assert len(literal_pairs) == 4 and len({o for _, o in literal_pairs}) == 4
    assert not (out / "assurance").exists()


def test_official_org_converts_without_loading_foaf_or_calling_a_model():
    source = Path(__file__).resolve().parents[1] / "ontologies/org.ttl"
    graph = Graph().parse(source, format="turtle")
    schema = build_schemata(build_ontology(graph))
    bundle = adapt_schema(schema, graph)
    assert not bundle.unresolved and audit(schema).ok
    spec = schema.mapping_policy["relational_projection"]
    assert len(spec["assertion_tables"]) > 0
    assert spec["chains"] and spec["all_values"] and spec["disjoint"]
    assert bundle.ontology_evidence["coverage"]["lost_assertions"] == 0
    assert bundle.ontology_evidence["schema_structure"]["coverage"]["mapped_declared_classes"] == 9


def test_contradictory_class_hierarchy_is_reported_instead_of_ignored():
    _, _, bundle = convert(PREFIXES + ":A a owl:Class; owl:disjointWith :B . :B a owl:Class . :C a owl:Class; rdfs:subClassOf :A,:B .")
    assert any("Unsatisfiable requested class" in item for item in bundle.unresolved)
