"""Class coverage and faithful source topology across independent ontologies."""
import json
from pathlib import Path

from rdflib import Graph, OWL, RDFS, URIRef

from contracts import Planner, Registry, adapt_schema, install_builtins
from contracts.semantic import semantic_context
from ontology.audit import audit
from ontology.evidence import planner_view
from ontology.explain import explain_concepts
from ontology.parser import build_ontology
from ontology.schema_builder import build_schemata
from ontology.structure_evidence import endpoint_expression
from scripts import build_schema


PREFIXES = """
@prefix : <urn:unseen:> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""


def convert(source):
    graph = Graph().parse(data=PREFIXES + source, format="turtle")
    onto = build_ontology(graph)
    schema = build_schemata(onto)
    return graph, onto, schema, adapt_schema(schema, graph)


def test_relationship_only_and_isolated_classes_survive_without_invented_fields():
    _, onto, schema, bundle = convert("""
        :A a owl:Class . :B a owl:Class . :C a owl:Class .
        :D a owl:Class ; rdfs:subClassOf :A .
        :assigned a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain :A ; rdfs:range :B .
    """)
    by_owner = {table.source_concepts[0]: table for table in schema.tables.values()}
    assert len(by_owner) == 4 and not schema.dropped_concepts
    assert by_owner["urn:unseen:C"].column_names == ["ID"]
    assert len(by_owner["urn:unseen:A"].foreign_keys) == 1
    assert by_owner["urn:unseen:D"].primary_key.foreign_key.table == by_owner["urn:unseen:A"].name
    assert not bundle.unresolved and audit(schema, len(onto.concepts)).ok
    explanation = next(value for value in explain_concepts(onto) if value.iri == "urn:unseen:C")
    assert explanation.outcome != "dropped" and "identity retained" in explanation.reason


def test_source_structure_reaches_actual_model_context(tmp_path):
    _, _, schema, bundle = convert("""
        :A a owl:Class . :B a owl:Class .
        :assigned a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain :A ; rdfs:range :B .
    """)
    registry = Registry()
    install_builtins(registry)
    payload = Planner(registry, None, tmp_path, planning_mode="semantic")._payload(bundle, bundle.tables[0])
    structure = semantic_context(payload)["ontology_evidence"]["schema_structure"]
    assert structure["coverage"]["mapped_declared_classes"] == 2
    role = structure["object_properties"][0]
    assert role["property_iri"] == "urn:unseen:assigned" and role["functional_asserted"]
    assert role["domain"] == {"kind": "named_class", "iri": "urn:unseen:A"}
    assert role["scalar_projections"][0]["table"] in schema.tables
    assert role["execution_certified"] is False
    assert all(item["identity_retained_without_local_literals"] for item in structure["classes"])


def test_union_is_not_ambiguous_owl_or_multiple_scalar_foreign_keys():
    _, _, schema, bundle = convert("""
        :A a owl:Class . :B a owl:Class . :C a owl:Class .
        :assigned a owl:ObjectProperty, owl:FunctionalProperty ;
            rdfs:domain [owl:unionOf (:A :B)] ; rdfs:range :C .
    """)
    role = bundle.ontology_evidence["schema_structure"]["object_properties"][0]
    assert role["domain"] == {"kind": "union", "members": [
        {"kind": "named_class", "iri": "urn:unseen:A"},
        {"kind": "named_class", "iri": "urn:unseen:B"}]}
    assert not role["scalar_projections"] and len(role["assertion_projections"]) == 2
    assert len(schema.references) == 4 and not bundle.unresolved


def test_separate_domain_assertions_keep_intersection_semantics():
    _, _, schema, bundle = convert("""
        :A a owl:Class . :B a owl:Class . :C a owl:Class .
        :assigned a owl:ObjectProperty ; rdfs:domain :A, :B ; rdfs:range :C .
    """)
    domain = bundle.ontology_evidence["schema_structure"]["object_properties"][0]["domain"]
    assert domain["kind"] == "intersection"
    assert domain["origin"] == "multiple_domain_or_range_assertions"
    assert schema.references and not bundle.unresolved
    spec = schema.mapping_policy["relational_projection"]
    assert any(rule["intersection_members"] == ["urn:unseen:A", "urn:unseen:B"] for rule in spec["entities"])


def test_external_references_do_not_fetch_or_merge_another_ontology():
    graph, onto, schema, bundle = convert("""
        :A a owl:Class .
        :assigned a owl:ObjectProperty ; rdfs:domain :A ; rdfs:range <urn:other:Entity> .
    """)
    assert set(onto.concepts) == {"urn:unseen:A"} and len(schema.tables) == 3
    evidence = bundle.ontology_evidence
    role = evidence["schema_structure"]["object_properties"][0]
    assert role["referenced_only_class_iris"] == ["urn:other:Entity"]
    assert role["endpoint_classes_without_table"] == []
    assert any(rule["referenced_only"] and "urn:other:Entity" in rule["class_iris"]
               for rule in schema.mapping_policy["relational_projection"]["entities"])
    assert evidence["coverage"]["preserved_assertions"] == len(graph)


def test_self_role_uses_two_references_to_the_same_entity_population():
    _, _, schema, bundle = convert("""
        :A a owl:Class .
        :assigned a owl:ObjectProperty ; rdfs:domain :A ; rdfs:range :A .
    """)
    assert len(schema.tables) == 2 and not bundle.unresolved
    role = planner_view(bundle.ontology_evidence)["schema_structure"]["object_properties"][0]
    assert role["self_type_possible"] and not role["scalar_projections"]
    assert len(role["assertion_projections"]) == 1


def test_structure_is_stable_across_rdf_serialization():
    graph, _, schema, bundle = convert("""
        :A a owl:Class . :B a owl:Class . :C a owl:Class .
        :assigned a owl:ObjectProperty ; rdfs:domain [owl:unionOf (:A :B)] ; rdfs:range :C .
    """)
    copy = Graph().parse(data=graph.serialize(format="xml"), format="xml")
    second = adapt_schema(build_schemata(build_ontology(copy)), copy)
    assert second.ontology_evidence["schema_structure"] == bundle.ontology_evidence["schema_structure"]
    assert schema.mapping_policy["empty_classes"] == "retain_entity_identity"


def test_schema_cli_preserves_provisional_tables_on_source_capability_block(monkeypatch, tmp_path):
    source, out = tmp_path / "source.ttl", tmp_path / "output"
    source.write_text(PREFIXES + ":A a owl:Class ; owl:disjointWith :B . :B a owl:Class . :C a owl:Class; rdfs:subClassOf :A,:B .", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["build_schema", "--ontology", str(source), "--out", str(out)])
    assert build_schema.main() == 1
    assert not (out / "schema.json").exists()
    assert len(json.loads((out / "blocked_schema.json").read_text())["tables"]) == 3
    report = json.loads((out / "schema_report.json").read_text())
    assert report["provisional_tables"] == 3 and not report["accepted_for_planning"]
    assert "3 provisional tables" in report["error"]


def test_official_org_keeps_all_local_classes_without_loading_foaf():
    source = Path(__file__).resolve().parents[1] / "ontologies/org.ttl"
    graph = Graph().parse(source, format="turtle")
    onto = build_ontology(graph)
    schema = build_schemata(onto)
    bundle = adapt_schema(schema, graph)
    assert len(onto.concepts) == 9 and not schema.dropped_concepts
    assert bundle.ontology_evidence["schema_structure"]["coverage"]["mapped_declared_classes"] == 9
    assert all(iri.startswith("http://www.w3.org/ns/org#") for iri in onto.concepts)
    structure = bundle.ontology_evidence["schema_structure"]
    role = next(value for value in structure["object_properties"] if value["property_iri"].endswith("#reportsTo"))
    assert role["domain"]["kind"] == role["range"]["kind"] == "union"
    assert "http://xmlns.com/foaf/0.1/Agent" in role["referenced_only_class_iris"]
    assert not role["scalar_projections"]
    assert not bundle.unresolved
    assert bundle.ontology_evidence["coverage"]["preserved_assertions"] == len(graph)


def test_cyclic_expression_is_explicit_without_infinite_recursion():
    graph = Graph().parse(data=PREFIXES + ":p rdfs:domain _:x . _:x owl:unionOf (_:x) .", format="turtle")
    domain = endpoint_expression(graph, URIRef("urn:unseen:p"), RDFS.domain)
    assert domain["members"][0] == {"kind": "unsupported", "reason": "cyclic_class_expression"}
