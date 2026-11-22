from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path
import sqlite3

import pytest
from rdflib import Graph, OWL, RDF, RDFS, URIRef

from contracts import Planner, Registry, install_builtins, adapt_schema
from contracts.ground_truth import export_ground_truth
from contracts.models import ContractRef, Identity, MembershipRule, Parameter
from contracts.population import populate, table_order
from contracts.population_config import PopulationScenario
from contracts.semantic import SourceRef
from examples.generalization.fixtures import HERE, fixture_provider, ontology_case
from ontology.parser import build_ontology
from ontology.schema_builder import build_schemata
from scripts.export_public_tables import export_public


def compile_case(tmp_path, name="archive_loans", renamed=False):
    schema, bundle, decisions = ontology_case(name)
    if renamed:
        rename_fixture(bundle, decisions)
    registry = Registry(); install_builtins(registry)
    results = Planner(registry, fixture_provider(bundle, decisions), tmp_path / "plan", planning_mode="semantic").plan_bundle(bundle)
    assert all(r.validation.executable for r in results), [asdict(r.validation) for r in results]
    return schema, bundle, results, registry


def rename_fixture(bundle, decisions):
    names = {}
    for i, t in enumerate(bundle.tables):
        for j, c in enumerate(t.columns):
            names[t.name + "." + c.name] = f"Renamed{i}.field{j}"
    for i, t in enumerate(bundle.tables):
        t.name = f"Renamed{i}"
        for j, c in enumerate(t.columns):
            c.name = f"field{j}"
        for d in decisions[t.id]:
            d.target = names[d.target]
            for s in d.sources:
                s.attribute_ref = names[s.attribute_ref]
            if d.expression:
                d.expression.args = [{"column": names[a["column"]]} if "column" in a else a for a in d.expression.args]


def canonical(path):
    with sqlite3.connect(path / "private/canonical.sqlite3") as db:
        return [(t, n, json.loads(c), json.loads(p)) for t, n, c, p in db.execute("SELECT tab,ordinal,canonical,parents FROM rows ORDER BY tab,ordinal")]


@pytest.mark.parametrize("name", ["archive_loans", "field_observations"])
def test_unfamiliar_ontology_rename_seed_chunk_and_observation_identity(tmp_path, name):
    prepared = [compile_case(tmp_path / str(i), name, renamed=bool(i)) for i in (0, 1)]
    for i, (_, bundle, results, registry) in enumerate(prepared):
        for size in (1, 5):
            populate(bundle, results, registry, tmp_path / str(i) / str(size), row_count=7, seed=11, chunk_size=size)
        assert canonical(tmp_path / str(i) / "1") == canonical(tmp_path / str(i) / "5")
    assert canonical(tmp_path / "0/1") == canonical(tmp_path / "1/1")
    _, bundle, results, registry = prepared[0]
    populate(bundle, results, registry, tmp_path / "different_seed", row_count=7, seed=89)
    assert canonical(tmp_path / "0/1") != canonical(tmp_path / "different_seed")
    if name == "archive_loans":
        columns = {c.property_iri: c.id for t in bundle.tables for c in t.columns if not c.foreign_table}
        loan = next(t for t in bundle.tables if any(c.property_iri == "urn:archive:total" for c in t.columns))
        for t, _, row, _ in canonical(tmp_path / "0/1"):
            if t == loan.id:
                assert Decimal(row[columns["urn:archive:total"]]) == row[columns["urn:archive:days"]] * Decimal(row[columns["urn:archive:daily_rate"]])
    else:
        c = {c.property_iri: c for t in bundle.tables for c in t.columns}
        assert c["urn:field:baseline"].identity != c["urn:field:reading"].identity
        # The FK does not turn a varying observation into an inherited baseline.
        truth = json.loads((tmp_path / "0/1/private/ground_truth.json").read_text())
        assert all(c["urn:field:baseline"].id not in p["source"]["column_ids"] for p in truth["pairs"])


def test_multiple_parents_optional_participation_and_variable_fanout(tmp_path):
    _, bundle, results, registry = compile_case(tmp_path)
    child = next(t for t in bundle.tables if sum(bool(c.foreign_table) for c in t.columns) == 2)
    driving = next(c for c in child.columns if c.property_iri == "urn:archive:loan_archive")
    from contracts.models import Evidence
    ev = Evidence("schema_explicit", "reviewed generalization fixture membership")
    rule = MembershipRule(distinct_parents=4, count_method=ContractRef("sample_integer", "1"),
        parameters={"min": Parameter(1, ev), "max": Parameter(5, ev)})
    scenario = PopulationScenario(driving_relationships={child.id: driving.id}, memberships={driving.id: rule})
    report = populate(bundle, results, registry, tmp_path / "population", row_count=7, scenario=scenario, seed=35)
    rows = [r for t, _, _, r in canonical(tmp_path / "population") if t == child.id]
    counts = Counter(r[driving.id] for r in rows)
    assert len(counts) == 4 and all(1 <= n <= 5 for n in counts.values()) and len(set(counts.values())) > 1
    assert all(c["passed"] for c in report["fk_checks"])
    assert json.loads((tmp_path / "population/manifest.json").read_text())["execution"]["additional_parent_reads"] > 0


@pytest.mark.parametrize("construct", [OWL.hasKey, OWL.equivalentClass, OWL.propertyChainAxiom])
def test_unsupported_source_constructs_remain_explicit(construct):
    graph = Graph().parse(HERE / "field_observations.ttl")
    graph.add((URIRef("urn:field:Station"), construct, URIRef("urn:field:unsupported")))
    bundle = adapt_schema(build_schemata(build_ontology(graph)), graph)
    assert any(str(construct) in message for message in bundle.unresolved)
    assert any(f.predicate == str(construct) for t in bundle.tables for f in t.facts)


def test_required_scalar_owl_restrictions_enforce_nonnull():
    graph = Graph().parse(data='''@prefix ex: <urn:test:> . @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        ex:Node a owl:Class; rdfs:subClassOf [a owl:Restriction; owl:onProperty ex:code; owl:minCardinality 1] .
        ex:code a owl:DatatypeProperty; rdfs:domain ex:Node; rdfs:range xsd:string .
        ex:tag a owl:DatatypeProperty; rdfs:domain ex:Node; rdfs:range xsd:string .''', format="turtle")
    bundle = adapt_schema(build_schemata(build_ontology(graph)), graph)
    col = next(c for t in bundle.tables for c in t.columns if c.property_iri == "urn:test:code")
    assert any(f.predicate == "nullable" and f.value is False and f.evidence.origin == "schema_conversion" for f in col.facts)
    assert any(f.predicate == "owl_scalar_projection" and f.value["owl_open_world"] for f in col.facts)


def test_unsupported_fk_cycle_fails_with_explicit_strategy_requirement(tmp_path):
    _, bundle, _, _ = compile_case(tmp_path)
    first, second = bundle.tables[:2]
    col = deepcopy(first.columns[0]); col.id = "cycle.first"; col.primary_key = False
    col.foreign_table, col.foreign_column = second.id, second.columns[0].id
    first.columns.append(col)
    col = deepcopy(second.columns[0]); col.id = "cycle.second"; col.primary_key = False
    col.foreign_table, col.foreign_column = first.id, first.columns[0].id
    second.columns.append(col)
    with pytest.raises(ValueError, match="explicit population strategy"):
        table_order(bundle)
    with pytest.raises(ValueError, match="explicit population strategy"):
        Planner(Registry(), None, tmp_path / "cycle", planning_mode="semantic").plan_bundle(bundle)
    assert len(list((tmp_path / "cycle/capabilities/requests").glob("*.json"))) == 1


def test_unsupported_source_creates_a_typed_gap_before_model_use(tmp_path, monkeypatch):
    from contracts.capabilities import SourceCapabilityError
    from scripts.run_pipeline import load_pipeline_inputs
    graph=Graph().parse(HERE / "field_observations.ttl")
    graph.add((URIRef('urn:field:Station'),OWL.hasKey,URIRef('urn:field:unknownKey')))
    path=tmp_path/'unsupported.ttl';graph.serialize(path,format='turtle')
    with pytest.raises(SourceCapabilityError) as error:
        load_pipeline_inputs(path)
    assert error.value.capability.kind=='ontology_feature'
    assert error.value.bundle.unresolved
    from scripts import run_pipeline
    monkeypatch.setattr('sys.argv',['run_pipeline','--ontology',str(path),'--out',str(tmp_path/'blocked')])
    assert run_pipeline.main()==1
    report=json.loads((tmp_path/'blocked/pipeline_report.json').read_text())
    assert report['capability_request']['request']['kind']=='ontology_feature'
    assert (tmp_path/'blocked/input_blocked.json').exists()


def test_unsupported_inverse_shape_is_not_silently_accepted():
    graph=Graph().parse(HERE / "field_observations.ttl")
    # No declared inverse endpoints or functional scalar mapping for this axiom.
    graph.add((URIRef('urn:field:at_station'),OWL.inverseOf,URIRef('urn:field:unknownInverse')))
    bundle=adapt_schema(build_schemata(build_ontology(graph)),graph)
    assert any(str(OWL.inverseOf) in issue for issue in bundle.unresolved)
