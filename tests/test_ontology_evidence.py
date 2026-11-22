"""Unseen source-evidence architecture fixtures; offline domain choices are labelled."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest
from rdflib import Graph, Literal, OWL, RDF, RDFS, URIRef

from contracts import FakeAdapter, Planner, Registry, adapt_schema, install_builtins
from contracts.input_adapter import ColumnMapping
from contracts.models import InputBundle, decode
from contracts.population import populate, table_order
from contracts.population_plan import reference_sources
from contracts.semantic import (SemanticDecision, SemanticError, SemanticPlan, compile_semantic,
                                semantic_context, semantic_schema, trusted_inventory)
from core.model import Column
from core.model import SchemaSet
from ontology.loader import load_with_imports
from ontology.parser import build_ontology
from ontology.schema_builder import build_schemata
from scripts.run_pipeline import load_pipeline_inputs


NS = "urn:marine:"
SOURCE = (Path(__file__).resolve().parents[1] / "examples/generalization/harbor_roles.ttl").read_text(encoding="utf-8")


def inputs(text=SOURCE):
    graph = Graph().parse(data=text, format="turtle")
    schema = build_schemata(build_ontology(graph))
    return graph, schema, adapt_schema(schema, graph)


def payload(bundle, table, tmp_path, registry=None):
    registry = registry or Registry()
    install_builtins(registry)
    return Planner(registry, None, tmp_path, planning_mode="semantic")._payload(bundle, table), registry


def test_complete_asserted_evidence_and_distinct_correspondence_axes():
    graph, schema, bundle = inputs()
    evidence = bundle.ontology_evidence
    assert not bundle.unresolved
    assert evidence["coverage"]["source_triples"] == len(graph) == len(evidence["statements"])
    assert evidence["coverage"]["lost_assertions"] == 0
    assert evidence["scope"] == "complete_resolved_graph" and evidence["truncated"] is False
    assert {s["assertion"] for s in evidence["statements"]} == {"asserted"}
    assert evidence["reasoning"]["entailed_statements"] == []
    assert evidence["reasoning"]["unique_name_assumption"] is False
    assert {s["object"].get("language") for s in evidence["statements"] if s["predicate"] == str(RDFS.label)} >= {"en", "de"}
    kinds = {c["kind"] for c in evidence["correspondences"]}
    assert kinds == {"same_property_iri", "asserted_equivalent_property", "asserted_individual_identity", "asserted_individual_difference"}
    assert all(c["join_label"] == "unresolved" for c in evidence["correspondences"])
    assert len(schema.references) == 2
    assert {r.property_iri for r in schema.references} == {NS + "origin", NS + "destination"}
    assert len({r.child_column for r in schema.references}) == 2
    refs = [m for m in evidence["mappings"] if m["kind"] == "foreign_key"]
    assert len(refs) == 2 and all(m["assumption"] and m["evidence_ids"] for m in refs)
    # Same label, distinct properties, distinct canonical meanings.
    codes = [c for t in bundle.tables for c in t.columns if c.name == "Code"]
    assert len(codes) == 2 and codes[0].identity != codes[1].identity
    assert decode(InputBundle, asdict(bundle)) == bundle
    assert evidence["mapping_policy"]["key_strategy"] == "synthesized_class_identifier"
    assert SchemaSet.from_dict(schema.to_dict()).mapping_policy == schema.mapping_policy


def test_planner_sees_all_roles_individuals_and_source_provenance(tmp_path):
    _, _, bundle = inputs()
    target = next(t for t in bundle.tables if NS + "Vessel" in t.class_iris)
    raw, _ = payload(bundle, target, tmp_path)
    context = semantic_context(raw)
    assert {s["id"]: s["ntriples"] for s in context["ontology_evidence"]["statements"]} == {
        s["id"]: s["ntriples"] for s in bundle.ontology_evidence["statements"]}
    assert context["ontology_evidence"]["projection"] == "lossless_assertions_as_NTriples"
    assert context["input_coverage"]["truncated"] is False
    assert len(context["relations"]) == 2
    assert set(context["ontology_evidence"]["statements"][0]) >= {"id", "assertion", "interpretation"}
    assert len(context["attributes"]) == sum(len(t.columns) for t in bundle.tables)
    all_ids = {s["id"] for s in context["ontology_evidence"]["statements"]}
    assert all_ids <= set(trusted_inventory(raw)["evidence"])
    assert any(str(OWL.sameAs) in s["ntriples"] for s in context["ontology_evidence"]["statements"])
    assert all("entity_owner_iri" in c for c in context["attributes"])
    assert "uncertainty" in json.dumps(semantic_schema(raw))


def test_reordering_serialization_and_renames_preserve_semantic_ids(tmp_path):
    graph, schema, bundle = inputs()
    alternate = Graph()
    for triple in reversed(list(graph)):
        alternate.add(triple)
    roundtrip = Graph().parse(data=alternate.serialize(format="xml"), format="xml")
    second = adapt_schema(build_schemata(build_ontology(roundtrip)), roundtrip)
    assert second.ontology_evidence["statements"] == bundle.ontology_evidence["statements"]
    assert second.ontology_evidence["mappings"] == bundle.ontology_evidence["mappings"]
    for table in schema.tables.values():
        for i, col in enumerate(table.columns):
            if not col.is_primary_key and not col.foreign_key:
                col.name = "renamed_" + str(i)
    renamed = adapt_schema(schema, graph)
    assert renamed.ontology_evidence["statements"] == bundle.ontology_evidence["statements"]
    assert renamed.ontology_evidence["mappings"] == bundle.ontology_evidence["mappings"]


def test_multiple_domains_are_intersection_not_vocabulary_union():
    _, _, bundle = inputs(SOURCE.replace("rdfs:domain [ a owl:Class ; owl:unionOf (:Vessel :Port) ]", "rdfs:domain :Vessel, :Port"))
    categories = [c for t in bundle.tables for c in t.columns if c.property_iri == NS + "category"]
    assert len(categories) == 2 and categories[0].identity != categories[1].identity
    mappings = [m for m in bundle.ontology_evidence["mappings"] if m.get("property_iri") == NS + "category"]
    assert all(m["domain_semantics"] == "intersection" for m in mappings)


def test_lexical_identity_import_sources_and_import_limit(tmp_path):
    root, imported = tmp_path / "root.ttl", tmp_path / "import.ttl"
    root.write_text(SOURCE + '\n:Ontology owl:imports <urn:dependency> .\n:portA :serial "01"^^xsd:integer .', encoding="utf-8")
    imported.write_text('@prefix owl: <http://www.w3.org/2002/07/owl#> . <urn:dependency> a owl:Ontology .', encoding="utf-8")
    schema, bundle, _, report = load_pipeline_inputs(root, {"urn:dependency": str(imported)})
    literal = next(s["object"] for s in bundle.ontology_evidence["statements"] if s["predicate"] == NS + "serial")
    assert literal == {"kind": "literal", "value": "01", "datatype": "http://www.w3.org/2001/XMLSchema#integer", "language": None}
    assert len(report.documents) == 2 and all(len(d["sha256"]) == 64 for d in report.documents)
    _, limited = load_with_imports(root, {"urn:dependency": str(imported)}, max_files=1)
    assert limited.parse_errors and "max_files" in next(iter(limited.parse_errors.values()))


@pytest.mark.parametrize("axiom", [":Port owl:hasKey (:portCode) .", ":Port owl:equivalentClass :Vessel .",
    ":origin owl:propertyChainAxiom (:destination :origin) .", ":origin a owl:SymmetricProperty ."])
def test_unsupported_semantics_are_preserved_and_blocked(axiom):
    graph, _, bundle = inputs(SOURCE + axiom)
    assert bundle.unresolved
    assert len(bundle.ontology_evidence["statements"]) == len(graph)
    assert bundle.ontology_evidence["coverage"]["blocking_diagnostics"] == bundle.unresolved
    assert bundle.ontology_evidence["coverage"]["interpretation_counts"]["preserved_not_executable"]


def test_ambiguous_relationship_projection_is_explicitly_blocked():
    _, _, bundle = inputs(SOURCE.replace("rdfs:domain :Vessel ; rdfs:range :Port .", "rdfs:domain :Vessel, :Port ; rdfs:range :Port ."))
    assert any("ambiguous object domain/range" in d for d in bundle.unresolved)


def test_same_subject_equivalence_obligation_is_not_silently_ignored():
    _, _, bundle = inputs(SOURCE.replace('rdfs:label "Registration" ; rdfs:domain :Port', 'rdfs:label "Registration" ; rdfs:domain :Vessel'))
    assert any("equivalent-property value/constraint obligation" in d for d in bundle.unresolved)


def test_transitive_equivalence_obligation_is_checked_without_claiming_a_reasoner():
    text = SOURCE.replace('owl:equivalentProperty :vesselCode', 'owl:equivalentProperty :middle')
    text += ':middle a owl:DatatypeProperty ; rdfs:range xsd:string ; owl:equivalentProperty :portCode .'
    _, _, bundle = inputs(text)
    assert any("equivalent-property value/constraint obligation" in d for d in bundle.unresolved)
    assert bundle.ontology_evidence["reasoning"]["entailed_statements"] == []


def test_self_property_equivalence_does_not_invent_a_value_obligation():
    _, _, bundle = inputs(SOURCE + ':region owl:equivalentProperty :region .')
    assert not bundle.unresolved


def test_datatype_facets_retain_base_type_and_enforced_bounds():
    _, _, bundle = inputs(SOURCE + ''':capacity a owl:DatatypeProperty ; rdfs:domain :Vessel ;
 rdfs:range [ a rdfs:Datatype ; owl:onDatatype xsd:integer ;
 owl:withRestrictions ([xsd:minInclusive 2] [xsd:maxInclusive 9]) ] .''')
    column = next(c for t in bundle.tables for c in t.columns if c.property_iri == NS + "capacity")
    assert column.dtype == "integer"
    assert {f.predicate: f.value for f in column.facts if f.predicate in ("min", "max")} == {"min": 2, "max": 9}
    assert not bundle.unresolved


@pytest.mark.parametrize("provenance", ["source_fact", "ontology_asserted", "ontology_entailed", "external_source", "user_requirement"])
def test_raw_ontology_citation_cannot_launder_model_law(tmp_path, provenance):
    _, _, bundle = inputs()
    table = next(t for t in bundle.tables if NS + "Vessel" in t.class_iris)
    raw, _ = payload(bundle, table, tmp_path)
    evidence_id = next(s["id"] for s in bundle.ontology_evidence["statements"] if s["predicate"] == str(RDFS.comment))
    decision = SemanticDecision("Vessel.Code", "independent", "A plausible assumption, not an ontology law.",
        "sample_categorical", parameters={"values": ["A", "B"], "weights": [1, 1]},
        evidence_ids=[evidence_id], provenance_class=provenance)
    with pytest.raises(SemanticError, match="machine-enforced"):
        compile_semantic(raw, SemanticPlan([decision]), "offline-fixture")


def plan_population(bundle, tmp_path, row_count=12, seed=42, chunk_size=3):
    registry = Registry()
    install_builtins(registry)
    results = []
    for tid in table_order(bundle):
        table = next(t for t in bundle.tables if t.id == tid)
        planner = Planner(registry, None, tmp_path / "planning", planning_mode="semantic")
        raw = planner._payload(bundle, table)
        decisions = []
        for col in table.columns:
            if col.primary_key or col.foreign_table or col.entity_path or raw["expected_contract_ids"][col.id] in {d["id"] for d in raw["fixed_definitions"]}:
                continue
            decisions.append(SemanticDecision(table.name + "." + col.name, "independent",
                "Offline synthetic vocabulary for checking engine isolation; not domain inference.",
                "sample_categorical", parameters={"values": ["A", "B", "C", "D"], "weights": [1, 2, 3, 4]},
                uncertainty="Uncalibrated fixture", alternatives=["A different vocabulary"], missing_evidence=["Observed frequencies"]))
        planner.provider = FakeAdapter([SemanticPlan(decisions)])
        result = planner.plan(bundle, tid)
        assert result.validation.executable, asdict(result.validation)
        results.append(result)
    report = populate(bundle, results, registry, tmp_path / "population", row_count=row_count, seed=seed, chunk_size=chunk_size)
    truth = json.loads((tmp_path / "population/private/ground_truth.json").read_text())
    rows = json.loads((tmp_path / "population/rows.json").read_text())
    return results, report, truth, rows


def test_same_property_is_independent_and_correspondence_is_not_join_label(tmp_path):
    _, _, bundle = inputs()
    results, report, truth, rows = plan_population(bundle, tmp_path)
    bindings = {b.column_id: b for r in results for b in r.proposal.bindings}
    sources = reference_sources(bundle, bindings)
    shared = [c for t in bundle.tables for c in t.columns if c.property_iri == NS + "category"]
    assert len({bindings[c.id].contract.id for c in shared}) == 1  # one reusable law
    assert all(c.id not in sources for c in shared)  # two distinct entity value streams
    assert [r["Category"] for r in rows["Vessel"]] != [r["Category"] for r in rows["Hafen"]]
    assert all(p["kind"] in ("pkfk", "shared_entity_key") for p in truth["pairs"])
    assert {c["kind"] for c in truth["semantic_correspondences"]} >= {"same_property_iri", "asserted_equivalent_property"}
    assert all(p["certification"]["entity_lineage_checked"] for p in truth["pairs"])
    assert report["total_rows"] == 24


def test_only_explicit_role_specific_inheritance_copies_values(tmp_path):
    graph, schema, _ = inputs()
    schema["Vessel"].columns.append(Column("Origin Region", NS + "region", "xsd:string", source_concept=NS + "Port"))
    ambiguous = adapt_schema(schema, graph)
    assert any("explicit mapping" in d for d in ambiguous.unresolved)
    bundle = adapt_schema(schema, graph, mappings={("Vessel", "Origin Region"): ColumnMapping(NS + "Port", [NS + "origin"])})
    assert not bundle.unresolved
    results, _, truth, rows = plan_population(bundle, tmp_path)
    port = next(t for t in bundle.tables if NS + "Port" in t.class_iris)
    vessel = next(t for t in bundle.tables if NS + "Vessel" in t.class_iris)
    origin = next(c for c in vessel.columns if c.property_iri == NS + "origin")
    parents = {r["ID"]: r["Region"] for r in rows[port.name]}
    assert all(r["Origin Region"] == parents[r[origin.name]] for r in rows[vessel.name])
    assert any(p["source"]["column_names"] == ["Origin Region"] and p["row_relationship"] == "declared_entity_reference" for p in truth["pairs"])
    # The same input replays at different batch sizes; seed/row-count may vary.
    _, _, again, again_rows = plan_population(deepcopy(bundle), tmp_path / "again", chunk_size=1)
    assert rows == again_rows and truth["pairs"] == again["pairs"]
    _, small, _, _ = plan_population(deepcopy(bundle), tmp_path / "different", row_count=5, seed=99)
    assert small["total_rows"] == 10


def test_uncertain_inherit_cannot_invent_an_entity_path(tmp_path):
    _, _, bundle = inputs()
    table = next(t for t in bundle.tables if NS + "Vessel" in t.class_iris)
    raw, _ = payload(bundle, table, tmp_path)
    decision = SemanticDecision("Vessel.Category", "inherit", "Merely a proposed same-name copy.", uncertainty="No entity identity proof")
    with pytest.raises(SemanticError):
        compile_semantic(raw, SemanticPlan([decision]), "offline-fixture")


def test_readable_evidence_export_includes_exact_planner_contexts(tmp_path):
    from scripts.export_ontology_evidence import export
    source = tmp_path / "source.ttl"
    source.write_text(SOURCE, encoding="utf-8")
    out = tmp_path / "audit"
    report = export(source, out)
    assert report["status"] == "ready_for_semantic_planning" and report["model_calls"] == 0
    contexts = json.loads((out / "planner_contexts.json").read_text())
    assert len(contexts) == 2 and all(c["ontology_evidence"]["truncated"] is False for c in contexts.values())
    assert (out / "REPORT.html").exists()
    with pytest.raises(ValueError, match="fresh"):
        export(source, out)


def test_second_unseen_ontology_is_preserved_but_not_misreported_as_executable(tmp_path):
    from scripts.export_ontology_evidence import export
    source = Path(__file__).resolve().parents[1] / "examples/generalization/archive_evidence_limits.ttl"
    report = export(source, tmp_path / "blocked")
    assert report["status"] == "blocked"
    assert report["coverage"]["lost_assertions"] == 0
    assert any("hasKey" in d for d in report["coverage"]["blocking_diagnostics"])


def test_ollama_refuses_oversized_evidence_before_server_can_clip_it(tmp_path):
    from contracts.llm import ContextBudgetError
    from contracts.providers.ollama import OllamaAdapter
    class NoRequest(OllamaAdapter):
        def api(self, *args):
            pytest.fail("Oversized evidence must not be sent")
    provider = NoRequest(num_ctx=512, max_tokens=32, trace_dir=tmp_path)
    with pytest.raises(ContextBudgetError):
        provider._chat("Evidence only", {"ontology_evidence": {"statements": ["x" * 1000]}}, {})
    record = json.loads(next(tmp_path.glob("*-context-budget.json")).read_text())
    assert record["truncation_permitted"] is False and record["tokenizer_exact"] is False


def test_model_uncertainty_survives_compilation_and_population(tmp_path):
    _, _, bundle = inputs()
    results, *_ = plan_population(bundle, tmp_path, row_count=2)
    decisions = [d for r in results for d in r.proposal.planning["semantic_plan"]["decisions"]]
    assert decisions and all(d["provenance_class"] == "model_hypothesis" for d in decisions)
    assert all(d["uncertainty"] and d["alternatives"] and d["missing_evidence"] for d in decisions)


def test_optional_prior_is_exposed_as_optional_with_original_rationale(tmp_path):
    _, _, bundle = inputs()
    table = next(t for t in bundle.tables if NS + "Vessel" in t.class_iris)
    raw, _ = payload(bundle, table, tmp_path)
    col = next(c for c in table.columns if c.property_iri == NS + "category")
    raw["hard_requirements"] = [{"id": "optional_vocabulary", "kind": "independent", "column_id": col.id,
        "parameters": {}, "hard": False, "evidence": {"origin": "schema_explicit", "source": "reviewed-test-input",
        "rationale": "Optional synthetic prior, not a source-mandated law."}}]
    context = semantic_context(raw)
    optional = next(e for e in context["evidence"] if e.get("requirement_id") == "optional_vocabulary")
    assert optional["hard"] is False and optional["machine_enforced"] is False
    assert optional["evidence"]["rationale"].startswith("Optional synthetic prior")
    assert context["requirements"][0]["hard"] is False


def test_unresolved_import_failure_still_publishes_evidence_not_rows(tmp_path, monkeypatch):
    from scripts import run_pipeline
    source = tmp_path / "missing_import.ttl"
    source.write_text(SOURCE + ':Ontology owl:imports <urn:not-installed> .', encoding="utf-8")
    out = tmp_path / "failure"
    monkeypatch.setattr("sys.argv", ["run_pipeline", "--ontology", str(source), "--out", str(out)])
    assert run_pipeline.main() == 1
    evidence = json.loads((out / "ontology_evidence.json").read_text())
    assert evidence["coverage"]["source_graph_complete"] is False
    assert evidence["coverage"]["lost_assertions"] == 0
    assert (out / "input_blocked.json").exists() and not (out / "population").exists()


def test_legacy_input_and_schema_decode_without_new_evidence_fields():
    _, schema, bundle = inputs()
    raw = asdict(bundle)
    raw.pop("ontology_evidence")
    assert decode(InputBundle, raw).ontology_evidence is None
    old = schema.to_dict()
    old.pop("mapping_policy")
    assert SchemaSet.from_dict(old).mapping_policy == {}


def test_integer_enumeration_and_int_datatype_limits_are_not_lost():
    _, _, bundle = inputs(SOURCE + ''':rank a owl:DatatypeProperty ; rdfs:domain :Vessel ;
        rdfs:range [ a rdfs:Datatype ; owl:oneOf (1 3 5) ] .
        :draft a owl:DatatypeProperty ; rdfs:domain :Vessel ; rdfs:range xsd:int .''')
    columns = {c.property_iri: c for t in bundle.tables for c in t.columns}
    assert columns[NS + "rank"].dtype == "integer"
    assert next(f.value for f in columns[NS + "rank"].facts if f.predicate == "enum") == [1, 3, 5]
    assert {f.predicate: f.value for f in columns[NS + "draft"].facts if f.predicate in ("min", "max")} == {
        "min": -2147483648, "max": 2147483647}
    assert not bundle.unresolved


def test_merging_different_entity_usages_cannot_silently_collapse_same_property():
    text = '''@prefix : <urn:merged-context:> .
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        :Holder a owl:Class . :Label a owl:Class .
        :category a owl:DatatypeProperty ; rdfs:domain [owl:unionOf (:Holder :Label)] ; rdfs:range xsd:string .
        :code a owl:DatatypeProperty ; rdfs:domain :Holder ; rdfs:range xsd:string .
        :hasLabel a owl:ObjectProperty, owl:FunctionalProperty ; rdfs:domain :Holder ; rdfs:range :Label .'''
    graph, schema, bundle = inputs(text)
    assert len(schema.tables) == 1
    assert any("ambiguous merged property context" in issue for issue in bundle.unresolved)
    assert len(bundle.ontology_evidence["statements"]) == len(graph)
    assert bundle.ontology_evidence["coverage"]["blocking_diagnostics"] == bundle.unresolved
