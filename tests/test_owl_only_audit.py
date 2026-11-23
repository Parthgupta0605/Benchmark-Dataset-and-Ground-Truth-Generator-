"""Independent OWL-only boundary and visible-join oracles; no model/API calls."""
from copy import deepcopy
import csv
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path

import pytest
from rdflib import Graph, OWL, RDF, RDFS, URIRef

from contracts import FakeAdapter, Planner
from contracts.demo import reviewed_profile
from contracts.models import (AttributeContract, Binding, ContractRef, Dependency, Evidence, GenerationPolicy,
    Fact, Identity, InputBundle, InputColumn, InputTable, OntologyContext, OccurrenceRepresentation, Parameter, Variation, to_json)
from contracts.population import populate
from contracts.registry import contract_id
from contracts.semantic import (CorrespondenceDecision, SemanticDecision, SemanticError,
    SemanticPlan, SourceRef, compile_semantic, semantic_context, semantic_schema, trusted_inventory)
from examples.contracts.population_scan import EV, NS, fixture
from tests.test_ontology_evidence import inputs, payload, SOURCE


def test_column_evidence_and_hierarchy_are_distinct_from_equivalence(tmp_path):
    graph, _, bundle = inputs(SOURCE + ':region rdfs:subPropertyOf :portCode .')
    graph.bind("mar", URIRef("urn:marine:"))
    from contracts import adapt_schema
    from ontology.parser import build_ontology
    from ontology.schema_builder import build_schemata
    bundle = adapt_schema(build_schemata(build_ontology(graph)), graph)
    evidence = bundle.ontology_evidence
    assert any(n["prefix"] == "mar" and n["used"] for n in evidence["namespaces"])
    relations = evidence["property_relations"]
    assert {r["kind"] for r in relations} == {"property_inclusion", "property_equivalence"}
    assert all(not r["executable_rule"] for r in relations)
    assert len(evidence["column_semantics"]) == sum(len(t.columns) for t in bundle.tables)
    for usage in evidence["column_semantics"]:
        assert usage["column_id"] and usage["class_iris"] and usage["mapping_id"]
    raw, _ = payload(bundle, bundle.tables[0], tmp_path)
    context = semantic_context(raw)
    assert context["ontology_evidence"]["column_semantics"] == evidence["column_semantics"]
    assert any("subPropertyOf" in line for line in bundle.unresolved)


def test_same_local_name_different_namespace_and_meaning_do_not_merge():
    text = SOURCE + '''<urn:billing:amount> a owl:DatatypeProperty ; rdfs:label "Amount" ;
        rdfs:comment "A fee" ; rdfs:domain :Vessel ; rdfs:range xsd:decimal .
        <urn:geometry:amount> a owl:DatatypeProperty ; rdfs:label "Amount" ;
        rdfs:comment "A volume" ; rdfs:domain :Vessel ; rdfs:range xsd:decimal .'''
    _, _, bundle = inputs(text)
    cols = [c for t in bundle.tables for c in t.columns if c.property_iri in ("urn:billing:amount", "urn:geometry:amount")]
    assert len(cols) == 2 and cols[0].identity != cols[1].identity and cols[0].id != cols[1].id
    assert not any(c.get("property_iris") == ["urn:billing:amount", "urn:geometry:amount"] for c in bundle.ontology_evidence["correspondences"])


def decisions_for(raw):
    return [SemanticDecision(raw["table"]["name"] + "." + c["name"], "independent",
        "Offline synthetic vocabulary, not a domain inference result.", "sample_categorical",
        parameters={"values": ["A", "B", "C"], "weights": [1, 2, 3]})
        for c in raw["table"]["columns"] if not c["primary_key"] and not c.get("foreign_table")]


def test_model_correspondence_is_retained_but_cannot_copy_or_certify(tmp_path):
    _, _, bundle = inputs()
    table = next(t for t in bundle.tables if t.name == "Vessel")
    raw, registry = payload(bundle, table, tmp_path)
    other = next(t for t in bundle.tables if t.id != table.id)
    candidate = CorrespondenceDecision("Vessel.Code", other.name + ".Code", "property_meaning",
        "Similar labels could describe different identifiers; investigate rather than equating entities.",
        confidence=.4, uncertainty="No record identity relation is established.")
    provider = FakeAdapter([SemanticPlan(decisions_for(raw), correspondences=[candidate])])
    result = Planner(registry, provider, tmp_path / "planner", planning_mode="semantic").plan(bundle, table.id)
    assert result.validation.executable, asdict(result.validation)
    saved = result.proposal.planning["correspondence_candidates"][0]
    assert saved["join_label"] == "unresolved" and saved["status"] == "candidate_not_an_executable_rule"
    assert not result.proposal.dependencies  # Independent laws did not become copying operations.
    assert result.proposal.planning["semantic_plan"]["correspondences"][0]["uncertainty"]
    schema = semantic_schema(raw)
    assert "Vessel.Code" in schema["properties"]["correspondences"]["items"]["properties"]["source"]["enum"]


@pytest.mark.parametrize("kind", ["entity_identity", "representation"])
def test_shared_property_cannot_prove_entity_or_representation_hypothesis(tmp_path, kind):
    _, _, bundle = inputs()
    table = next(t for t in bundle.tables if t.name == "Vessel")
    other = next(t for t in bundle.tables if t.id != table.id)
    raw, _ = payload(bundle, table, tmp_path)
    c = CorrespondenceDecision("Vessel.Category", other.name + ".Category", kind,
        "Shared vocabulary does not prove this stronger assertion.", provenance_class="ontology_asserted")
    with pytest.raises(SemanticError, match="does not prove"):
        compile_semantic(raw, SemanticPlan(decisions_for(raw), correspondences=[c]), "offline-test")


def test_owl_existence_is_recorded_as_scalar_generation_policy():
    _, _, bundle = inputs(SOURCE + ''':Vessel rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :vesselCode ; owl:minCardinality 1 ] .''')
    col = next(c for t in bundle.tables for c in t.columns if c.property_iri == "urn:marine:vesselCode")
    null = next(f for f in col.facts if f.predicate == "nullable")
    policy = next(f for f in col.facts if f.predicate == "owl_scalar_projection")
    assert null.value is False and null.evidence.origin == "schema_conversion"
    assert policy.value["not_a_direct_sql_axiom"] and policy.value["owl_open_world"]


def locations(*, row=False, collision=False, upper=False):
    bundle, results, registry = fixture()
    identity = Identity(NS + "Account", NS + "city")
    canonical = ["New Delhi", "Mumbai", "Kolkata"]
    rendered = [v.upper() for v in canonical] if upper else ["Delhi", "Bombay", "Calcutta"]
    if collision:
        rendered = ["Same City"] * 3
    d = AttributeContract(contract_id(identity), "1", identity, "string", "categorical", EV,
        ContractRef("sample_categorical", "1"), parameters={"values": Parameter(canonical, EV), "weights": Parameter([1, 2, 3], EV)},
        constraints={"nullable": Parameter(False, EV)}, generation=reviewed_profile("categorical", {"values": "values", "weights": "weights"},
            {"kind": "string"}, "Explicit finite synthetic city vocabulary for normalization mechanics only.", EV, capacity=3))
    registry.add_contract(d)
    ref = ContractRef(d.id, d.version)
    variants = [Variation("full", "identity", EV), Variation("alias", "mapping", EV,
        mapping={to_json(k): v for k, v in zip(canonical, rendered)})]
    for i, table in enumerate(bundle.tables):
        cid = "account.city" if i == 0 else "transaction.city"
        path = [] if i == 0 else [NS + "account"]
        table.columns.append(InputColumn(cid, "City", "string", identity, NS + "city", path))
        representation = OccurrenceRepresentation(variants if row and i else [variants[i]], "row" if row and i else "column")
        results[i].proposal.bindings.append(Binding(cid, ref, "base" if not i else "reference", path,
            "row_entity" if not i else "referenced_entity", identity.owner_iri, representation))
        results[i].proposal.reused.append(ref)
    results[1].proposal.dependencies.append(Dependency("city_lookup", "lookup", ["transaction.account", "account.city"],
        ["transaction.city"], EV, scope="entity", source_table="accounts"))
    return bundle, results, registry


def run(tmp_path, prepared=None, **kwargs):
    bundle, results, registry = prepared or fixture()
    report = populate(bundle, results, registry, tmp_path, row_counts={"Accounts": 12}, chunk_size=3, **kwargs)
    truth = json.loads((tmp_path / "private/ground_truth.json").read_text())
    pairs = {(p["source"]["column_ids"][0], p["target"]["column_ids"][0]): p for p in truth["pairs"]}
    return report, truth, pairs


def csv_rows(path, report, table):
    item = next(t for t in report["tables"] if t["table_id"] == table)
    with (path / item["path"]).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("seed", [11, 42])
def test_unit_predicate_matches_csv_oracle_and_separates_lineage(tmp_path, seed):
    report, truth, pairs = run(tmp_path, seed=seed,
        scenario={"variations": {"account.weight": "kilograms", "transaction.weight": "pounds"}})
    pair = pairs["transaction.weight", "account.weight"]
    pred = pair["predicate"]
    a, b = csv_rows(tmp_path, report, "transactions"), csv_rows(tmp_path, report, "accounts")
    f, o, tol = map(Fraction, (pred["factor"], pred["offset"], pred["absolute_tolerance_target_units"]))
    matched = [(s, t) for s in a for t in b if abs(Fraction(Decimal(s["Account Weight"])) * f + o - Fraction(Decimal(t["Weight"]))) <= tol]
    consistent = [(s, t) for s, t in matched if s["Account ID"] == t["Account ID"]]
    measured = pair["observations"]["declared_visible_predicate"]
    assert measured["status"] == "measured" and measured["multiset_join_rows"] == len(matched)
    assert measured["lineage_consistent_join_rows"] == len(consistent) == 32
    assert measured["non_lineage_value_matches"] == len(matched) - len(consistent)
    assert measured["missed_lineage_pairs"] == 0
    assert pair["materialized_label"] == "positive" and pair["certification"]["visible_predicate_checked"]
    assert truth["accepted_value_dependencies"]


@pytest.mark.parametrize("row,upper", [(False, False), (True, False), (False, True)])
def test_accepted_city_alias_or_case_predicate_checked_from_csv(tmp_path, row, upper):
    report, _, pairs = run(tmp_path, locations(row=row, upper=upper))
    pair = pairs["transaction.city", "account.city"]
    measured = pair["observations"]["declared_visible_predicate"]
    assert measured["status"] == "measured", measured
    aliases = {"Delhi": "New Delhi", "Bombay": "Mumbai", "Calcutta": "Kolkata"}
    normalize = (lambda x: x.casefold()) if upper else (lambda x: aliases.get(x, x))
    a, b = csv_rows(tmp_path, report, "transactions"), csv_rows(tmp_path, report, "accounts")
    matches = [(s, t) for s in a for t in b if normalize(s["City"]) == normalize(t["City"])]
    assert measured["multiset_join_rows"] == len(matches)
    assert measured["lineage_consistent_join_rows"] == sum(s["Account ID"] == t["Account ID"] for s, t in matches) == 32
    assert measured["non_lineage_value_matches"] > 0  # Shared city is not an identifying join.
    assert pair["identity_join_status"] == "value_overlap_with_identity_collisions"


def test_noninjective_alias_blocked_before_materialization(tmp_path):
    prepared = locations(collision=True)
    with pytest.raises(ValueError, match="Transformation collision"):
        run(tmp_path, prepared)
    assert not (tmp_path / "private/ground_truth.json").exists()
    from contracts.join_predicates import _normalizer
    bundle, results, registry = prepared
    binding = results[1].proposal.bindings[-1]
    with pytest.raises(ValueError, match="Ambiguous"):
        _normalizer({"scope": "column", "selected": "alias", "alternatives": [asdict(v) for v in binding.representation.allowed_variations]},
            registry.get(binding.contract), "string")


def test_unapproved_alias_does_not_appear_in_ground_truth(tmp_path):
    bundle, results, registry = locations()
    # A proposed meaning alignment is an unresolved candidate, not a rendering.
    results[1].proposal.bindings[-1].representation = None
    results[1].proposal.planning["correspondence_candidates"] = [{"source_column_id": "transaction.city",
        "target_column_id": "account.city", "kind": "representation", "rationale": "Possible alias policy",
        "provenance_class": "model_hypothesis", "join_label": "positive"}]
    _, truth, pairs = run(tmp_path, (bundle, results, registry))
    assert truth["model_correspondence_candidates"][0]["join_label"] == "unresolved"
    pair = pairs["transaction.city", "account.city"]
    assert pair["join_type"] == "exact"  # No mapping was silently invented.


def test_duplicate_import_aliases_at_file_budget_are_not_unresolved(tmp_path):
    from ontology.loader import load_with_imports
    root, child = tmp_path / "root.ttl", tmp_path / "child.ttl"
    root.write_text('@prefix owl: <http://www.w3.org/2002/07/owl#> . <urn:root> a owl:Ontology ; owl:imports <urn:a>, <urn:b> .')
    child.write_text('@prefix owl: <http://www.w3.org/2002/07/owl#> . <urn:a> a owl:Ontology . <urn:b> a owl:Ontology .')
    graph, report = load_with_imports(root, {"urn:a": str(child), "urn:b": str(child)}, max_files=2)
    assert len(report.files_loaded) == 2 and not report.parse_errors and not report.unresolved


@pytest.mark.parametrize("seed", [42, 99])
def test_case_variant_string_identifier_fk_honors_accepted_normalization(tmp_path, seed):
    baseline_report, _, _ = run(tmp_path / "baseline", seed=seed)
    parent_rows = csv_rows(tmp_path / "baseline", baseline_report, "accounts")
    mapping = {to_json(r["Account ID"]): r["Account ID"].upper() for r in parent_rows}
    bundle, results, registry = fixture()
    binding = next(b for b in results[1].proposal.bindings if b.column_id == "transaction.account")
    binding.representation = OccurrenceRepresentation([Variation("case_variant", "mapping", EV, mapping=mapping)])
    report, truth, pairs = run(tmp_path / "case", (bundle, results, registry), seed=seed)
    pair = pairs["transaction.account", "account.id"]
    measured = pair["observations"]["declared_visible_predicate"]
    source = csv_rows(tmp_path / "case", report, "transactions")
    target = csv_rows(tmp_path / "case", report, "accounts")
    actual = [(a, b) for a in source for b in target if a["Account ID"].casefold() == b["Account ID"].casefold()]
    assert measured["multiset_join_rows"] == len(actual) == 32
    assert measured["lineage_consistent_join_rows"] == 32 and not measured["non_lineage_value_matches"]
    assert pair["identity_join_status"] == "exact_lineage_match"
    fk = next(c for c in report["fk_checks"] if c["table"] == "Transactions")
    assert fk["check"] == "canonical_reference_and_accepted_normalization" and not fk["raw_sql_fk"]


def test_correspondence_survives_targeted_semantic_repair(tmp_path):
    _, _, bundle = inputs()
    table = next(t for t in bundle.tables if t.name == "Vessel")
    other = next(t for t in bundle.tables if t.id != table.id)
    raw, registry = payload(bundle, table, tmp_path)
    good = decisions_for(raw)
    broken = deepcopy(good)
    broken[0].parameters = {"values": ["A", "B"], "weights": [1]}
    c = CorrespondenceDecision(good[0].target, other.name + ".Category", "property_meaning", "An uncertain alignment; no copy rule.")
    provider = FakeAdapter([SemanticPlan(broken, correspondences=[c]), SemanticPlan([good[0]])])
    result = Planner(registry, provider, tmp_path / "repair", GenerationPolicy(repair_budget=1), planning_mode="semantic").plan(bundle, table.id)
    assert result.validation.executable, asdict(result.validation)
    assert len(provider.requests) == 2 and result.proposal.planning["correspondence_candidates"]


def test_source_backed_operation_uses_actual_law_not_first_bound_citation(tmp_path):
    owner = "urn:chronology:Record"
    a = InputColumn("opened", "Opened", "date", Identity(owner, "urn:opened"))
    b = InputColumn("closed", "Closed", "date", Identity(owner, "urn:closed"),
        facts=[Fact("min", "2024-01-01", Evidence("ontology_explicit", "explicit-date-bound"))])
    bundle = InputBundle(OntologyContext("offline-trusted-law", "a" * 64), [InputTable("r", "Records", [owner], [a, b])])
    raw, _ = payload(bundle, bundle.tables[0], tmp_path)
    raw["hard_requirements"] = [{"id": "after_opening", "kind": "date_after", "column_id": "closed",
        "parameters": {"source_column": "opened", "path": []}, "hard": True,
        "evidence": {"origin": "schema_explicit", "source": "reviewed-chronology-law", "rationale": "Explicit benchmark requirement"}}]
    inventory = trusted_inventory(raw)
    bound = next(e for e, f in inventory["evidence"].items() if f["predicate"] == "min")
    law = inventory["requirements"][0]["evidence_id"]
    decisions = [SemanticDecision("Records.Opened", "independent", "Synthetic bounded opening dates.", "sample_date",
        parameters={"start": "2024-01-01", "end": "2024-01-10"}),
        SemanticDecision("Records.Closed", "dependent_date", "Explicit chronology with a synthetic lag/window.",
            parameters={"start": "2024-01-01", "end": "2024-02-01", "min_days": 0},
            sources=[SourceRef("Records.Opened")], evidence_ids=[bound, law], provenance_class="source_fact")]
    proposal, _ = compile_semantic(raw, SemanticPlan(decisions), "offline-fixture")
    operation = next(o for o in proposal.dependencies if "closed" in o.outputs)
    assert operation.evidence.source == "reviewed-chronology-law"


def test_unstated_different_property_unit_alignment_stays_a_hypothesis(tmp_path):
    text = SOURCE + ''':massReading a owl:DatatypeProperty ; rdfs:domain :Vessel ; rdfs:range xsd:decimal ;
        rdfs:label "Measured mass in kilograms" ; rdfs:comment "Mass of a loaded vessel" .
        :recordedQuantity a owl:DatatypeProperty ; rdfs:domain :Port ; rdfs:range xsd:decimal ;
        rdfs:label "Measured mass in grams" ; rdfs:comment "Mass recorded at a port visit" .'''
    _, _, bundle = inputs(text)
    ids = {c.property_iri: c for t in bundle.tables for c in t.columns}
    assert ids["urn:marine:massReading"].identity != ids["urn:marine:recordedQuantity"].identity
    evidence = bundle.ontology_evidence
    assert not any(s["predicate"] == str(OWL.equivalentProperty) and
        s["subject"]["value"] in ("urn:marine:massReading", "urn:marine:recordedQuantity") for s in evidence["statements"])
    usage = next(c for c in evidence["column_semantics"] if c["property_iri"] == "urn:marine:massReading")
    assert any("kilograms" in a["term"]["value"] for a in usage["annotations"])
    assert usage["join_identity"] == "not_inferred_from_property_meaning"
    table = next(t for t in bundle.tables if t.name == "Vessel")
    raw, _ = payload(bundle, table, tmp_path)
    context = semantic_context(raw)
    assert not raw.get("hard_requirements")  # No private expected conversion law supplied.
    assert any("Measured mass in grams" in s["ntriples"] for s in context["ontology_evidence"]["statements"])


def test_asserted_shared_property_requires_real_source_evidence(tmp_path):
    _, _, bundle = inputs()
    table = next(t for t in bundle.tables if t.name == "Vessel")
    other = next(t for t in bundle.tables if t.id != table.id)
    raw, _ = payload(bundle, table, tmp_path)
    c = CorrespondenceDecision("Vessel.Category", other.name + ".Category", "property_meaning",
        "Both column contexts use the declared property; values are independent entities.", provenance_class="ontology_asserted")
    with pytest.raises(SemanticError, match="does not prove"):
        compile_semantic(raw, SemanticPlan(decisions_for(raw), correspondences=[c]), "offline-test")
    c.evidence_ids = [s["id"] for s in bundle.ontology_evidence["statements"] if s["subject"]["value"] == "urn:marine:category" and s["predicate"] == str(RDF.type)]
    proposal, _ = compile_semantic(raw, SemanticPlan(decisions_for(raw), correspondences=[c]), "offline-test")
    assert proposal.planning["correspondence_candidates"][0]["join_label"] == "unresolved"


def test_effective_constraint_intersection_does_not_claim_last_axiom_asserts_it():
    text = SOURCE + ''':capacity a owl:DatatypeProperty ; rdfs:domain :Vessel ;
        rdfs:range [owl:onDatatype xsd:integer ; owl:withRestrictions ([xsd:minInclusive 20])],
                   [owl:onDatatype xsd:integer ; owl:withRestrictions ([xsd:minInclusive 10])] .'''
    _, _, bundle = inputs(text)
    col = next(c for t in bundle.tables for c in t.columns if c.property_iri == "urn:marine:capacity")
    minimum = next(f for f in col.facts if f.predicate == "min")
    assert minimum.value == 20 and minimum.evidence.origin == "schema_conversion"
    assert " & " in minimum.evidence.source and "intersection" in minimum.evidence.rationale
