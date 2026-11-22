"""Lossless RDF evidence and accountable relational mappings, without domain inference.

The resolved graph is the source of truth. Every asserted triple is retained,
including unrecognized vocabulary. Extraction is not a claim of OWL entailment
or executable support. No property correspondence here copies an entity value.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json

from rdflib import BNode, Literal, OWL, RDF, RDFS, URIRef
from rdflib.compare import to_canonical_graph


VERSION = "1"


def planner_view(evidence):
    """Lossless assertion projection; remove redundant encodings, never triples.

    Parsed RDF terms, load logs and coverage index lists remain in the artifact.
    N-Triples retains exact datatype/language/lexical identity in the prompt.
    """
    return {"format_version": evidence["format_version"], "graph_sha256": evidence["graph_sha256"],
        "artifact_sha256": hashlib.sha256(json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "scope": evidence["scope"], "truncated": False, "projection": "lossless_assertions_as_NTriples",
        "reasoning": evidence["reasoning"],
        "mapping_policy": evidence.get("mapping_policy", {}),
        "namespaces": [n for n in evidence.get("namespaces", []) if n["used"]],
        "column_semantics": evidence.get("column_semantics", []),
        "property_relations": evidence.get("property_relations", []),
        "source_documents": evidence["sources"].get("load_report", {}).get("documents", []),
        "statements": [{k: s[k] for k in ("id", "ntriples", "assertion", "interpretation")} for s in evidence["statements"]],
        "constructs": [{"construct": c["construct"], "assertions": len(c["evidence_ids"]), "interpretations": c["interpretations"]}
            for c in evidence["constructs"]],
        "mappings": [{k: v for k, v in m.items() if k not in ("source_constraints", "relationship_roles")}
            for m in evidence["mappings"]],
        "correspondences": evidence["correspondences"],
        "coverage": {k: v for k, v in evidence["coverage"].items() if k != "context_only_assertions"},
        "projection_note": "All source assertions retained. Parsed term objects, per-statement source attribution, detailed load logs and redundant indexes remain in the full hashed evidence artifact. Source constraints and relationship roles are also in schema-column facts."}


def _id(prefix, value):
    return prefix + hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]


def _term(term):
    value = {"kind": "blank_node" if isinstance(term, BNode) else "iri" if isinstance(term, URIRef) else "literal",
             "value": str(term)}
    if isinstance(term, Literal):
        value.update(datatype=str(term.datatype) if term.datatype else None, language=term.language)
    return value


def _support(predicate, obj):
    """Conservative interpretation status, separate from preservation coverage."""
    unsupported = {OWL.hasKey, OWL.propertyChainAxiom, OWL.equivalentClass, OWL.disjointWith,
        OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.qualifiedCardinality,
        OWL.onClass, OWL.onDataRange}
    characteristics = {OWL.TransitiveProperty, OWL.SymmetricProperty, OWL.InverseFunctionalProperty,
                       OWL.AsymmetricProperty, OWL.ReflexiveProperty, OWL.IrreflexiveProperty}
    if predicate in unsupported or (predicate == RDF.type and obj in characteristics):
        return "preserved_not_executable"
    if predicate in {OWL.equivalentProperty, OWL.sameAs, OWL.differentFrom, RDFS.subPropertyOf}:
        return "context_only_no_value_or_identity_propagation"
    if predicate in {RDFS.domain, RDFS.range, RDFS.subClassOf, OWL.inverseOf}:
        return "structural_mapping_requires_audited_policy"
    if str(predicate).startswith(str(OWL)) and predicate not in {OWL.imports, OWL.versionIRI, OWL.versionInfo,
            OWL.deprecated, OWL.unionOf, OWL.intersectionOf, OWL.oneOf, OWL.onProperty, OWL.onDatatype,
            OWL.withRestrictions, OWL.allValuesFrom, OWL.someValuesFrom, OWL.hasValue,
            OWL.minCardinality, OWL.maxCardinality, OWL.cardinality}:
        return "preserved_not_executable"
    return "preserved_context_or_scoped_constraint"


def build_evidence(graph, schema, bundle, load_report=None, *, namespaces=None):
    graph = to_canonical_graph(graph)
    statements, by_term, nodes = [], defaultdict(list), {}
    key_scopes = {(f.value["class_iri"], f.value["property_iri"]) for t in bundle.tables for c in t.columns
        for f in c.facts if f.predicate == "owl_key_projection"}
    reference_roles = {iri for t in bundle.tables for c in t.columns for f in c.facts
        if f.predicate == "reference_cardinality" for iri in f.value["role_iris"]}
    for s, p, o in sorted(graph, key=lambda t: tuple(n.n3() for n in t)):
        triple = f"{s.n3()} {p.n3()} {o.n3()} ."
        record = {"id": _id("axiom_", triple), "subject": _term(s), "predicate": str(p), "object": _term(o),
            "ntriples": triple, "assertion": "asserted", "interpretation": _support(p, o)}
        if p == OWL.hasKey:
            from .relational_rules import rdf_list
            try:
                key_props = rdf_list(graph, o)
            except ValueError:
                key_props = []
            if len(key_props) == 1 and (str(s), str(key_props[0])) in key_scopes:
                record["interpretation"] = "supported_scalar_key_witness_policy"
        if ((p == OWL.inverseOf and str(s) in reference_roles and str(o) in reference_roles) or
                (p == RDF.type and o == OWL.InverseFunctionalProperty and str(s) in reference_roles)):
            record["interpretation"] = "supported_local_reference_projection"
        documents = getattr(load_report, "_assertion_documents", {}).get(triple[:-2])
        record["source_documents"] = sorted(set(documents or getattr(load_report, "files_loaded", [])))
        record["source_attribution"] = "exact_document" if documents else "resolved_graph_union"
        statements.append(record)
        for node in (s, o):
            nodes[str(node)] = node
            by_term[str(node)].append(record["id"])
    # Include restrictions, lists, facets and incoming assertions for every term.
    def evidence_ids(terms):
        seen, pending, result = set(), list(terms), set()
        while pending:
            term = pending.pop()
            if term in seen:
                continue
            seen.add(term)
            result.update(by_term.get(term, []))
            for p, obj in graph.predicate_objects(nodes.get(term, URIRef(term))):
                if isinstance(obj, BNode):
                    pending.append(str(obj))
        return sorted(result)

    mappings = []
    for table in bundle.tables:
        mappings.append({"id": _id("mapping_", table.id), "kind": "table", "target_id": table.id,
            "source_iris": table.class_iris, "evidence_ids": evidence_ids(table.class_iris),
            "decision": "relational_class_materialization", "origin": "schema_conversion",
            "not_entailed": "Table membership/layout is a relational projection, not OWL class equivalence."})
        for column in table.columns:
            terms = sorted(set(table.class_iris + ([column.property_iri] if column.property_iri else [])))
            fk = column.foreign_table
            kind = "foreign_key" if fk else "synthetic_primary_key" if column.primary_key else "attribute"
            mapping = {"id": _id("mapping_", column.id), "kind": kind, "target_id": column.id,
                "table_id": table.id, "source_iris": terms, "property_iri": column.property_iri,
                "entity_owner_iri": column.semantic_owner_iri, "canonical_identity": asdict(column.identity) if column.identity else None,
                "entity_path": column.entity_path, "evidence_ids": evidence_ids(terms),
                "physical_dtype": column.dtype, "origin": "schema_conversion",
                "source_constraints": [asdict(f) for f in column.facts if f.predicate in
                    {"min", "max", "enum", "nullable", "unique", "min_length", "max_length", "owl_key_projection", "reference_cardinality"}],
                "decision": "synthesized_integer_identifier" if column.primary_key and not fk else
                    "scalar_reference_mapping" if fk else "scalar_property_projection"}
            if fk:
                mapping.update(parent_table_id=fk, parent_column_id=column.foreign_column,
                    relationship_roles=[asdict(f) for f in column.facts if f.predicate == "relationship_traversal"],
                    assumption="Scalar FK, total participation and population coverage are relational policies; OWL domain/range alone do not entail them.")
            elif not column.primary_key:
                domains = list(graph.objects(URIRef(column.property_iri), RDFS.domain)) if column.property_iri else []
                mapping["domain_semantics"] = "intersection" if len(domains) > 1 else "single_expression" if domains else "not_declared"
                mapping["assumption"] = "Column context is a relational projection; property reuse never entails row-wise equality."
            mappings.append(mapping)

    constructs = defaultdict(list)
    for statement in statements:
        key = statement["predicate"]
        if key == str(RDF.type):
            key += " " + statement["object"]["value"]
        constructs[key].append(statement["id"])
    usage = defaultdict(list)
    for table in bundle.tables:
        for col in table.columns:
            if col.property_iri and not col.primary_key and not col.foreign_table:
                usage[col.property_iri].append({"table_id": table.id, "column_id": col.id,
                    "entity_owner_iri": col.semantic_owner_iri})
    correspondences = []
    for prop, uses in sorted(usage.items()):
        if len(uses) > 1:
            correspondences.append({"id": _id("correspondence_", [prop, uses]), "kind": "same_property_iri",
                "property_iris": [prop], "column_contexts": uses, "evidence_ids": evidence_ids([prop]),
                "row_identity": "not_implied", "value_equality": "not_implied", "join_label": "unresolved"})
    for predicate, kind in ((OWL.equivalentProperty, "asserted_equivalent_property"),
                            (OWL.sameAs, "asserted_individual_identity"), (OWL.differentFrom, "asserted_individual_difference")):
        for a, b in sorted(graph.subject_objects(predicate), key=lambda pair: tuple(map(str, pair))):
            triple = f"{a.n3()} {predicate.n3()} {b.n3()} ."
            correspondences.append({"id": _id("correspondence_", triple), "kind": kind,
                "term_iris": [str(a), str(b)], "evidence_ids": [_id("axiom_", triple)],
                "column_contexts": usage.get(str(a), []) + usage.get(str(b), []),
                "row_identity": "requires_individual_to_row_mapping" if predicate == OWL.sameAs else "not_implied",
                "value_equality": "not_implied", "join_label": "unresolved"})
    mapped = {e for m in mappings for e in m["evidence_ids"]}
    by_id = {s["id"]: s for s in statements}
    projected = {c.property_iri for t in bundle.tables for c in t.columns if c.property_iri}
    declared_properties = {str(s) for kind in (OWL.DatatypeProperty, OWL.ObjectProperty) for s in graph.subjects(RDF.type, kind)}
    undefined = {str(o) for pred in (RDFS.domain, RDFS.range, OWL.onProperty, OWL.onClass, OWL.onDataRange)
        for o in graph.objects(None, pred) if isinstance(o, URIRef) and not str(o).startswith((str(RDF), str(RDFS), str(OWL), "http://www.w3.org/2001/XMLSchema#"))
        and not any(graph.predicate_objects(o))}
    report = asdict(load_report) if load_report else {}
    property_relations = [{"kind": kind, "source_property_iri": str(a), "target_property_iri": str(b),
        "evidence_ids": [_id("axiom_", f"{a.n3()} {predicate.n3()} {b.n3()} .")],
        "value_equality": "not_implied_across_entities", "executable_rule": False}
        for predicate, kind in ((RDFS.subPropertyOf, "property_inclusion"), (OWL.equivalentProperty, "property_equivalence"))
        for a, b in sorted(graph.subject_objects(predicate), key=lambda pair: tuple(map(str, pair)))]
    column_semantics = []
    for table in bundle.tables:
        for c in table.columns:
            iri = URIRef(c.property_iri) if c.property_iri else None
            annotation_ids = [s["id"] for s in statements if s["subject"]["value"] == c.property_iri
                and s["object"]["kind"] == "literal"]
            column_semantics.append({"column_id": c.id, "table_id": table.id,
                "class_iris": table.class_iris, "entity_owner_iri": c.semantic_owner_iri,
                "property_iri": c.property_iri, "physical_dtype": c.dtype, "entity_path": c.entity_path,
                "structural_key": {"primary_key": c.primary_key, "foreign_table": c.foreign_table,
                    "foreign_column": c.foreign_column, "origin": "relational_mapping_not_OWL_unique_name_assumption"},
                "annotations": [{"predicate": by_id[id]["predicate"], "term": by_id[id]["object"], "evidence_id": id} for id in annotation_ids],
                "declared_domains": [_term(o) for o in sorted(graph.objects(iri, RDFS.domain), key=str)] if iri else [],
                "declared_ranges": [_term(o) for o in sorted(graph.objects(iri, RDFS.range), key=str)] if iri else [],
                "identifier_evidence": [s["id"] for s in statements if s["predicate"] == str(OWL.hasKey)
                    and s["subject"]["value"] in table.class_iris],
                "related_object_roles": [m["id"] for m in mappings if m.get("table_id") == table.id and m["kind"] == "foreign_key"],
                "property_relations": [r for r in property_relations if c.property_iri in (r["source_property_iri"], r["target_property_iri"])],
                "constraints": [asdict(f) for f in c.facts if f.predicate in {"min", "max", "enum", "nullable", "unique", "min_length", "max_length", "owl_scalar_projection", "owl_key_projection", "reference_cardinality"}],
                "evidence_ids": evidence_ids(table.class_iris + ([c.property_iri] if c.property_iri else [])),
                "mapping_id": _id("mapping_", c.id), "join_identity": "not_inferred_from_property_meaning"})
    used_iris = [str(n) for triple in graph for n in triple if isinstance(n, URIRef)]
    used_iris.extend(str(o.datatype) for o in graph.objects() if isinstance(o, Literal) and o.datatype)
    return {"format_version": VERSION, "graph_sha256": bundle.ontology.content_hash,
        "namespaces": [{"prefix": prefix, "iri": ns, "used": any(iri.startswith(ns) for iri in used_iris)} for prefix, ns in (namespaces or [])],
        "column_semantics": column_semantics, "property_relations": property_relations,
        "scope": "complete_resolved_graph", "truncated": False,
        "reasoning": {"mode": "asserted_only", "entailed_statements": [],
            "open_world": True, "unique_name_assumption": False,
            "note": "Mapping and correspondence metadata are not a full OWL reasoner."},
        "sources": {"root": bundle.ontology.source, "load_report": report,
            "statement_origin": "Exact documents for loaded named triples; blank-node/caller graph assertions attributed to resolved union."},
        "statements": statements, "constructs": [{"construct": k, "evidence_ids": v,
            "interpretations": sorted({by_id[id]["interpretation"] for id in v})}
            for k, v in sorted(constructs.items())],
        "mappings": mappings, "mapping_policy": schema.mapping_policy or {"builder": "caller_supplied_schema", "config": "not_available"},
        "correspondences": correspondences,
        "coverage": {"source_triples": len(graph), "preserved_assertions": len(statements),
            "source_graph_complete": not (bundle.ontology.unresolved_imports or bundle.ontology.parse_errors),
            "lost_assertions": 0, "preservation_complete": len(graph) == len(statements),
            "interpretation_counts": dict(sorted(Counter(s["interpretation"] for s in statements).items())),
            "mapping_referenced_assertions": len(mapped),
            "unprojected_property_iris": sorted(declared_properties - projected),
            "undefined_referenced_terms": sorted(undefined),
            "source_attribution_counts": dict(sorted(Counter(s["source_attribution"] for s in statements).items())),
            "context_only_assertions": sorted(s["id"] for s in statements if s["id"] not in mapped),
            "blocking_diagnostics": list(bundle.unresolved), "dropped_class_iris": schema.dropped_concepts,
            "certifies": "RDF preservation and mapping traceability, not complete executable OWL semantics"}}
