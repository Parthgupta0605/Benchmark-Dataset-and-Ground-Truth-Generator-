"""Enrich SchemaSet without changing ontology-to-schema behavior."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rdflib import BNode, Graph, OWL, RDF, RDFS, SKOS, URIRef
from rdflib.compare import to_canonical_graph

from core.model import SchemaSet
from ontology.loader import LoadReport, load_with_imports
from .models import (Evidence, Fact, Identity, InputBundle, InputColumn, InputTable,
                     OntologyContext, Parameter, Relationship)


def stable_id(prefix, value):
    return prefix + hashlib.sha256(value.encode()).hexdigest()[:24]


@dataclass
class ColumnMapping:
    """Explicit upstream mappings, keyed by (table name, column name)."""
    owner_iri: str
    relationship_path: list[str] = field(default_factory=list)
    context: dict[str, str] = field(default_factory=dict)


def _facts(graph, iri):
    """Preserve statements and reachable OWL expressions, including facets/lists.

    Blank nodes use canonical IDs. No OWL statement is converted to a SQL rule.
    """
    pending, seen, facts = [URIRef(iri)], set(), []
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        for predicate, obj in sorted(graph.predicate_objects(node), key=lambda pair: (str(pair[0]), str(pair[1]))):
            source = f"{node.n3()} {predicate.n3()} {obj.n3()}"
            facts.append(Fact(str(predicate), {"subject": str(node), "object": str(obj),
                         "kind": "expression" if isinstance(obj, BNode) else "iri" if isinstance(obj, URIRef) else "literal",
                         "datatype": str(obj.datatype) if getattr(obj, "datatype", None) else None,
                         "language": getattr(obj, "language", None)},
                         Evidence("ontology_explicit", source)))
            if isinstance(obj, BNode):
                pending.append(obj)
    return facts


def _inheritance_path(graph, child, ancestor):
    frontier, seen = [(child, [])], set()
    while frontier:
        node, path = frontier.pop(0)
        if node == ancestor:
            return path
        if node in seen:
            continue
        seen.add(node)
        frontier.extend((str(p), path + ["rdfs:subClassOf"]) for p in graph.objects(URIRef(node), RDFS.subClassOf)
                        if isinstance(p, URIRef))
    return None


def _stated_owners(graph, property_iri):
    prop = URIRef(property_iri)
    owners = {str(c) for c in graph.objects(prop, RDFS.domain) if isinstance(c, URIRef)}
    for restriction in graph.subjects(OWL.onProperty, prop):
        owners.update(str(c) for c in graph.subjects(RDFS.subClassOf, restriction) if isinstance(c, URIRef))
    return owners


def _shared_domain(graph, property_iri, schema):
    """Share explicit union-domain attributes, preserving class-specific meaning.

    Multiple separate rdfs:domain statements mean intersection, not union. Local
    restrictions, incompatible physical types, and explicit mappings keep their
    owner/context-specific identities. Headers never participate in identity.
    """
    prop = URIRef(property_iri)
    domains = list(graph.objects(prop, RDFS.domain))
    if len(domains) != 1 or not isinstance(domains[0], BNode):
        return None
    collections = list(graph.objects(domains[0], OWL.unionOf))
    if len(collections) != 1:
        return None
    members = list(graph.items(collections[0]))
    if len(members) < 2 or any(not isinstance(member, URIRef) for member in members):
        return None
    if any(graph.subjects(OWL.onProperty, prop)):
        return None
    types = {c.dtype for table in schema.tables.values() for c in table.columns
             if c.semantic_type == property_iri and not c.foreign_key}
    if len(types) != 1:
        return None
    return sorted(set(map(str, members)))


def adapt_schema(schema: SchemaSet, ontology: str | Path | Graph,
                 catalog: dict[str, str] | None = None,
                 mappings: dict[tuple[str, str], ColumnMapping] | None = None,
                 format: str | None = None, *, load_report=None, source_name=None) -> InputBundle:
    mappings = mappings or {}
    if isinstance(ontology, Graph):
        graph, report, source = ontology, load_report or LoadReport(), source_name or "in-memory graph"
    else:
        graph, report = load_with_imports(ontology, catalog, format=format)
        source = str(ontology)
    source_namespaces = sorted((str(prefix), str(namespace)) for prefix, namespace in graph.namespaces())
    graph = to_canonical_graph(graph)
    triples = "\n".join(sorted(f"{s.n3()} {p.n3()} {o.n3()}" for s, p, o in graph))
    context = OntologyContext(source, hashlib.sha256(triples.encode()).hexdigest(),
        sorted(str(s) for s in graph.subjects(RDF.type, OWL.Ontology)),
        sorted(str(o) for o in graph.objects(None, OWL.versionIRI)),
        sorted(report.unresolved), report.parse_errors)
    declared = {str(s).rstrip("/") for s in graph.subjects(RDF.type, OWL.Ontology)}
    for imported in graph.objects(None, OWL.imports):
        iri = str(imported).rstrip("/")
        resolved_file = report.resolved.get(iri)
        if iri not in declared and (resolved_file is None or resolved_file not in report.files_loaded):
            context.unresolved_imports.append(iri)
    context.unresolved_imports = sorted(set(context.unresolved_imports))
    context.versions = sorted(set(context.versions) | {str(o) for o in graph.objects(None, OWL.versionInfo)})
    relevant = {iri for t in schema.tables.values() for iri in t.source_concepts}
    relevant.update(c.semantic_type for t in schema.tables.values() for c in t.columns
                    if c.semantic_type and not c.is_primary_key)
    context.missing_definitions = sorted(iri for iri in relevant
        if not any(graph.objects(URIRef(iri), RDFS.comment)) and not any(graph.objects(URIRef(iri), SKOS.definition)))
    unresolved = list(getattr(schema, "unsupported_relationships", []))
    from ontology.relational_rules import scalar_keys, scalar_references, rdf_list
    key_policies, reference_policies = scalar_keys(graph), scalar_references(graph)
    applied_keys, applied_reference_roles = set(), set()
    table_ids, column_ids = {}, {}
    for t in schema.tables.values():
        if not t.source_concepts:
            unresolved.append(f"{t.name}: no class provenance; supply a faithful normalized bundle")
        table_ids[t.name] = stable_id("table_", t.source_concepts[0] if t.source_concepts else "unknown:" + t.name)
    for t in schema.tables.values():
        for c in t.columns:
            parent = schema.tables.get(c.foreign_key.table) if c.foreign_key else None
            endpoint = (table_ids.get(c.foreign_key.table), parent.primary_key.semantic_type if parent and parent.primary_key else None) if c.foreign_key else None
            token = f"{table_ids[t.name]}|{c.semantic_type}|{c.source_concept}|{endpoint}"
            # Duplicate semantic fields cannot be distinguished without an upstream identifier.
            if any(v == stable_id("column_", token) for v in column_ids.values()):
                unresolved.append(f"{t.name}.{c.name}: ambiguous stable column identity")
                token += "|" + c.name
            column_ids[t.name, c.name] = stable_id("column_", token)
    relationships = []
    for prop in sorted(set(graph.subjects(RDF.type, OWL.ObjectProperty)), key=str):
        for domain in graph.objects(prop, RDFS.domain):
            for target in graph.objects(prop, RDFS.range):
                if isinstance(domain, URIRef) and isinstance(target, URIRef):
                    relationships.append(Relationship(str(prop), str(domain), str(target),
                        Evidence("ontology_explicit", f"{prop} domain/range")))
    for child, parent in graph.subject_objects(RDFS.subClassOf):
        if isinstance(child, URIRef) and isinstance(parent, URIRef):
            relationships.append(Relationship("rdfs:subClassOf", str(child), str(parent),
                Evidence("ontology_explicit", f"{child} subClassOf {parent}")))
    tables = []
    for t in schema.tables.values():
        columns = []
        primary_owner = t.source_concepts[0] if t.source_concepts else None
        for c in t.columns:
            owner, path, material = c.source_concept or primary_owner, [], {}
            facts = _facts(graph, c.semantic_type) if c.semantic_type else []
            mapping = mappings.get((t.name, c.name))
            inherited_path = None
            stated_owners = _stated_owners(graph, c.semantic_type) if c.semantic_type and not c.is_primary_key and not c.foreign_key else set()
            if len(stated_owners) == 1 and primary_owner:
                declared_owner = next(iter(stated_owners))
                inherited_path = _inheritance_path(graph, primary_owner, declared_owner)
            if mapping:
                owner, path, material = mapping.owner_iri, mapping.relationship_path, mapping.context
                facts.append(Fact("semantic_mapping", asdict(mapping),
                    Evidence("schema_explicit", column_ids[t.name, c.name] + "#mapping")))
            elif c.foreign_key:
                parent = schema.tables.get(c.foreign_key.table)
                owner = parent.source_concepts[0] if parent and parent.source_concepts else None
                references = [r for r in schema.references if r.child_table == t.name and r.child_column == c.name]
                relation = references[0].property_iri if len(references) == 1 else c.semantic_type
                path = [relation] if relation else []
                direction = "reverse" if any(r.iri == relation and r.domain_iri == owner and r.range_iri == primary_owner for r in relationships) else "forward"
                facts.append(Fact("relationship_traversal", {"property_iri": relation, "direction": direction,
                    "from_class": primary_owner, "to_class": owner}, Evidence("schema_conversion", column_ids[t.name, c.name])))
            elif inherited_path:
                owner, path = next(iter(stated_owners)), inherited_path
                facts.append(Fact("inherited_binding", {"owner": owner, "path": path},
                    Evidence("schema_conversion", column_ids[t.name, c.name], "Explicit subclass traversal; no OWL reasoner")))
            elif owner and owner != primary_owner:
                candidates = [r.iri for r in relationships
                              if r.domain_iri == primary_owner and r.range_iri == owner
                              and (URIRef(r.iri), RDF.type, OWL.FunctionalProperty) in graph]
                if len(set(candidates)) == 1:
                    path = sorted(set(candidates))
                else:
                    unresolved.append(f"{t.name}.{c.name}: flattened/inherited owner needs an explicit mapping")
            prop_iri = c.semantic_type
            if c.foreign_key:
                parent = schema.tables.get(c.foreign_key.table)
                if parent and c.foreign_key.column in parent.column_names:
                    prop_iri = parent.column(c.foreign_key.column).semantic_type
                else:
                    unresolved.append(f"{t.name}.{c.name}: missing relationship endpoint")
            identity = Identity(owner, prop_iri, material) if owner and prop_iri else None
            domain = _shared_domain(graph, prop_iri, schema) if identity and not mapping and not c.foreign_key and not c.is_primary_key else None
            if domain and owner in domain:
                domain_id = "urn:lakegen:shared-domain:" + hashlib.sha256("\n".join(domain).encode()).hexdigest()
                identity = Identity(domain_id, prop_iri, {"scope": "shared_property"})
                facts.append(Fact("shared_attribute_binding", {"property_iri": prop_iri, "domain_members": domain},
                    Evidence("schema_conversion", column_ids[t.name, c.name],
                             "Canonical identity for one compatible union-domain property; entity ownership remains in the binding")))
            if identity is None:
                unresolved.append(f"{t.name}.{c.name}: semantic identity unavailable")
            dtype = {"xsd:integer": "integer", "xsd:int": "integer", "xsd:decimal": "decimal",
                     "xsd:float": "number", "xsd:double": "number", "xsd:boolean": "boolean",
                     "xsd:date": "date", "xsd:dateTime": "datetime", "xsd:dateTimeStamp": "datetime", "xsd:string": "string"}.get(c.dtype)
            if dtype is None:
                dtype = "json"
                unresolved.append(f"{t.name}.{c.name}: unsupported physical type {c.dtype}")
            if c.is_primary_key:
                facts.append(Fact("primary_key", True, Evidence("schema_conversion", column_ids[t.name, c.name],
                                 "Synthesized ID/PK interpretation from SchemaSet")))
            if c.foreign_key:
                facts.append(Fact("foreign_key", c.foreign_key.__dict__, Evidence("schema_conversion", column_ids[t.name, c.name])))
                policy = next((p for p in reference_policies if p["property_iri"] == c.semantic_type
                    and p["domain_iri"] == primary_owner and p["range_iri"] == owner), None)
                if policy:
                    applied_reference_roles.update(policy["role_iris"])
                    facts.append(Fact("reference_cardinality", policy, Evidence("schema_conversion", c.semantic_type,
                        "One scalar FK represents the inverse role pair. Max-one follows supported OWL axioms; child witness materialization is explicit policy.")))
            if not c.is_primary_key and not c.foreign_key:
                from .owl_rules import value_facts
                explicit, unsupported = value_facts(graph, t.source_concepts, c.semantic_type, dtype)
                facts.extend(explicit)
                unresolved.extend(unsupported)
                for policy in key_policies:
                    if policy["class_iri"] != primary_owner or policy["property_iri"] != c.semantic_type:
                        continue
                    if dtype not in ("string", "integer", "decimal", "boolean", "date", "datetime") or path:
                        continue
                    applied_keys.add((primary_owner, c.semantic_type))
                    ev = Evidence("schema_conversion", primary_owner + " owl:hasKey " + c.semantic_type,
                        "Generate distinct nonnull scalar witnesses for distinct materialized named entities; stronger generation policy, not SQL semantics entailed by hasKey alone.")
                    facts.extend([Fact("unique", True, ev), Fact("nullable", False, ev), Fact("owl_key_projection", policy, ev)])
            columns.append(InputColumn(column_ids[t.name, c.name], c.name, dtype, identity,
                c.semantic_type, list(path), c.is_primary_key,
                table_ids.get(c.foreign_key.table) if c.foreign_key else None,
                column_ids.get((c.foreign_key.table, c.foreign_key.column)) if c.foreign_key else None, facts,
                semantic_owner_iri=owner))
        tables.append(InputTable(table_ids[t.name], t.name, list(t.source_concepts), columns,
            None, _facts(graph, primary_owner) if primary_owner else []))
    relevant = {URIRef(iri) for t in tables for iri in t.class_iris}
    relevant.update(URIRef(c.property_iri) for t in tables for c in t.columns if c.property_iri)
    # Preserve RDF as evidence, but never silently pretend these have executable semantics.
    def supported_inverse(a, b):
        # The existing converter collapses a named, functional/inverse pair to
        # one scalar FK. Verify that exact case rather than rejecting supported
        # inverses or assuming arbitrary inverse axioms have been implemented.
        if not all(isinstance(p, URIRef) and (p, RDF.type, OWL.ObjectProperty) in graph for p in (a, b)):
            return False
        functional = [(p, RDF.type, OWL.FunctionalProperty) in graph for p in (a, b)]
        if sum(functional) != 1:
            return False
        domains = [list(graph.objects(p, RDFS.domain)) for p in (a, b)]
        ranges = [list(graph.objects(p, RDFS.range)) for p in (a, b)]
        if any(len(v) != 1 or not isinstance(v[0], URIRef) for v in domains + ranges):
            return False
        if domains[0] != ranges[1] or domains[1] != ranges[0]:
            return False
        index = 0 if functional[0] else 1
        # Read actual semantic FK endpoints; display renames can leave the optional
        # human-facing Reference labels stale without changing the relationship.
        matches = [(t, schema.tables.get(c.foreign_key.table)) for t in schema.tables.values()
                   for c in t.columns if c.foreign_key and c.semantic_type in (str(a), str(b))]
        return (len(matches) == 1 and matches[0][1] is not None
                and str(domains[index][0]) in matches[0][0].source_concepts
                and str(ranges[index][0]) in matches[0][1].source_concepts)

    # Property equivalence is contextual evidence, never implicit row/value reuse.
    # Class equivalence and other topology-changing semantics still need reviewed
    # conversion rules. Retain their assertions even when execution is blocked.
    unsupported_predicates = (OWL.hasKey, OWL.propertyChainAxiom, OWL.equivalentClass,
                              OWL.disjointWith, OWL.inverseOf, RDFS.subPropertyOf)
    for predicate in unsupported_predicates:
        for subject, value in graph.subject_objects(predicate):
            if subject in relevant or value in relevant:
                if predicate == OWL.inverseOf and supported_inverse(subject, value):
                    continue
                if predicate == OWL.inverseOf and str(subject) in applied_reference_roles and str(value) in applied_reference_roles:
                    continue
                if predicate == OWL.hasKey:
                    try:
                        props = rdf_list(graph, value)
                    except ValueError:
                        props = []
                    if len(props) == 1 and (str(subject), str(props[0])) in applied_keys:
                        continue
                unresolved.append(f"Unsupported ontology feature: {subject} {predicate} {value}; reviewed conversion rule required")
    # Equivalent properties can be shown as correspondence between different
    # entity contexts, but same-subject scalar obligations cannot be ignored.
    # Keep execution blocked until a reviewed equivalence rule is available;
    # do not invent copying or weaken a constraint on an equivalent property.
    checked_equivalents = set()
    for a, b in graph.subject_objects(OWL.equivalentProperty):
        if a == b or a in checked_equivalents:
            continue
        component, pending = set(), [a, b]
        while pending:
            prop = pending.pop()
            if prop in component:
                continue
            component.add(prop)
            pending.extend(graph.objects(prop, OWL.equivalentProperty))
            pending.extend(graph.subjects(OWL.equivalentProperty, prop))
        checked_equivalents.update(component)
        if not component & relevant:
            continue
        uses = [(t, c) for t in tables for c in t.columns if c.property_iri and URIRef(c.property_iri) in component]
        if (any(not isinstance(prop, URIRef) for prop in component) or
                any(ta.id == tb.id and ca.property_iri != cb.property_iri and
                    (ca.entity_path == cb.entity_path or (ca.foreign_table and cb.foreign_table))
                    for ta, ca in uses for tb, cb in uses) or
                any(any(graph.subjects(OWL.onProperty, prop)) or
                    any(isinstance(r, BNode) for r in graph.objects(prop, RDFS.range)) for prop in component) or
                len({tuple(sorted(str(r) for r in graph.objects(prop, RDFS.range))) for prop in component}) > 1):
            unresolved.append("Unsupported equivalent-property value/constraint obligation: " + ", ".join(sorted(map(str, component))) + "; reviewed conversion rule required")
    for feature in (OWL.TransitiveProperty, OWL.SymmetricProperty, OWL.InverseFunctionalProperty,
                    OWL.AsymmetricProperty, OWL.ReflexiveProperty, OWL.IrreflexiveProperty):
        for subject in graph.subjects(RDF.type, feature):
            if subject in relevant:
                if feature == OWL.InverseFunctionalProperty and str(subject) in applied_reference_roles:
                    continue
                unresolved.append(f"Unsupported ontology feature: {subject} rdf:type {feature}; reviewed conversion rule required")
    bundle = InputBundle(context, tables, relationships, sorted(set(unresolved)))
    from ontology.evidence import build_evidence
    bundle.ontology_evidence = build_evidence(graph, schema, bundle, report, namespaces=source_namespaces)
    return bundle
