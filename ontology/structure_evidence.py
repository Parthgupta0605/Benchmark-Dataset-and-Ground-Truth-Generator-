"""Source class/role structure, separate from physical projection decisions.

This index is evidence for planning, not an OWL reasoner. In particular union
members are alternatives, multiple domains/ranges are conjunctions, and an
external IRI does not cause another ontology to be fetched or merged.
"""
from collections import defaultdict
import json

from rdflib import BNode, OWL, RDF, RDFS, URIRef

from .relational_rules import rdf_list


def class_expression(graph, node, seen=frozenset()):
    if isinstance(node, URIRef):
        return {"kind": "named_class", "iri": str(node)}
    if node in seen:
        return {"kind": "unsupported", "reason": "cyclic_class_expression"}
    if isinstance(node, BNode):
        operators = [(predicate, head) for predicate in (OWL.unionOf, OWL.intersectionOf)
                     for head in graph.objects(node, predicate)]
        if len(operators) == 1:
            predicate, head = operators[0]
            try:
                members = [class_expression(graph, member, seen | {node})
                           for member in rdf_list(graph, head)]
            except ValueError:
                return {"kind": "unsupported", "reason": "malformed_class_collection"}
            return {"kind": "union" if predicate == OWL.unionOf else "intersection",
                    "members": sorted(members, key=lambda value: json.dumps(value, sort_keys=True))}
    return {"kind": "unsupported", "reason": "requires_reviewed_class_expression",
            "source_term": node.n3()}


def endpoint_expression(graph, prop, predicate):
    expressions = [class_expression(graph, node) for node in graph.objects(prop, predicate)]
    expressions.sort(key=lambda value: json.dumps(value, sort_keys=True))
    if not expressions:
        return {"kind": "unspecified"}
    if len(expressions) == 1:
        return expressions[0]
    return {"kind": "intersection", "origin": "multiple_domain_or_range_assertions",
            "members": expressions}


def named_members(expression):
    if expression["kind"] == "named_class":
        return {expression["iri"]}
    return {iri for member in expression.get("members", []) for iri in named_members(member)}


def build_structure_evidence(graph, schema):
    classes = sorted({str(node) for kind in (OWL.Class, RDFS.Class)
                      for node in graph.subjects(RDF.type, kind) if isinstance(node, URIRef)})
    placements = defaultdict(list)
    for table in schema.tables.values():
        for iri in table.source_concepts:
            placements[iri].append(table.name)
    incoming, outgoing, literals = defaultdict(list), defaultdict(list), defaultdict(list)
    for prop in graph.subjects(RDF.type, OWL.DatatypeProperty):
        for iri in named_members(endpoint_expression(graph, prop, RDFS.domain)):
            literals[iri].append(str(prop))
    roles = []
    for prop in sorted(set(graph.subjects(RDF.type, OWL.ObjectProperty)), key=str):
        domain = endpoint_expression(graph, prop, RDFS.domain)
        target = endpoint_expression(graph, prop, RDFS.range)
        domain_iris, target_iris = named_members(domain), named_members(target)
        for iri in domain_iris:
            outgoing[iri].append(str(prop))
        for iri in target_iris:
            incoming[iri].append(str(prop))
        references = [reference for reference in schema.references if reference.property_iri == str(prop)]
        projections = [{"table": reference.child_table, "column": reference.child_column,
                        "target_table": reference.parent_table, "target_column": reference.parent_column}
                       for reference in references]
        roles.append({"property_iri": str(prop), "domain": domain, "range": target,
            "assertion_projections": [rule for rule in schema.mapping_policy.get("relational_projection", {}).get("assertion_tables", [])
                                      if rule["property_iri"] == str(prop)],
            "functional_asserted": (prop, RDF.type, OWL.FunctionalProperty) in graph,
            "inverse_property_iris": sorted({str(node) for node in graph.objects(prop, OWL.inverseOf)} |
                                            {str(node) for node in graph.subjects(OWL.inverseOf, prop)}),
            "self_type_possible": bool(domain_iris & target_iris),
            "referenced_only_class_iris": sorted((domain_iris | target_iris) - set(classes)),
            "endpoint_classes_without_table": sorted(iri for iri in domain_iris | target_iris if iri not in placements),
            "scalar_projections": projections,
            "projection_status": "physical_projection_present" if projections else "no_direct_scalar_projection",
            "semantics": "source_endpoint_constraints; union alternatives do not assert multiple edges",
            "execution_certified": False})
    decisions = []
    for iri in classes:
        parents = sorted(str(node) for node in graph.objects(URIRef(iri), RDFS.subClassOf)
                         if isinstance(node, URIRef))
        decisions.append({"class_iri": iri, "tables": sorted(placements[iri]),
            "status": "mapped" if placements[iri] else "dropped" if iri in schema.dropped_concepts else "unmapped",
            "direct_literal_property_iris": sorted(set(literals[iri])),
            "incoming_role_iris": sorted(incoming[iri]), "outgoing_role_iris": sorted(outgoing[iri]),
            "named_parent_class_iris": parents,
            "identity_retained_without_local_literals": bool(placements[iri]) and not literals[iri],
            "interpretation": "literal fields, entity membership, and relationship roles are separate evidence"})
    return {"reasoning": "asserted_structure_only; no imported vocabulary inferred from external IRIs",
            "classes": decisions, "object_properties": roles,
            "coverage": {"declared_classes": len(classes),
                         "mapped_declared_classes": sum(bool(placements[iri]) for iri in classes),
                         "dropped_declared_class_iris": sorted(set(classes) & set(schema.dropped_concepts))}}
