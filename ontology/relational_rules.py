"""Supported local OWL key/reference patterns and explicit relational policy.

No domain laws or label-based identities are inferred. These rules preserve
asserted axioms and distinguish their consequences from stronger witness policy.
"""
from rdflib import BNode, Literal, OWL, RDF, RDFS, URIRef, XSD


def rdf_list(graph, head):
    values, seen = [], set()
    while head != RDF.nil:
        if not isinstance(head, (BNode, URIRef)) or head in seen:
            raise ValueError("Malformed/cyclic RDF list")
        seen.add(head)
        first, rest = list(graph.objects(head, RDF.first)), list(graph.objects(head, RDF.rest))
        if len(first) != 1 or len(rest) != 1:
            raise ValueError("RDF list cell requires one first and one rest")
        values.append(first[0])
        head = rest[0]
    return values


def scalar_keys(graph):
    """Only single, directly scoped, globally functional data-property keys."""
    keys = []
    for owner, head in sorted(graph.subject_objects(OWL.hasKey), key=lambda pair: tuple(map(str, pair))):
        try:
            props = rdf_list(graph, head)
        except ValueError:
            continue
        if (not isinstance(owner, URIRef) or not ((owner, RDF.type, OWL.Class) in graph or (owner, RDF.type, RDFS.Class) in graph)
                or len(props) != 1 or not isinstance(props[0], URIRef)):
            continue
        prop = props[0]
        if ((prop, RDF.type, OWL.DatatypeProperty) not in graph or
                (prop, RDF.type, OWL.ObjectProperty) in graph or
                (prop, RDF.type, OWL.FunctionalProperty) not in graph or
                list(graph.objects(prop, RDFS.domain)) != [owner]):
            continue
        keys.append({"class_iri": str(owner), "property_iri": str(prop),
            "owl_scope": "named_individuals_of_declared_class",
            "generation_policy": "distinct_nonnull_scalar_witness_per_materialized_class_entity",
            "sql_uniqueness_entailed_without_policy": False,
            "natural_pk_promotion": False})
    return sorted(keys, key=lambda k: (k["class_iri"], k["property_iri"]))


def _mandatory(graph, owner, prop):
    for node in graph.objects(owner, RDFS.subClassOf):
        if (node, OWL.onProperty, prop) not in graph:
            continue
        if any(graph.objects(node, OWL.someValuesFrom)) or any(graph.objects(node, OWL.hasValue)):
            return True
        for pred in (OWL.cardinality, OWL.minCardinality):
            for value in graph.objects(node, pred):
                if isinstance(value, Literal) and value.toPython() == 1:
                    return True
    return False


def scalar_references(graph):
    """Normalize compatible named inverse 1:1 roles, choosing one physical FK.

    Existence on a direction prefers it as the child side; otherwise use IRI
    order. Direction is a declared converter decision, never a SQL OWL axiom.
    Old inverse patterns with only one functional direction retain old mapping.
    """
    policies, visited = [], set()
    for p in sorted(graph.subjects(RDF.type, OWL.ObjectProperty), key=str):
        if not isinstance(p, URIRef) or p in visited:
            continue
        if (p, RDF.type, OWL.DatatypeProperty) in graph:
            continue
        domains, ranges = list(graph.objects(p, RDFS.domain)), list(graph.objects(p, RDFS.range))
        if len(domains) != 1 or len(ranges) != 1 or not all(isinstance(v, URIRef) for v in domains + ranges):
            continue
        partners = set(graph.objects(p, OWL.inverseOf)) | set(graph.subjects(OWL.inverseOf, p))
        q = next(iter(partners)) if len(partners) == 1 else None
        functional = (p, RDF.type, OWL.FunctionalProperty) in graph
        inverse_functional = (p, RDF.type, OWL.InverseFunctionalProperty) in graph
        if q is None:
            if partners or not (functional and inverse_functional):
                continue
            roles = [p]
        else:
            reverse_partners = set(graph.objects(q, OWL.inverseOf)) | set(graph.subjects(OWL.inverseOf, q))
            if (not isinstance(q, URIRef) or q == p or (q, RDF.type, OWL.ObjectProperty) not in graph or
                    (q, RDF.type, OWL.DatatypeProperty) in graph or
                    reverse_partners != {p} or list(graph.objects(q, RDFS.domain)) != ranges or
                    list(graph.objects(q, RDFS.range)) != domains):
                continue
            q_functional = (q, RDF.type, OWL.FunctionalProperty) in graph
            q_inverse_functional = (q, RDF.type, OWL.InverseFunctionalProperty) in graph
            if not ((functional and q_functional) or (functional and inverse_functional) or (q_functional and q_inverse_functional)):
                continue
            roles = [p, q]
        chosen = min(roles, key=lambda r: (not _mandatory(graph, next(graph.objects(r, RDFS.domain)), r), str(r)))
        other = next((r for r in roles if r != chosen), None)
        domain, target = next(graph.objects(chosen, RDFS.domain)), next(graph.objects(chosen, RDFS.range))
        # Complex local cardinalities still need an explicit reviewed strategy.
        invalid = False
        for role in roles:
            for restriction in graph.subjects(OWL.onProperty, role):
                owners = list(graph.subjects(RDFS.subClassOf, restriction))
                if not owners:
                    continue
                if any(c != next(graph.objects(role, RDFS.domain)) for c in owners):
                    invalid = True  # scoped subclass/foreign-class rules need their own projection
                supported = {RDF.type, OWL.onProperty, OWL.cardinality, OWL.minCardinality,
                    OWL.maxCardinality, OWL.someValuesFrom, OWL.allValuesFrom}
                if any(str(pred).startswith(str(OWL)) and pred not in supported for pred, _ in graph.predicate_objects(restriction)):
                    invalid = True
                for pred in (OWL.someValuesFrom, OWL.allValuesFrom):
                    if any(v != next(graph.objects(role, RDFS.range)) for v in graph.objects(restriction, pred)):
                        invalid = True
                for pred in (OWL.cardinality, OWL.minCardinality, OWL.maxCardinality,
                             OWL.qualifiedCardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality):
                    for value in graph.objects(restriction, pred):
                        if pred in (OWL.qualifiedCardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality) or not isinstance(value, Literal) or type(value.toPython()) is not int or value.toPython() not in (0, 1) or (pred != OWL.minCardinality and value.toPython() == 0):
                            invalid = True
        if invalid or domain == target:
            continue
        policies.append({"property_iri": str(chosen), "inverse_iri": str(other) if other else None,
            "role_iris": sorted(map(str, roles)), "domain_iri": str(domain), "range_iri": str(target),
            "max_children_per_parent": 1, "child_participation_required": _mandatory(graph, domain, chosen),
            "parent_participation_required": _mandatory(graph, target, other) if other else False,
            "orientation_policy": "mandatory_direction_then_property_IRI",
            "generation_policy": "materialize_nonnull_child_reference; preserve_optional_parent_participation",
            "cardinality_basis": "supported_local_functional_inverse_axioms",
            "asserted_characteristics": {str(r): {"functional": (r, RDF.type, OWL.FunctionalProperty) in graph,
                "inverse_functional": (r, RDF.type, OWL.InverseFunctionalProperty) in graph} for r in roles}})
        visited.update(roles)
    return policies
