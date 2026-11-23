"""Finite relational witnesses and executable relationship-view rules.

Entity tables contain asserted memberships. Relationship tables contain asserted
edges; inverse, inclusion and chain views are derived from those edges at runtime.
Referenced classes are identity-only endpoints, never downloaded ontologies.
"""
from dataclasses import asdict
import hashlib
import itertools
import json

import networkx as nx
from rdflib import BNode, OWL, RDF, RDFS, URIRef
from rdflib.compare import to_canonical_graph

from core.model import Column, ForeignKey, Reference, SchemaSet, TableSchema
from core.naming import dedupe, humanize, local_name
from .relational_rules import rdf_list
from .structure_evidence import endpoint_expression, named_members


VERSION = "1"
OPEN_ENTITY = "urn:lakegen:untyped-entity"


def axiom_token(subject, predicate, value):
    return " ".join(term.n3() for term in (subject, predicate, value))


def _token(kind, value):
    return "urn:lakegen:" + kind + ":" + hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def _alternatives(expression):
    kind = expression["kind"]
    if kind == "unspecified":
        return [(OPEN_ENTITY,)]
    if kind == "named_class":
        return [(expression["iri"],)]
    members = [_alternatives(member) for member in expression.get("members", [])]
    if kind == "union":
        return sorted(set(item for choices in members for item in choices))
    if kind == "intersection" and members:
        return sorted({tuple(sorted({iri for part in combination for iri in part}))
                       for combination in itertools.product(*members)})
    raise ValueError("Unsupported relationship endpoint expression: " + json.dumps(expression, sort_keys=True))


def needs_relational_projection(onto):
    """Capability selection, independent of ontology names or example labels."""
    dependencies = nx.DiGraph()
    for prop in onto.object_properties.values():
        if (len(prop.domains) != 1 or len(prop.ranges) != 1 or
                set(prop.domains) & set(prop.ranges) or
                any(iri not in onto.concepts for iri in prop.domains + prop.ranges)):
            return True
        inverse = onto.object_properties.get(prop.inverse_of)
        if inverse and prop.functional == inverse.functional and not any(
                prop.iri in policy["role_iris"] for policy in onto.reference_projections):
            return True
        policy = next((rule for rule in onto.reference_projections if prop.iri in rule["role_iris"]), None)
        if policy and prop.iri != policy["property_iri"]:
            continue
        for domain in prop.domains:
            for target in prop.ranges:
                dependencies.add_edge(domain, target) if prop.functional or policy else dependencies.add_edge(target, domain)
    return not nx.is_directed_acyclic_graph(dependencies)


def build_relational_schema(graph, onto, cfg):
    from .schema_builder import _short_dtype
    graph = to_canonical_graph(graph)
    schema = SchemaSet()
    spec = {"version": VERSION, "entities": [], "assertion_tables": [], "inverses": [],
            "inclusions": [], "chains": [], "transitive": [], "symmetric": [],
            "disjoint": [], "equivalent_expressions": [], "all_values": [],
            "literal_keys": [], "handled_axioms": [], "unresolved": [],
            "equivalent_object_properties": [], "property_constraints": [],
            "required_references": [],
            "semantics": "asserted_entity_and_edge_tables_with_source_entailment_views",
            "external_definitions": "identity_only_referenced_terms; no network loading",
            "literal_policy": "one optional scalar witness unless a key value table is declared; not OWL functionality"}
    handled = set()
    def accept(s, p, o):
        handled.add(axiom_token(s, p, o))
    def problem(message):
        spec["unresolved"].append(message)

    objects = {str(p) for p in graph.subjects(RDF.type, OWL.ObjectProperty) if isinstance(p, URIRef)}
    datatypes = {str(p) for p in graph.subjects(RDF.type, OWL.DatatypeProperty) if isinstance(p, URIRef)}
    reviewed_roles = {iri for rule in onto.reference_projections for iri in rule["role_iris"]}
    for rule in onto.reference_projections:
        if rule["child_participation_required"]:
            spec["required_references"].append({"class_iri": rule["domain_iri"], "property_iri": rule["property_iri"]})
        if rule["parent_participation_required"] and rule["inverse_iri"]:
            spec["required_references"].append({"class_iri": rule["range_iri"], "property_iri": rule["inverse_iri"]})
    for iri in sorted(objects & datatypes):
        problem("Conflicting object/datatype property categories require review: " + iri)
    classes = set(onto.concepts)
    hierarchy = nx.DiGraph()
    hierarchy.add_nodes_from(classes)
    for child, parent in graph.subject_objects(RDFS.subClassOf):
        if isinstance(child, URIRef) and isinstance(parent, URIRef):
            hierarchy.add_edge(str(child), str(parent))
            classes.update((str(child), str(parent)))
    for a, b in graph.subject_objects(OWL.equivalentClass):
        if isinstance(a, URIRef) and isinstance(b, URIRef):
            hierarchy.add_edges_from(((str(a), str(b)), (str(b), str(a))))
            classes.update((str(a), str(b)))
            accept(a, OWL.equivalentClass, b)

    # Supported class expressions add memberships and universal endpoint rules.
    def expression(node):
        if isinstance(node, URIRef):
            classes.add(str(node))
            return {"kind": "named_class", "iri": str(node)}
        heads = list(graph.objects(node, OWL.intersectionOf))
        if len(heads) == 1:
            return {"kind": "intersection", "members": [expression(member) for member in rdf_list(graph, heads[0])]}
        props, targets = list(graph.objects(node, OWL.onProperty)), list(graph.objects(node, OWL.allValuesFrom))
        if len(props) == len(targets) == 1 and isinstance(props[0], URIRef) and str(props[0]) in objects:
            from .structure_evidence import class_expression
            target = class_expression(graph, targets[0])
            _alternatives(target)  # validate before declaring executable support
            classes.update(named_members(target))
            return {"kind": "all_values", "property_iri": str(props[0]), "target": target}
        raise ValueError("Unimplemented class expression " + node.n3())
    for owner, value in graph.subject_objects(OWL.equivalentClass):
        if isinstance(owner, URIRef) and isinstance(value, BNode):
            try:
                rule = expression(value)
                spec["equivalent_expressions"].append({"class_iri": str(owner), "expression": rule})
                def install(part):
                    if part["kind"] == "named_class":
                        hierarchy.add_edge(str(owner), part["iri"])
                    elif part["kind"] == "all_values":
                        spec["all_values"].append({"class_iri": str(owner), **part})
                    else:
                        for member in part["members"]:
                            install(member)
                install(rule)
                accept(owner, OWL.equivalentClass, value)
            except ValueError as exc:
                problem(str(exc))
    for owner, value in graph.subject_objects(RDFS.subClassOf):
        if isinstance(owner, URIRef) and isinstance(value, BNode):
            # Existing reviewed scalar cardinalities remain supported separately.
            if list(graph.objects(value, OWL.allValuesFrom)):
                try:
                    rule = expression(value)
                    spec["all_values"].append({"class_iri": str(owner), **rule})
                except ValueError as exc:
                    problem(str(exc))
            elif (value, RDF.type, OWL.Restriction) in graph and not any(
                    str(prop) in reviewed_roles for prop in graph.objects(value, OWL.onProperty)):
                problem("Unsupported class-scoped restriction in relational projection: " + str(owner) + " " + value.n3())

    property_pairs = []
    for a, b in graph.subject_objects(OWL.inverseOf):
        if isinstance(a, URIRef) and isinstance(b, URIRef) and str(a) in objects and str(b) in objects:
            property_pairs.append((str(a), str(b)))
            spec["inverses"].append([str(a), str(b)])
            accept(a, OWL.inverseOf, b)
    for a, b in graph.subject_objects(RDFS.subPropertyOf):
        if isinstance(a, URIRef) and isinstance(b, URIRef) and str(a) in objects | datatypes:
            if (str(a) in objects and str(b) in datatypes) or (str(a) in datatypes and str(b) in objects):
                problem("Object/datatype subproperty categories conflict: " + str(a) + " -> " + str(b))
                continue
            spec["inclusions"].append([str(a), str(b)])
            accept(a, RDFS.subPropertyOf, b)
    for a, b in graph.subject_objects(OWL.equivalentProperty):
        if (isinstance(a, URIRef) and isinstance(b, URIRef) and
                (str(a) in objects or str(b) in objects) and not {str(a), str(b)} & datatypes):
            spec["inclusions"].extend([[str(a), str(b)], [str(b), str(a)]])
            spec["equivalent_object_properties"].append([str(a), str(b)])
            accept(a, OWL.equivalentProperty, b)
    for owner, head in graph.subject_objects(OWL.propertyChainAxiom):
        try:
            members = rdf_list(graph, head)
            if not isinstance(owner, URIRef) or not members or any(not isinstance(p, URIRef) or str(p) not in objects for p in members):
                raise ValueError("Property chain requires named object-property members")
            spec["chains"].append({"property_iri": str(owner), "members": list(map(str, members))})
            accept(owner, OWL.propertyChainAxiom, head)
        except ValueError as exc:
            problem(str(exc))
    for characteristic, field in ((OWL.TransitiveProperty, "transitive"), (OWL.SymmetricProperty, "symmetric")):
        for owner in graph.subjects(RDF.type, characteristic):
            if str(owner) in objects:
                spec[field].append(str(owner))
                accept(owner, RDF.type, characteristic)
    for a, b in graph.subject_objects(OWL.disjointWith):
        if isinstance(a, URIRef) and isinstance(b, URIRef):
            spec["disjoint"].append([str(a), str(b)])
            classes.update((str(a), str(b)))
            accept(a, OWL.disjointWith, b)

    endpoints = {}
    for iri in sorted(objects):
        prop = URIRef(iri)
        domain, target = endpoint_expression(graph, prop, RDFS.domain), endpoint_expression(graph, prop, RDFS.range)
        spec["property_constraints"].append({"property_iri": iri, "domain": domain, "range": target})
        # Inverse declarations constrain the same endpoints in reverse.
        for other in {b for a, b in property_pairs if a == iri} | {a for a, b in property_pairs if b == iri}:
            for predicate, current in ((RDFS.range, domain), (RDFS.domain, target)):
                extra = endpoint_expression(graph, URIRef(other), predicate)
                if extra["kind"] != "unspecified" and extra != current:
                    if current["kind"] == "unspecified":
                        current.update(extra)
                    else:
                        old = dict(current)
                        current.clear()
                        current.update(kind="intersection", members=[old, extra])
        try:
            pairs = list(itertools.product(_alternatives(domain), _alternatives(target)))
            endpoints[iri] = pairs
            classes.update(iri for pair in pairs for group in pair for iri in group)
        except ValueError as exc:
            problem(str(exc))
    for prop in onto.data_properties.values():
        classes.update(prop.domains)

    # A conjunctive endpoint has a population whose entities belong to every
    # member class. It is not a cartesian product of unrelated endpoint rows.
    synthetic_intersections = {}
    hierarchy.add_nodes_from(classes)
    for pairs in endpoints.values():
        for group in {group for pair in pairs for group in pair if len(group) > 1}:
            if any(set(group) <= ({iri} | nx.descendants(hierarchy, iri)) for iri in hierarchy):
                continue
            witness = _token("intersection-witness", group)
            synthetic_intersections[witness] = list(group)
            classes.add(witness)
            hierarchy.add_edges_from((witness, parent) for parent in group)

    hierarchy.add_nodes_from(classes)
    components = list(nx.strongly_connected_components(hierarchy))
    canonical = {iri: min(component, key=lambda value: (value not in onto.concepts, value))
                 for component in components for iri in component}
    parents = {canonical[iri]: sorted({canonical[p] for p in hierarchy.successors(iri)
                                     if canonical[p] != canonical[iri]}) for iri in hierarchy}
    for iri in hierarchy:
        parents[canonical[iri]] = sorted(set(parents[canonical[iri]]) |
            {canonical[p] for p in hierarchy.successors(iri) if canonical[p] != canonical[iri]})
    ancestor_graph = nx.DiGraph((child, parent) for child, values in parents.items() for parent in values)
    ancestor_graph.add_nodes_from(canonical.values())
    ancestors = {iri: {iri} | nx.descendants(ancestor_graph, iri) for iri in ancestor_graph}
    for a, b in spec["disjoint"]:
        for iri, supers in ancestors.items():
            if canonical[a] in supers and canonical[b] in supers:
                problem("Unsatisfiable requested class: " + iri + " is a subclass of disjoint classes " + a + " and " + b)

    used = set()
    table_of = {}
    def label(iri):
        values = sorted(graph.objects(URIRef(iri), RDFS.label), key=lambda value: (getattr(value, "language", None) != "en", value.n3()))
        return str(values[0]) if values else humanize(local_name(iri))
    for iri in sorted(set(canonical.values())):
        aliases = sorted(key for key, value in canonical.items() if value == iri)
        name = dedupe(label(iri), used); used.add(name)
        table = TableSchema(name, [Column(cfg.id_column, iri + "#id", cfg.id_dtype, True, source_concept=iri)],
                            [iri] + [alias for alias in aliases if alias != iri])
        schema.add(table)
        for alias in aliases:
            table_of[alias] = name
        spec["entities"].append({"table": name, "class_iri": iri, "class_iris": aliases,
            "parent_classes": parents[iri], "referenced_only": not any(alias in onto.concepts for alias in aliases),
            "intersection_members": synthetic_intersections.get(iri, []),
            "row_semantics": "asserted_membership; entailed memberships are exported separately"})

    def add_reference(table, name, target_iri, role):
        target = schema[table_of[target_iri]]
        column = Column(name, role, cfg.id_dtype, foreign_key=ForeignKey(target.name, target.primary_key.name), source_concept=role)
        table.columns.append(column)
        schema.references.append(Reference(table.name, name, target.name, target.primary_key.name, role))
        return column
    for entry in spec["entities"]:
        table = schema[entry["table"]]
        for index, parent in enumerate(entry["parent_classes"]):
            target = schema[table_of[parent]]
            if index == 0:
                table.primary_key.foreign_key = ForeignKey(target.name, target.primary_key.name)
                schema.references.append(Reference(table.name, table.primary_key.name, target.name, target.primary_key.name, "rdfs:subClassOf"))
            else:
                add_reference(table, dedupe(label(parent) + " ID", set(table.column_names)), parent, "rdfs:subClassOf:" + parent)

    keyed = {}
    for owner, head in graph.subject_objects(OWL.hasKey):
        try:
            props = rdf_list(graph, head)
            if not isinstance(owner, URIRef) or str(owner) not in table_of or len(props) != 1 or str(props[0]) not in datatypes:
                raise ValueError("Relational key projection currently requires one datatype property and a named owner")
            keyed[str(owner), str(props[0])] = head
        except ValueError as exc:
            problem(str(exc))
    for prop in sorted(onto.data_properties.values(), key=lambda value: value.iri):
        for owner in prop.domains:
            if owner not in table_of:
                continue
            table = schema[table_of[owner]]
            if any(column.semantic_type == prop.iri for column in table.columns):
                continue
            key_owners = [candidate for candidate, iri in keyed if iri == prop.iri and table_of[candidate] == table.name]
            if key_owners and not prop.functional:
                row_iri = _token("literal-values", [table.source_concepts[0], prop.iri])
                name = dedupe(label(prop.iri) + " Values", used); used.add(name)
                values = TableSchema(name, [Column(cfg.id_column, row_iri + "#id", cfg.id_dtype, True, source_concept=row_iri)], [row_iri])
                schema.add(values)
                add_reference(values, "Owner ID", owner, row_iri + ":owner")
                values.columns.append(Column("Value", prop.iri, _short_dtype(prop.range), source_concept=row_iri))
                spec["literal_keys"].append({"table": name, "owner_table": table.name, "owner_column": "Owner ID", "value_column": "Value",
                    "property_iri": prop.iri, "class_iri": owner,
                    "policy": "one distinct nonnull witness per materialized owner; property remains multivalued in OWL"})
            else:
                column = dedupe(prop.label, set(table.column_names))
                table.columns.append(Column(column, prop.iri, _short_dtype(prop.range), source_concept=table.source_concepts[0]))
                if key_owners:
                    spec["literal_keys"].append({"table": table.name, "value_column": column, "property_iri": prop.iri, "class_iri": owner,
                        "policy": "distinct nonnull scalar witnesses"})
            for key_owner in key_owners:
                accept(URIRef(key_owner), OWL.hasKey, keyed[key_owner, prop.iri])

    # One set of assertion tables owns an inverse-connected component. Directions
    # are executable graph views, never independent reciprocal FK generators.
    inverse_graph = nx.Graph(); inverse_graph.add_nodes_from(objects); inverse_graph.add_edges_from(property_pairs)
    inverse_graph.add_edges_from(spec["equivalent_object_properties"])
    representatives = {member: min(component & objects) for component in nx.connected_components(inverse_graph) for member in component}
    def endpoint(group):
        targets = sorted(set(canonical[iri] for iri in group))
        if len(targets) == 1:
            return targets[0]
        witnesses = sorted(iri for iri, supers in ancestors.items() if set(targets) <= supers)
        if witnesses:
            return witnesses[0]
        raise ValueError("Intersection endpoint requires a shared membership witness: " + ", ".join(targets))
    for iri in sorted(objects):
        if representatives[iri] != iri or iri not in endpoints:
            continue
        for domain, target in endpoints[iri]:
            try:
                subject, obj = endpoint(domain), endpoint(target)
            except ValueError as exc:
                problem(str(exc)); continue
            row_iri = _token("relation-row", [iri, subject, obj])
            name = dedupe(label(iri) + " Assertions " + label(subject) + " " + label(obj), used); used.add(name)
            table = TableSchema(name, [Column(cfg.id_column, row_iri + "#id", cfg.id_dtype, True, source_concept=row_iri)], [row_iri])
            schema.add(table)
            add_reference(table, "Subject ID", subject, row_iri + ":subject")
            add_reference(table, "Object ID", obj, row_iri + ":object")
            spec["assertion_tables"].append({"table": name, "property_iri": iri, "subject_column": "Subject ID", "object_column": "Object ID",
                "subject_class": subject, "object_class": obj,
                "source_domain_expression": endpoint_expression(graph, URIRef(iri), RDFS.domain),
                "source_range_expression": endpoint_expression(graph, URIRef(iri), RDFS.range)})
    spec["functional"] = sorted(str(p) for p in graph.subjects(RDF.type, OWL.FunctionalProperty) if str(p) in objects)
    spec["inverse_functional"] = sorted(str(p) for p in graph.subjects(RDF.type, OWL.InverseFunctionalProperty) if str(p) in objects)
    for iri in spec["inverse_functional"]:
        accept(URIRef(iri), RDF.type, OWL.InverseFunctionalProperty)
    spec["handled_axioms"] = sorted(handled)
    spec["unresolved"] = sorted(set(spec["unresolved"]))
    schema.unsupported_relationships = list(spec["unresolved"])
    schema.mapping_policy = {"format_version": "3", "builder": "ontology.relational_projection.build_relational_schema", "config": asdict(cfg),
        "empty_classes": "retain_entity_identity",
        "key_strategy": "synthesized_entity_and_assertion_identifiers", "object_relations": "typed_assertion_rows_and_entailed_views",
        "membership_and_coverage": "finite_witness_policy_not_closed_world_OWL", "relational_projection": spec}
    return schema
