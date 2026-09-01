from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rdflib import Graph, OWL, RDF, RDFS, URIRef, BNode

from ..core.naming import local_name, humanize


@dataclass
class Concept:
    iri: str
    label: str
    parents: list[str] = field(default_factory=list)
    deprecated: bool = False


@dataclass
class DataProperty:
    iri: str
    label: str
    domains: list[str] = field(default_factory=list)
    range: str | None = None
    functional: bool = False


@dataclass
class ObjectProperty:
    iri: str
    label: str
    domains: list[str] = field(default_factory=list)
    ranges: list[str] = field(default_factory=list)
    functional: bool = False
    inverse_of: str | None = None


@dataclass
class Ontology:
    concepts: dict[str, Concept] = field(default_factory=dict)
    data_properties: dict[str, DataProperty] = field(default_factory=dict)
    object_properties: dict[str, ObjectProperty] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def data_properties_of(self, concept_iri: str, inherited: bool = True) -> list[DataProperty]:
        targets = {concept_iri}
        if inherited:
            targets |= self.ancestors(concept_iri)
        out = [p for p in self.data_properties.values() if targets & set(p.domains)]
        return sorted(out, key=lambda p: p.label)

    def children(self, concept_iri: str) -> list[str]:
        return sorted(c.iri for c in self.concepts.values() if concept_iri in c.parents)

    def is_leaf(self, concept_iri: str) -> bool:
        return not self.children(concept_iri)

    def nearest_ancestors(self, concept_iri: str, candidates: set[str]) -> list[str]:
        frontier = [p for p in self.concepts[concept_iri].parents if p in self.concepts]
        seen: set[str] = set()
        while frontier:
            hits = sorted(p for p in frontier if p in candidates)
            if hits:
                return hits
            nxt: list[str] = []
            for p in frontier:
                if p in seen:
                    continue
                seen.add(p)
                nxt.extend(q for q in self.concepts[p].parents if q in self.concepts)
            frontier = nxt
        return []

    def ancestors(self, concept_iri: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.concepts[concept_iri].parents) if concept_iri in self.concepts else []
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in self.concepts:
                continue
            seen.add(cur)
            stack.extend(self.concepts[cur].parents)
        return seen


def _label(graph: Graph, node: URIRef) -> str:
    for lbl in graph.objects(node, RDFS.label):
        text = str(lbl).strip()
        if text:
            return text
    return humanize(local_name(str(node)))


def _class_iris(graph: Graph, node, expand_intersection: bool = False) -> list[str]:
    if isinstance(node, URIRef):
        return [str(node)]
    out: list[str] = []
    if isinstance(node, BNode):
        for collection in graph.objects(node, OWL.unionOf):
            for item in graph.items(collection):
                out.extend(_class_iris(graph, item, expand_intersection))
        if expand_intersection:
            for collection in graph.objects(node, OWL.intersectionOf):
                for item in graph.items(collection):
                    out.extend(_class_iris(graph, item, expand_intersection))
    return out


def _domains(graph: Graph, prop: URIRef) -> list[str]:
    out: list[str] = []
    for d in graph.objects(prop, RDFS.domain):
        for iri in _class_iris(graph, d):
            if iri not in out:
                out.append(iri)
    return out


def _ranges(graph: Graph, prop: URIRef) -> list[str]:
    out: list[str] = []
    for r in graph.objects(prop, RDFS.range):
        for iri in _class_iris(graph, r):
            if iri not in out:
                out.append(iri)
    return out


def _restriction_domains(graph: Graph) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for cls in graph.subjects(RDF.type, OWL.Class):
        if not isinstance(cls, URIRef):
            continue
        for restriction in graph.objects(cls, RDFS.subClassOf):
            if not isinstance(restriction, BNode):
                continue
            if (restriction, RDF.type, OWL.Restriction) not in graph:
                continue
            for prop in graph.objects(restriction, OWL.onProperty):
                found.setdefault(str(prop), []).append(str(cls))
    return found


def _restriction_ranges(graph: Graph, prop_iri: str) -> list[str]:
    out: list[str] = []
    prop = URIRef(prop_iri)
    for restriction in graph.subjects(OWL.onProperty, prop):
        for pred in (OWL.someValuesFrom, OWL.allValuesFrom, OWL.onClass, OWL.onDataRange):
            for target in graph.objects(restriction, pred):
                for iri in _class_iris(graph, target, expand_intersection=True):
                    if iri not in out:
                        out.append(iri)
                if isinstance(target, URIRef) and str(target) not in out:
                    out.append(str(target))
    return out


def _is_deprecated(graph: Graph, node: URIRef) -> bool:
    for value in graph.objects(node, OWL.deprecated):
        if str(value).lower() in ("true", "1"):
            return True
    return (node, RDF.type, OWL.DeprecatedClass) in graph


def _is_functional(graph: Graph, prop: URIRef) -> bool:
    if (prop, RDF.type, OWL.FunctionalProperty) in graph:
        return True
    for restriction in graph.subjects(OWL.onProperty, prop):
        for pred in (OWL.maxCardinality, OWL.cardinality, OWL.maxQualifiedCardinality,
                     OWL.qualifiedCardinality):
            for value in graph.objects(restriction, pred):
                try:
                    if int(value) <= 1:
                        return True
                except (TypeError, ValueError):
                    continue
    return False


def parse_ontology(source: str | Path, format: str | None = None) -> Ontology:
    graph = Graph()
    graph.parse(str(source), format=format)
    return build_ontology(graph)


def build_ontology(graph: Graph) -> Ontology:
    onto = Ontology()

    for cls in set(graph.subjects(RDF.type, OWL.Class)) | set(graph.subjects(RDF.type, RDFS.Class)):
        if not isinstance(cls, URIRef):
            continue
        iri = str(cls)
        parents = [
            str(p) for p in graph.objects(cls, RDFS.subClassOf) if isinstance(p, URIRef)
        ]
        onto.concepts[iri] = Concept(
            iri=iri,
            label=_label(graph, cls),
            parents=parents,
            deprecated=_is_deprecated(graph, cls),
        )

    restriction_domains = _restriction_domains(graph)

    for prop in set(graph.subjects(RDF.type, OWL.DatatypeProperty)):
        if not isinstance(prop, URIRef):
            continue
        iri = str(prop)
        domains = _domains(graph, prop)
        for extra in restriction_domains.get(iri, []):
            if extra not in domains:
                domains.append(extra)
        ranges = _ranges(graph, prop)
        if not ranges:
            ranges = [r for r in _restriction_ranges(graph, iri) if r not in onto.concepts]
        onto.data_properties[iri] = DataProperty(
            iri=iri,
            label=_label(graph, prop),
            domains=domains,
            range=ranges[0] if ranges else None,
            functional=_is_functional(graph, prop),
        )
        if not domains:
            onto.warnings.append(f"data property without domain: {iri}")

    for prop in set(graph.subjects(RDF.type, OWL.ObjectProperty)):
        if not isinstance(prop, URIRef):
            continue
        iri = str(prop)
        domains = _domains(graph, prop)
        for extra in restriction_domains.get(iri, []):
            if extra not in domains:
                domains.append(extra)
        ranges = _ranges(graph, prop)
        if not ranges:
            ranges = [r for r in _restriction_ranges(graph, iri) if r in onto.concepts]
        inverse = None
        for inv in graph.objects(prop, OWL.inverseOf):
            if isinstance(inv, URIRef):
                inverse = str(inv)
        if inverse is None:
            for inv in graph.subjects(OWL.inverseOf, prop):
                if isinstance(inv, URIRef):
                    inverse = str(inv)
        onto.object_properties[iri] = ObjectProperty(
            iri=iri,
            label=_label(graph, prop),
            domains=domains,
            ranges=ranges,
            functional=_is_functional(graph, prop),
            inverse_of=inverse,
        )
        if not domains or not ranges:
            onto.warnings.append(f"object property with incomplete domain/range: {iri}")

    return onto
