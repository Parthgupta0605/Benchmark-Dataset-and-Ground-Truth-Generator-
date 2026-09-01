from __future__ import annotations

from dataclasses import dataclass

from ..core.model import Column, ForeignKey, Reference, SchemaSet, TableSchema
from ..core.naming import dedupe, humanize, local_name
from .parser import Ontology, ObjectProperty


@dataclass
class BuildConfig:
    min_data_properties: int = 2
    id_column: str = "ID"
    id_dtype: str = "xsd:integer"
    inherit_properties: bool = True
    orphan_table: str | None = None


def _table_concepts(onto: Ontology, cfg: BuildConfig) -> tuple[list[str], dict[str, str], list[str]]:
    rich, sparse = [], []
    for iri in onto.concepts:
        n = len(onto.data_properties_of(iri, cfg.inherit_properties))
        (rich if n >= cfg.min_data_properties else sparse).append(iri)

    rich_set = set(rich)
    merged: dict[str, str] = {}
    dropped: list[str] = []

    for iri in sparse:
        if not onto.data_properties_of(iri, cfg.inherit_properties):
            dropped.append(iri)
            continue
        host = _merge_host(onto, iri, rich_set)
        if host is not None:
            merged[iri] = host
        else:
            dropped.append(iri)

    return sorted(rich, key=lambda i: onto.concepts[i].label), merged, dropped


def _merge_host(onto: Ontology, concept_iri: str, rich: set[str]) -> str | None:
    incoming = [
        d
        for p in onto.object_properties.values()
        if concept_iri in p.ranges
        for d in p.domains
        if d in rich
    ]
    if incoming:
        return sorted(incoming, key=lambda i: onto.concepts[i].label)[0]
    outgoing = [
        r
        for p in onto.object_properties.values()
        if concept_iri in p.domains
        for r in p.ranges
        if r in rich
    ]
    if outgoing:
        return sorted(outgoing, key=lambda i: onto.concepts[i].label)[0]
    for parent in onto.ancestors(concept_iri):
        if parent in rich:
            return parent
    return None


def _reference_for(
    prop: ObjectProperty, domain_iri: str, range_iri: str, onto: Ontology, table_of: dict[str, str]
) -> tuple[str, str, str] | None:
    child_iri, parent_iri = (domain_iri, range_iri) if prop.functional else (range_iri, domain_iri)
    if child_iri not in table_of or parent_iri not in table_of:
        return None

    if prop.functional:
        column = prop.label
    elif prop.inverse_of and prop.inverse_of in onto.object_properties:
        column = onto.object_properties[prop.inverse_of].label
    else:
        column = f"{onto.concepts[domain_iri].label} ID"

    return table_of[child_iri], column, table_of[parent_iri]


def build_schemata(onto: Ontology, cfg: BuildConfig | None = None) -> SchemaSet:
    cfg = cfg or BuildConfig()
    rich, merged, dropped = _table_concepts(onto, cfg)

    table_of: dict[str, str] = {}
    schema = SchemaSet()
    used_names: set[str] = set()

    for iri in rich:
        name = dedupe(onto.concepts[iri].label, used_names)
        used_names.add(name)
        table_of[iri] = name
        schema.add(TableSchema(name=name, source_concepts=[iri]))

    for concept_iri, host_iri in merged.items():
        table_of[concept_iri] = table_of[host_iri]
        schema[table_of[host_iri]].source_concepts.append(concept_iri)

    for iri in rich:
        table = schema[table_of[iri]]
        taken = set(table.column_names)
        table.columns.append(
            Column(
                name=cfg.id_column,
                semantic_type=f"{iri}#id",
                dtype=cfg.id_dtype,
                is_primary_key=True,
                source_concept=iri,
            )
        )
        taken.add(cfg.id_column)
        for concept_iri in table.source_concepts:
            for prop in onto.data_properties_of(concept_iri, cfg.inherit_properties):
                if any(c.semantic_type == prop.iri for c in table.columns):
                    continue
                name = dedupe(prop.label, taken)
                taken.add(name)
                table.columns.append(
                    Column(
                        name=name,
                        semantic_type=prop.iri,
                        dtype=_short_dtype(prop.range),
                        source_concept=concept_iri,
                    )
                )

    seen: set[tuple[str, str, str]] = set()
    for prop in sorted(onto.object_properties.values(), key=lambda p: p.iri):
        for domain_iri in prop.domains:
            for range_iri in prop.ranges:
                ref = _reference_for(prop, domain_iri, range_iri, onto, table_of)
                if ref is None or ref in seen:
                    continue
                child_table, column_name, parent_table = ref
                if child_table == parent_table:
                    continue
                seen.add(ref)
                table = schema[child_table]
                name = dedupe(column_name, set(table.column_names))
                parent_pk = schema[parent_table].primary_key
                table.columns.append(
                    Column(
                        name=name,
                        semantic_type=prop.iri,
                        dtype=cfg.id_dtype,
                        foreign_key=ForeignKey(table=parent_table, column=parent_pk.name),
                    )
                )
                schema.references.append(
                    Reference(
                        child_table=child_table,
                        child_column=name,
                        parent_table=parent_table,
                        parent_column=parent_pk.name,
                        property_iri=prop.iri,
                    )
                )

    schema.dropped_concepts = sorted(dropped)
    return schema


def _short_dtype(range_iri: str | None) -> str:
    if not range_iri:
        return "xsd:string"
    if "XMLSchema#" in range_iri:
        return f"xsd:{local_name(range_iri)}"
    return humanize(local_name(range_iri))
