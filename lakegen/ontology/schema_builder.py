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
    subclass_strategy: str = "class_table"
    merge_strategy: str = "single"
    promote_unmergeable: bool = True
    exclude_deprecated: bool = True
    inherit_properties: bool | None = None

    @property
    def inherits(self) -> bool:
        if self.inherit_properties is not None:
            return self.inherit_properties
        return self.subclass_strategy != "class_table"


def _table_concepts(
    onto: Ontology, cfg: BuildConfig
) -> tuple[list[str], dict[str, list[str]], list[str]]:
    rich, sparse = [], []
    excluded: list[str] = []
    for iri in onto.concepts:
        if cfg.exclude_deprecated and onto.concepts[iri].deprecated:
            excluded.append(iri)
            continue
        if cfg.subclass_strategy == "leaf_only" and not onto.is_leaf(iri):
            excluded.append(iri)
            continue
        n = len(onto.data_properties_of(iri, cfg.inherits))
        (rich if n >= cfg.min_data_properties else sparse).append(iri)

    rich_set = set(rich)
    merged: dict[str, list[str]] = {}
    dropped: list[str] = []
    promoted: list[str] = []

    for iri in sparse:
        if not onto.data_properties_of(iri, cfg.inherits):
            dropped.append(iri)
            continue
        hosts = _merge_hosts(onto, iri, rich_set)
        if cfg.merge_strategy == "all" and hosts:
            merged[iri] = hosts
        elif cfg.merge_strategy == "single" and len(hosts) == 1:
            merged[iri] = hosts
        elif cfg.promote_unmergeable:
            promoted.append(iri)
        else:
            dropped.append(iri)

    rich.extend(promoted)
    dropped.extend(excluded)
    return sorted(rich, key=lambda i: onto.concepts[i].label), merged, dropped


def _merge_hosts(onto: Ontology, concept_iri: str, rich: set[str]) -> list[str]:
    hosts: set[str] = set()
    for prop in onto.object_properties.values():
        if concept_iri not in prop.ranges or not prop.functional:
            continue
        for domain_iri in prop.domains:
            if domain_iri in rich and domain_iri != concept_iri:
                hosts.add(domain_iri)
    return sorted(hosts, key=lambda i: onto.concepts[i].label)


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

    for concept_iri, host_iris in merged.items():
        table_of[concept_iri] = table_of[host_iris[0]]
        for host_iri in host_iris:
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
            for prop in onto.data_properties_of(concept_iri, cfg.inherits):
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

    if cfg.subclass_strategy == "class_table":
        _link_subclasses(schema, onto, table_of, cfg)

    seen: set[tuple[str, str, str]] = set()
    for prop in sorted(onto.object_properties.values(), key=lambda p: p.iri):
        for domain_iri in prop.domains:
            for range_iri in prop.ranges:
                if domain_iri in merged or range_iri in merged:
                    continue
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


def _link_subclasses(
    schema: SchemaSet, onto: Ontology, table_of: dict[str, str], cfg: BuildConfig
) -> None:
    table_concepts = {
        iri for iri, name in table_of.items() if schema[name].source_concepts[0] == iri
    }
    for concept_iri in sorted(table_concepts, key=lambda i: onto.concepts[i].label):
        parents = onto.nearest_ancestors(concept_iri, table_concepts)
        if not parents:
            continue
        child = schema[table_of[concept_iri]]
        primary, extra = parents[0], parents[1:]

        parent_table = schema[table_of[primary]]
        child.column(cfg.id_column).foreign_key = ForeignKey(
            table=parent_table.name, column=parent_table.primary_key.name
        )
        schema.references.append(
            Reference(
                child_table=child.name,
                child_column=cfg.id_column,
                parent_table=parent_table.name,
                parent_column=parent_table.primary_key.name,
                property_iri="rdfs:subClassOf",
            )
        )

        for other in extra:
            other_table = schema[table_of[other]]
            name = dedupe(f"{other_table.name} ID", set(child.column_names))
            child.columns.append(
                Column(
                    name=name,
                    semantic_type=f"{other}#id",
                    dtype=cfg.id_dtype,
                    foreign_key=ForeignKey(
                        table=other_table.name, column=other_table.primary_key.name
                    ),
                )
            )
            schema.references.append(
                Reference(
                    child_table=child.name,
                    child_column=name,
                    parent_table=other_table.name,
                    parent_column=other_table.primary_key.name,
                    property_iri="rdfs:subClassOf",
                )
            )


def _short_dtype(range_iri: str | None) -> str:
    if not range_iri:
        return "xsd:string"
    if "XMLSchema#" in range_iri:
        return f"xsd:{local_name(range_iri)}"
    return humanize(local_name(range_iri))
