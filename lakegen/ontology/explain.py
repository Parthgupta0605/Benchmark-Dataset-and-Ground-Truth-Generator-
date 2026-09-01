from __future__ import annotations

from dataclasses import dataclass, field

from ..core.model import SchemaSet
from ..core.naming import local_name
from .parser import Ontology
from .schema_builder import BuildConfig, _merge_hosts, _table_concepts, build_schemata


@dataclass
class ConceptDecision:
    iri: str
    label: str
    outcome: str
    reason: str
    data_properties: list[str] = field(default_factory=list)
    inherited_from: dict[str, str] = field(default_factory=dict)
    candidate_hosts: list[str] = field(default_factory=list)
    table: str | None = None


def explain_concepts(onto: Ontology, cfg: BuildConfig | None = None) -> list[ConceptDecision]:
    cfg = cfg or BuildConfig()
    rich, merged, dropped = _table_concepts(onto, cfg)
    schema = build_schemata(onto, cfg)

    table_of: dict[str, str] = {}
    for table in schema.tables.values():
        for concept in table.source_concepts:
            table_of[concept] = table.name

    own = {
        iri: {p.iri for p in onto.data_properties_of(iri, inherited=False)}
        for iri in onto.concepts
    }

    out: list[ConceptDecision] = []
    for iri, concept in onto.concepts.items():
        props = onto.data_properties_of(iri, cfg.inherit_properties)
        inherited = {}
        for p in props:
            if p.iri not in own.get(iri, set()):
                source = next(
                    (a for a in onto.ancestors(iri) if p.iri in own.get(a, set())), None
                )
                inherited[p.label] = onto.concepts[source].label if source else "?"

        hosts = [onto.concepts[h].label for h in _merge_hosts(onto, iri, set(rich))]

        if iri in merged:
            outcome = "merged"
            reason = (
                f"only {len(props)} data properties (< min_data_properties="
                f"{cfg.min_data_properties}); inlined into "
                + ", ".join(onto.concepts[h].label for h in merged[iri])
            )
        elif iri in dropped:
            outcome = "dropped"
            if not props:
                reason = "no data properties at all"
            elif not cfg.promote_unmergeable:
                reason = (
                    f"{len(props)} data properties (< min={cfg.min_data_properties}), "
                    f"{len(hosts)} candidate hosts, promote_unmergeable=False"
                )
            else:
                reason = "not placed"
        elif len(props) >= cfg.min_data_properties:
            outcome = "table"
            reason = f"{len(props)} data properties >= min_data_properties={cfg.min_data_properties}"
        else:
            outcome = "table (promoted)"
            reason = (
                f"only {len(props)} data properties, but "
                + (
                    "no concept has a functional property pointing at it, so there is "
                    "nowhere to inline it"
                    if not hosts
                    else f"{len(hosts)} candidate hosts ({', '.join(hosts)}) is ambiguous"
                    if len(hosts) > 1
                    else "merging is disabled"
                )
                + "; promoted to its own table"
            )

        out.append(
            ConceptDecision(
                iri=iri,
                label=concept.label,
                outcome=outcome,
                reason=reason,
                data_properties=[p.label for p in props],
                inherited_from=inherited,
                candidate_hosts=hosts,
                table=table_of.get(iri),
            )
        )

    return sorted(out, key=lambda d: (d.outcome, d.label))


def neighbourhood(onto: Ontology, concept_iri: str) -> str:
    lines = []
    label = onto.concepts[concept_iri].label
    for p in sorted(onto.object_properties.values(), key=lambda p: p.label):
        for d in p.domains:
            for r in p.ranges:
                if concept_iri not in (d, r):
                    continue
                arrow = "-->" if p.functional else "==>"
                lines.append(
                    f"  {onto.concepts[d].label if d in onto.concepts else local_name(d)} "
                    f"{arrow}[{p.label}] "
                    f"{onto.concepts[r].label if r in onto.concepts else local_name(r)}"
                )
    if not lines:
        return f"  ({label} has no object properties)"
    return "\n".join(sorted(set(lines)))


def explain_column(schema: SchemaSet, onto: Ontology, table: str, column: str) -> str:
    col = schema[table].column(column)
    lines = [f"{table}.{column}"]
    lines.append(f"  dtype            {col.dtype}")
    lines.append(f"  semantic type    {col.semantic_type}")
    if col.is_primary_key:
        lines.append("  role             synthesised primary key")
    elif col.foreign_key:
        lines.append(
            f"  role             foreign key -> {col.foreign_key.table}.{col.foreign_key.column}"
        )
        prop = onto.object_properties.get(col.semantic_type or "")
        if prop:
            lines.append(
                f"  from             object property {prop.label!r} "
                f"(functional={prop.functional}, inverse_of={local_name(prop.inverse_of) if prop.inverse_of else None})"
            )
    else:
        lines.append("  role             data column")
        prop = onto.data_properties.get(col.semantic_type or "")
        if prop:
            lines.append(f"  from             data property {prop.label!r}")
            lines.append(
                f"  declared domain  "
                f"{[onto.concepts[d].label if d in onto.concepts else local_name(d) for d in prop.domains]}"
            )
    if col.source_concept:
        lines.append(f"  source concept   {onto.concepts[col.source_concept].label}")
    sharers = [
        t.name
        for t in schema.tables.values()
        if t.name != table and any(c.semantic_type == col.semantic_type for c in t.columns)
    ]
    if sharers:
        lines.append(f"  shares type with {', '.join(sorted(sharers))}  <- candidate exact join")
    return "\n".join(lines)
