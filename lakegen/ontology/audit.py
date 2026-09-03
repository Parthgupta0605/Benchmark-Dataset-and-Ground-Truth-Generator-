from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..core.model import SchemaSet


@dataclass
class Violation:
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.detail}"


@dataclass
class AuditResult:
    violations: list[Violation] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.violations

    def report(self) -> str:
        lines = ["metrics:"]
        for k, v in self.metrics.items():
            lines.append(f"  {k:<32} {v}")
        if self.violations:
            lines.append(f"\n{len(self.violations)} invariant violations:")
            lines.extend(f"  {v}" for v in self.violations)
        else:
            lines.append("\nall structural invariants hold")
        return "\n".join(lines)


def check_invariants(schema: SchemaSet) -> list[Violation]:
    v: list[Violation] = []

    for name, table in schema.tables.items():
        pks = [c for c in table.columns if c.is_primary_key]
        if len(pks) != 1:
            v.append(Violation("single_primary_key", f"{name} has {len(pks)} primary keys"))

        counts = Counter(table.column_names)
        for col, n in counts.items():
            if n > 1:
                v.append(Violation("unique_column_names", f"{name}.{col} appears {n} times"))

        if not table.columns:
            v.append(Violation("non_empty_table", f"{name} has no columns"))

        for col in table.columns:
            fk = col.foreign_key
            if fk is None:
                continue
            if fk.table not in schema.tables:
                v.append(
                    Violation("fk_target_exists", f"{name}.{col.name} -> missing table {fk.table}")
                )
                continue
            parent = schema[fk.table]
            if fk.column not in parent.column_names:
                v.append(
                    Violation(
                        "fk_column_exists",
                        f"{name}.{col.name} -> missing column {fk.table}.{fk.column}",
                    )
                )
                continue
            if not parent.column(fk.column).is_primary_key:
                v.append(
                    Violation(
                        "fk_targets_primary_key",
                        f"{name}.{col.name} -> {fk.table}.{fk.column} is not a primary key",
                    )
                )
            if fk.table == name:
                v.append(Violation("no_self_reference", f"{name}.{col.name} references itself"))

    fk_columns = {
        (t.name, c.name) for t in schema.tables.values() for c in t.columns if c.foreign_key
    }
    ref_columns = {(r.child_table, r.child_column) for r in schema.references}
    for missing in sorted(fk_columns - ref_columns):
        v.append(Violation("fk_has_reference", f"{missing[0]}.{missing[1]} has no reference entry"))
    for missing in sorted(ref_columns - fk_columns):
        v.append(Violation("reference_has_fk", f"{missing[0]}.{missing[1]} has no foreign key column"))

    for table in schema.tables.values():
        for col in table.columns:
            if col.is_primary_key and col.foreign_key is None:
                continue
            if col.semantic_type is None:
                v.append(Violation("column_has_provenance", f"{table.name}.{col.name} has no semantic type"))

    for ref in schema.references:
        if ref.child_table not in schema.tables or ref.parent_table not in schema.tables:
            v.append(
                Violation(
                    "reference_tables_exist",
                    f"{ref.child_table} -> {ref.parent_table} names a missing table",
                )
            )

    primary = defaultdict(list)
    seen_concepts = set()
    for table in schema.tables.values():
        for i, concept in enumerate(table.source_concepts):
            seen_concepts.add(concept)
            if i == 0:
                primary[concept].append(table.name)
    for concept, tables in primary.items():
        if len(tables) > 1:
            v.append(
                Violation(
                    "concept_owns_one_table",
                    f"{concept} is the primary concept of {', '.join(sorted(tables))}",
                )
            )

    dropped = set(schema.dropped_concepts)
    for concept in seen_concepts:
        if concept in dropped:
            v.append(Violation("dropped_not_used", f"{concept} is both dropped and used"))

    return v


def dependency_cycles(schema: SchemaSet) -> list[list[str]]:
    import networkx as nx

    g = nx.DiGraph()
    g.add_nodes_from(schema.tables)
    for r in schema.references:
        if r.child_table != r.parent_table:
            g.add_edge(r.child_table, r.parent_table)
    return [sorted(c) for c in nx.simple_cycles(g)]


def compute_metrics(schema: SchemaSet, n_concepts: int | None = None) -> dict:
    tables = list(schema.tables.values())
    if not tables:
        return {"tables": 0}

    col_counts = [len(t.columns) for t in tables]
    data_cols = [
        len([c for c in t.columns if not c.is_primary_key and c.foreign_key is None])
        for t in tables
    ]

    by_type: dict[str, set[str]] = defaultdict(set)
    for t in tables:
        for c in t.columns:
            if c.semantic_type and not c.is_primary_key and c.foreign_key is None:
                by_type[c.semantic_type].add(t.name)
    shared = {k: v for k, v in by_type.items() if len(v) > 1}
    candidate_pairs = sum(len(v) * (len(v) - 1) // 2 for v in shared.values())

    connected = set()
    for r in schema.references:
        connected.add(r.child_table)
        connected.add(r.parent_table)

    cycles = dependency_cycles(schema)
    subclass_refs = sum(1 for r in schema.references if r.property_iri == "rdfs:subClassOf")

    metrics = {
        "tables": len(tables),
        "references": len(schema.references),
        "dropped_concepts": len(schema.dropped_concepts),
        "merged_concepts": sum(len(t.source_concepts) - 1 for t in tables),
        "avg_columns": round(sum(col_counts) / len(tables), 2),
        "max_columns": max(col_counts),
        "tables_with_no_data_columns": sum(1 for n in data_cols if n == 0),
        "tables_with_one_data_column": sum(1 for n in data_cols if n == 1),
        "orphan_tables": len(tables) - len(connected),
        "shared_semantic_types": len(shared),
        "candidate_exact_join_pairs": candidate_pairs,
        "subclass_references": subclass_refs,
        "dependency_cycles": len(cycles),
        "tables_in_cycles": len({t for c in cycles for t in c}),
    }
    if n_concepts:
        metrics["concepts"] = n_concepts
        metrics["concept_coverage"] = f"{len(tables)}/{n_concepts} " \
            f"({100 * len(tables) / n_concepts:.0f}%)"
    return metrics


def audit(schema: SchemaSet, n_concepts: int | None = None) -> AuditResult:
    return AuditResult(
        violations=check_invariants(schema),
        metrics=compute_metrics(schema, n_concepts),
    )
