from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path


class JoinType(str, Enum):
    EXACT = "exact"
    PKFK = "pkfk"
    SEMANTIC = "semantic"


class Origin(str, Enum):
    ONTOLOGY = "ontology"
    DERIVED = "derived"


class Difficulty(str, Enum):
    EASY = "easy"
    DIFFICULT = "difficult"


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str


@dataclass
class Column:
    name: str
    semantic_type: str | None = None
    dtype: str = "xsd:string"
    is_primary_key: bool = False
    foreign_key: ForeignKey | None = None
    source_concept: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.foreign_key is None:
            d["foreign_key"] = None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Column:
        fk = d.get("foreign_key")
        return cls(
            name=d["name"],
            semantic_type=d.get("semantic_type"),
            dtype=d.get("dtype", "xsd:string"),
            is_primary_key=d.get("is_primary_key", False),
            foreign_key=ForeignKey(**fk) if fk else None,
            source_concept=d.get("source_concept"),
        )


@dataclass
class TableSchema:
    name: str
    columns: list[Column] = field(default_factory=list)
    source_concepts: list[str] = field(default_factory=list)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name} has no column {name!r}")

    @property
    def primary_key(self) -> Column | None:
        for c in self.columns:
            if c.is_primary_key:
                return c
        return None

    @property
    def foreign_keys(self) -> list[Column]:
        return [c for c in self.columns if c.foreign_key is not None]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "source_concepts": list(self.source_concepts),
        }

    @classmethod
    def from_dict(cls, d: dict) -> TableSchema:
        return cls(
            name=d["name"],
            columns=[Column.from_dict(c) for c in d["columns"]],
            source_concepts=d.get("source_concepts", []),
        )


@dataclass(frozen=True)
class Reference:
    child_table: str
    child_column: str
    parent_table: str
    parent_column: str
    property_iri: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Reference:
        return cls(**d)


@dataclass
class SchemaSet:
    tables: dict[str, TableSchema] = field(default_factory=dict)
    references: list[Reference] = field(default_factory=list)
    dropped_concepts: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.tables)

    def __getitem__(self, name: str) -> TableSchema:
        return self.tables[name]

    def __contains__(self, name: str) -> bool:
        return name in self.tables

    def add(self, table: TableSchema) -> None:
        if table.name in self.tables:
            raise ValueError(f"duplicate table {table.name!r}")
        self.tables[table.name] = table

    def to_dict(self) -> dict:
        return {
            "tables": [t.to_dict() for t in self.tables.values()],
            "references": [r.to_dict() for r in self.references],
            "dropped_concepts": list(self.dropped_concepts),
        }

    @classmethod
    def from_dict(cls, d: dict) -> SchemaSet:
        s = cls()
        for t in d["tables"]:
            s.add(TableSchema.from_dict(t))
        s.references = [Reference.from_dict(r) for r in d.get("references", [])]
        s.dropped_concepts = d.get("dropped_concepts", [])
        return s

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> SchemaSet:
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class Match:
    table_a: str
    col_a: str
    table_b: str
    col_b: str
    join_type: JoinType
    origin: Origin
    difficulty: Difficulty = Difficulty.EASY
    note: str | None = None

    def canonical(self) -> Match:
        if (self.table_a, self.col_a) <= (self.table_b, self.col_b):
            return self
        return Match(
            table_a=self.table_b,
            col_a=self.col_b,
            table_b=self.table_a,
            col_b=self.col_a,
            join_type=self.join_type,
            origin=self.origin,
            difficulty=self.difficulty,
            note=self.note,
        )

    def key(self) -> tuple:
        c = self.canonical()
        return (c.table_a, c.col_a, c.table_b, c.col_b)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["join_type"] = self.join_type.value
        d["origin"] = self.origin.value
        d["difficulty"] = self.difficulty.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Match:
        return cls(
            table_a=d["table_a"],
            col_a=d["col_a"],
            table_b=d["table_b"],
            col_b=d["col_b"],
            join_type=JoinType(d["join_type"]),
            origin=Origin(d["origin"]),
            difficulty=Difficulty(d.get("difficulty", "easy")),
            note=d.get("note"),
        )


def save_matches(matches: list[Match], path: str | Path) -> None:
    Path(path).write_text(json.dumps([m.to_dict() for m in matches], indent=2))


def load_matches(path: str | Path) -> list[Match]:
    return [Match.from_dict(d) for d in json.loads(Path(path).read_text())]
