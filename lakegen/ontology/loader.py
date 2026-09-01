from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import Graph, OWL, RDF, URIRef

RDF_SUFFIXES = {".rdf", ".owl", ".ttl", ".nt", ".n3", ".jsonld", ".xml"}

_ONTOLOGY_IRI_XML = re.compile(
    rb"<owl:Ontology[^>]*\srdf:about=[\"']([^\"']+)[\"']", re.IGNORECASE
)


@dataclass
class LoadReport:
    root: str = ""
    files_loaded: list[str] = field(default_factory=list)
    resolved: dict[str, str] = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)
    parse_errors: dict[str, str] = field(default_factory=dict)
    triples: int = 0

    def summary(self) -> str:
        return (
            f"{len(self.files_loaded)} files, {self.triples} triples, "
            f"{len(self.unresolved)} unresolved imports, "
            f"{len(self.parse_errors)} parse errors"
        )


def _normalise(iri: str) -> str:
    return iri.rstrip("/")


def _declared_iris(path: Path) -> list[str]:
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    hits = [m.decode("utf-8", "replace") for m in _ONTOLOGY_IRI_XML.findall(raw)]
    if hits:
        return hits
    graph = Graph()
    try:
        graph.parse(str(path))
    except Exception:
        return []
    return [str(s) for s in graph.subjects(RDF.type, OWL.Ontology) if isinstance(s, URIRef)]


def build_catalog(root: str | Path, suffixes: set[str] | None = None) -> dict[str, str]:
    root = Path(root)
    suffixes = suffixes or RDF_SUFFIXES
    catalog: dict[str, str] = {}
    paths = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.suffix.lower() in suffixes and ".git" not in p.parts
    )
    for path in paths:
        for iri in _declared_iris(path):
            catalog.setdefault(_normalise(iri), str(path))
    return catalog


def save_catalog(catalog: dict[str, str], path: str | Path) -> None:
    Path(path).write_text(json.dumps(catalog, indent=2, sort_keys=True))


def load_catalog(path: str | Path) -> dict[str, str]:
    return json.loads(Path(path).read_text())


def load_with_imports(
    source: str | Path,
    catalog: dict[str, str] | None = None,
    format: str | None = None,
    max_files: int = 500,
    follow_imports: bool = True,
) -> tuple[Graph, LoadReport]:
    source = Path(source)
    catalog = catalog or {}
    report = LoadReport(root=str(source))
    graph = Graph()

    queue: list[tuple[Path, str | None]] = [(source, format)]
    seen_files: set[str] = set()
    seen_iris: set[str] = set()

    while queue and len(report.files_loaded) < max_files:
        path, fmt = queue.pop(0)
        key = str(path.resolve())
        if key in seen_files:
            continue
        seen_files.add(key)

        fragment = Graph()
        try:
            fragment.parse(str(path), format=fmt)
        except Exception as exc:
            report.parse_errors[str(path)] = str(exc)
            continue

        graph += fragment
        report.files_loaded.append(str(path))
        for iri in fragment.subjects(RDF.type, OWL.Ontology):
            seen_iris.add(_normalise(str(iri)))

        if not follow_imports:
            continue

        for target in fragment.objects(None, OWL.imports):
            iri = _normalise(str(target))
            if iri in seen_iris:
                continue
            hit = catalog.get(iri)
            if hit is None:
                if iri not in report.unresolved:
                    report.unresolved.append(iri)
                continue
            seen_iris.add(iri)
            report.resolved[iri] = hit
            queue.append((Path(hit), None))

    report.triples = len(graph)
    return graph, report
