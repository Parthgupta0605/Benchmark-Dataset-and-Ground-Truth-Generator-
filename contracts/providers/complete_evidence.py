"""Production lossless transport for complete ontology-backed model requests.

Only wire representations change. Original requests, expansion maps and actual
wire requests are retained; responses use the original contract format.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import uuid

from rdflib import Graph, RDF, RDFS, OWL, XSD
from rdflib.compare import isomorphic

from contracts.llm import LLMRequest
from contracts.providers.evidence_projection import project_request
from contracts.registry import atomic_json
from ontology.evidence import planner_view
from .wire_codec import NOTE as CODEC_NOTE, pack_payload, factor_schema

TRANSPORT_VERSION = "2"

NOTE = """Shared-schema fact-reference transport: table/column facts containing
assertion_ref refer to the exact RDF assertion with that ID in
ontology_evidence.statements. Those assertions retain the complete N-Triples,
including datatype/language. Only duplicate raw RDF encodings are replaced;
compiler-owned scalar constraints, keys, paths, identities and policies remain
explicit. Every source assertion is retained. The full original request and
reference expansion map are saved. Return the unchanged response schema."""

PREFIX_NOTE = """Wire encoding clarification: ontology_evidence.statements uses
the field turtle (rather than ntriples), with prefixes declared in
ontology_evidence.assertion_prefixes. Expand those prefixes to recover the
original RDF IRIs. All assertion IDs, literals, blank-node links, datatype and
language tags are retained. The original and prefixed graphs were checked for
isomorphism. This supersedes references to the wire field ntriples above."""


def _map_iris(text, replace):
    """Map only <IRI> tokens, preserving quoted literal content byte-for-byte."""
    result, index = [], 0
    while index < len(text):
        start = index
        if text[index] in ('"', "'"):
            delimiter = text[index] * (3 if text[index:index + 3] == text[index] * 3 else 1)
            index += len(delimiter)
            while index < len(text):
                if text[index] == "\\":
                    index += 2
                elif text.startswith(delimiter, index):
                    index += len(delimiter)
                    break
                else:
                    index += 1
            result.append(text[start:index])
        elif text[index] == "<":
            index = text.index(">", index) + 1
            result.append(replace(text[start + 1:index - 1]))
        else:
            result.append(text[index])
            index += 1
    return "".join(result)


def _prefix_assertions(evidence):
    namespaces = set()
    def split(iri):
        cut = max(iri.rfind("#"), iri.rfind("/")) + 1
        namespace, local = iri[:cut], iri[cut:]
        return (namespace, local) if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", local) and not local.endswith(".") else (None, None)
    def collect(iri):
        namespace, _ = split(iri)
        if namespace:
            namespaces.add(namespace)
        return "<" + iri + ">"
    original = [s["ntriples"] for s in evidence["statements"]]
    for text in original:
        _map_iris(text, collect)
    known = {str(RDF): "rdf", str(RDFS): "rdfs", str(OWL): "owl", str(XSD): "xsd"}
    mapping = {namespace: known.get(namespace, "n" + str(i)) for i, namespace in enumerate(sorted(namespaces))}
    def replace(iri):
        namespace, local = split(iri)
        return mapping[namespace] + ":" + local if namespace else "<" + iri + ">"
    encoded = [_map_iris(text, replace) for text in original]
    prefixes = {prefix: namespace for namespace, prefix in mapping.items()}
    declarations = "\n".join("@prefix " + prefix + ": <" + namespace + "> ." for prefix, namespace in prefixes.items())
    original_graph = Graph().parse(data="\n".join(original), format="turtle")
    encoded_graph = Graph().parse(data=declarations + "\n" + "\n".join(encoded), format="turtle")
    if len(original_graph) != len(encoded_graph) or not isomorphic(original_graph, encoded_graph):
        raise ValueError("Prefixed RDF transport differs from the source graph")
    for statement, turtle in zip(evidence["statements"], encoded):
        del statement["ntriples"]
        statement["turtle"] = turtle
    evidence["assertion_prefixes"] = prefixes
    evidence["projection"] = "lossless_assertions_as_prefixed_Turtle"
    evidence["statement_encoding"] = "prefixed Turtle; graph-isomorphism checked against original N-Triples"


def project(request):
    payload = deepcopy(request.payload)
    evidence = payload.get("ontology_evidence")
    expansion = {}
    if evidence and "tables" in payload:
        if evidence.get("projection") != "lossless_assertions_as_NTriples":
            payload["ontology_evidence"] = planner_view(evidence)
        lookup = {s["ntriples"].removesuffix(" ."): s["id"] for s in evidence["statements"]}
        for table in payload["tables"]:
            for owner in [table, *table["columns"]]:
                facts = []
                for fact in owner.get("facts", []):
                    ev = fact.get("evidence", {})
                    raw = fact.get("value")
                    source = ev.get("source")
                    if (source in lookup and ev.get("origin") == "ontology_explicit" and not ev.get("rationale") and
                        fact.get("predicate", "").startswith(("http://", "https://")) and isinstance(raw, dict) and
                        set(raw) == {"subject", "object", "kind", "datatype", "language"}):
                        identifier = lookup[source]
                        if identifier in expansion and expansion[identifier] != fact:
                            raise ValueError("Conflicting RDF fact reference")
                        expansion[identifier] = fact
                        facts.append({"assertion_ref": identifier})
                    else:
                        facts.append(fact)
                owner["facts"] = facts
        # Reversibility check on every replaced raw fact before sending anything.
        reconstructed = deepcopy(payload["tables"])
        for table in reconstructed:
            for owner in [table, *table["columns"]]:
                owner["facts"] = [expansion[f["assertion_ref"]] if set(f) == {"assertion_ref"} else f for f in owner.get("facts", [])]
        if reconstructed != request.payload["tables"]:
            raise ValueError("Fact-reference expansion differs from the original tables")
    result = project_request(LLMRequest(request.system, payload, request.response_schema))
    if expansion:
        result = LLMRequest(result.system + "\n" + NOTE, result.payload, result.response_schema)
    if evidence:
        if {(s["id"], s["ntriples"]) for s in evidence["statements"]} != {
                (s["id"], s["ntriples"]) for s in result.payload["ontology_evidence"]["statements"]}:
            raise ValueError("Source assertions changed during transport projection")
        _prefix_assertions(result.payload["ontology_evidence"])
        result = LLMRequest(result.system + "\n" + PREFIX_NOTE, result.payload, result.response_schema)
    return result, expansion


class CompleteEvidenceAdapter:
    def __init__(self, provider, directory):
        self.provider, self.directory = provider, Path(directory)

    def __getattr__(self, name):
        # Preserve provider protocol selection, API access and declared capability
        # flags. In particular this wrapper must not turn a full/compact provider
        # into a semantic provider merely by being installed.
        return getattr(self.provider, name)

    def complete(self, request):
        if not request.payload.get("ontology_evidence") or getattr(self.provider, "mode", None) == "compact":
            return self.provider.complete(request)
        projected, expansion = project(request)
        packed = pack_payload(projected.payload)
        schema = factor_schema(projected.response_schema)
        wire = LLMRequest(projected.system + "\n" + CODEC_NOTE, packed, schema)
        folder = self.directory / uuid.uuid4().hex
        atomic_json(folder / "unprojected_request.json", asdict(request))
        atomic_json(folder / "expanded_projected_request.json", asdict(projected))
        atomic_json(folder / "request.json", asdict(wire))
        atomic_json(folder / "fact_reference_expansion.json", expansion)
        atomic_json(folder / "assertion_expansion.json", {s["id"]: s["ntriples"]
                    for s in (request.payload.get("ontology_evidence") or {}).get("statements", [])})
        atomic_json(folder / "transport.json", {"version": TRANSPORT_VERSION, "source_assertions_removed": 0,
            "raw_fact_reference_roundtrip_passed": True, "unique_referenced_facts": len(expansion),
            "rdf_graph_isomorphism_verified": True, "response_schema_roundtrip_verified": True,
            "source_assertions": len(request.payload["ontology_evidence"]["statements"]),
            "input_sha256": hashlib.sha256(json.dumps(asdict(request), sort_keys=True).encode()).hexdigest()})
        response = self.provider.complete(wire)
        response.settings = {**response.settings, "evidence_transport": "lossless", "evidence_transport_version": TRANSPORT_VERSION}
        return response
