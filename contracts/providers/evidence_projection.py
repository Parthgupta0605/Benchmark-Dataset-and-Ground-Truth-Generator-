"""Opt-in source-complete prompt projection for verbose evidence bundles.

This changes transport only. The compiler still validates against the original
inventory. Full artifacts and unprojected requests must be retained by callers.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import uuid

from contracts.llm import LLMRequest
from contracts.registry import atomic_json

NOTE = """Transport projection evidence_refs_v1: ontology_evidence.statements retains
EVERY original N-Triples assertion, with its evidence ID and interpretation.
An evidence entry containing assertion_ref refers to that exact statement rather
than repeating its RDF terms and provenance text. Its evidence_id and owner remain
valid handles. Derived annotation/domain/range/constraint indexes are omitted from
column_semantics because all assertions and schema facts remain supplied; these
indexes are not additional OWL axioms. Mappings omit only duplicate canonical
identity and evidence-membership indexes. Full source artifacts are hash-bound.
No statement, hard constraint, target, generator or relationship is truncated.
Return the ordinary response schema, using the original supplied handles."""


def project_request(request):
    payload = deepcopy(request.payload)
    evidence = payload.get("ontology_evidence")
    if evidence is None:
        return request
    lookup = {s["ntriples"].removesuffix(" ."): s["id"] for s in evidence["statements"]}
    for i, fact in enumerate(payload.get("evidence", [])):
        source = fact.get("evidence", {}).get("source")
        # Only raw RDF annotation facts, never an executable/schema policy fact.
        if source in lookup and not fact.get("machine_enforced") and fact.get("evidence", {}).get("origin") == "ontology_explicit" and str(fact.get("predicate", "")).startswith(("http://", "https://")):
            payload["evidence"][i] = {k: deepcopy(v) for k, v in fact.items()
                if k in ("evidence_id", "owner_ref", "attribute_ref", "machine_enforced")}
            payload["evidence"][i]["assertion_ref"] = lookup[source]
    for column in evidence.get("column_semantics", []):
        for key in ("evidence_ids", "annotations", "constraints", "property_relations",
                    "declared_domains", "declared_ranges", "identifier_evidence", "related_object_roles"):
            column.pop(key, None)
    for mapping in evidence.get("mappings", []):
        for key in ("evidence_ids", "canonical_identity"):
            mapping.pop(key, None)
    payload["transport_projection"] = {"version": "evidence_refs_v1", "note": NOTE,
        "unprojected_request_sha256": hashlib.sha256(json.dumps(asdict(request), sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "source_assertions": len(evidence["statements"]), "source_assertions_removed": 0}
    return LLMRequest(request.system + "\n" + NOTE, payload, deepcopy(request.response_schema))


class EvidenceProjectionAdapter:
    mode = "semantic"

    def __init__(self, provider, directory):
        self.provider, self.directory = provider, Path(directory)

    def complete(self, request):
        folder = self.directory / uuid.uuid4().hex
        projected = project_request(request)
        atomic_json(folder / "unprojected_request.json", asdict(request))
        atomic_json(folder / "request.json", asdict(projected))
        return self.provider.complete(projected)
