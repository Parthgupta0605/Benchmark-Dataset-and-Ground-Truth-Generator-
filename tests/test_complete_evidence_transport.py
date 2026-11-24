"""Production transport must preserve source meaning and the output protocol."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from rdflib import Graph
from rdflib.compare import isomorphic

from contracts import Planner, Registry, install_builtins
from contracts.llm import ContextBudgetError, LLMRequest, LLMResponse
from contracts.providers.complete_evidence import CompleteEvidenceAdapter
from contracts.providers.ollama import OllamaAdapter
from contracts.providers.wire_codec import factor_schema, pack_payload, unpack_payload, POOL
from scripts.run_pipeline import load_pipeline_inputs
from scripts.pipeline_options import model_transport
from types import SimpleNamespace


class StubOllama(OllamaAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = []

    def api(self, path, data=None):
        self.calls.append((path, data))
        return {"model": self.model, "message": {"content": "{}"}, "done_reason": "stop"}


@pytest.fixture(scope="module")
def retail_request(tmp_path_factory):
    source = Path(__file__).resolve().parents[1] / "ontologies/btp_retail_shared_planner_v3.owl"
    _, bundle, _, _ = load_pipeline_inputs(source)
    class Captured(Exception):
        pass
    class Capture:
        mode = "semantic"
        def complete(self, request):
            self.request = request
            raise Captured()
    provider = Capture()
    registry = Registry(); install_builtins(registry)
    planner = Planner(registry, provider, tmp_path_factory.mktemp("retail-request"), planning_mode="shared",
                      population_hints={"default_rows": 100, "row_counts": {table.name: 100 for table in bundle.tables}})
    with pytest.raises(Captured):
        planner.plan_shared(bundle)
    return provider.request


def test_real_retail_request_reaches_provider_without_relaxing_budget_or_losing_rdf(retail_request, tmp_path):
    original = asdict(retail_request)
    provider = StubOllama(mode="semantic", num_ctx=262144, max_tokens=16384)
    with pytest.raises(ContextBudgetError):
        provider.complete(retail_request)
    assert not provider.calls
    adapter = CompleteEvidenceAdapter(provider, tmp_path / "projection")
    response = adapter.complete(retail_request)
    assert asdict(retail_request) == original and len(provider.calls) == 1
    assert response.settings["evidence_transport"] == "lossless" and adapter.mode == "semantic"
    body = provider.calls[0][1]
    assert body["options"]["num_ctx"] == 262144 and body["options"]["num_predict"] == 16384
    logical = unpack_payload(json.loads(body["messages"][1]["content"]))
    evidence = logical["ontology_evidence"]
    assert len(evidence["statements"]) == len(retail_request.payload["ontology_evidence"]["statements"]) == 340
    assert {s["id"] for s in evidence["statements"]} == {s["id"] for s in retail_request.payload["ontology_evidence"]["statements"]}
    declarations = "\n".join("@prefix " + prefix + ": <" + iri + "> ." for prefix, iri in evidence["assertion_prefixes"].items())
    before = Graph().parse(data="\n".join(s["ntriples"] for s in retail_request.payload["ontology_evidence"]["statements"]), format="turtle")
    after = Graph().parse(data=declarations + "\n" + "\n".join(s["turtle"] for s in evidence["statements"]), format="turtle")
    assert isomorphic(before, after)
    assert logical["attribute_handles"] == retail_request.payload["attribute_handles"]
    assert logical["structural_joins"] == retail_request.payload["structural_joins"]
    assert logical["population_hints"] == retail_request.payload["population_hints"]
    folder, = (tmp_path / "projection").iterdir()
    expansion = json.loads((folder / "fact_reference_expansion.json").read_text(encoding="utf-8"))
    tables = deepcopy(logical["tables"])
    for table in tables:
        for owner in [table, *table["columns"]]:
            owner["facts"] = [expansion[f["assertion_ref"]] if set(f) == {"assertion_ref"} else f for f in owner.get("facts", [])]
    assert tables == retail_request.payload["tables"]
    assert json.loads((folder / "unprojected_request.json").read_text(encoding="utf-8")) == original
    transport = json.loads((folder / "transport.json").read_text(encoding="utf-8"))
    assert transport["rdf_graph_isomorphism_verified"] and transport["response_schema_roundtrip_verified"]


def test_codec_roundtrip_protects_targets_literals_and_reference_like_strings():
    target = "An unseen table.A deliberately long target column"
    payload = {"attribute_handles": [target], "literal": "~s0", "rows": [
        {"target": target, "note": "A repeated long annotation with an <IRI> in literal text", "n": n} for n in range(5)]}
    before = deepcopy(payload)
    packed = pack_payload(payload)
    assert unpack_payload(packed) == payload == before
    assert target not in packed[POOL].values()
    assert packed["literal"] == "~s0" and packed["__wire_codec__"]["string_prefix"] != "~s"


def test_schema_factoring_preserves_validation_and_does_not_factor_instance_values():
    leaf = {"type": "object", "properties": {"value": {"type": "string", "enum": ["x", "y"]}, "count": {"type": "integer", "minimum": 0}},
            "required": ["value", "count"], "additionalProperties": False}
    schema = {"type": "object", "properties": {"a": leaf, "b": leaf,
        "literal": {"enum": [{"$ref": "an instance value, not a schema reference"}]}}, "required": ["a", "b"], "additionalProperties": False}
    before = deepcopy(schema)
    factored = factor_schema(schema)
    assert "$defs" in factored and schema == before
    assert factored["properties"]["literal"] == schema["properties"]["literal"]
    samples = [{"a": {"value": "x", "count": 1}, "b": {"value": "y", "count": 0}},
               {"a": {"value": "z", "count": 1}, "b": {"value": "y", "count": 0}},
               {"a": {"value": "x", "count": -1}, "b": {"value": "y", "count": 0}}, {}]
    assert [Draft202012Validator(schema).is_valid(value) for value in samples] == [Draft202012Validator(factored).is_valid(value) for value in samples]


def test_preexisting_schema_references_and_identifier_scopes_are_not_relocated():
    schema = {"$id": "https://example.test/root", "$defs": {"node": {"type": "string"}}, "properties": {"a": {"$ref": "#/$defs/node"}}}
    result = factor_schema(schema)
    assert result == schema and result is not schema


def test_factoring_preserves_root_local_recursive_expression_references():
    from contracts.expressions import numeric_expression_schema
    expression, definitions = numeric_expression_schema(["T.x"])
    definitions["w0"] = {"const": "existing definition"}
    leaf = {"type": "object", "properties": {"expression": expression, "rationale": {"type": "string"}},
            "required": ["expression", "rationale"], "additionalProperties": False}
    schema = {"type": "object", "$defs": definitions,
              "properties": {"a": leaf, "b": leaf, "existing": {"$ref": "#/$defs/w0"}}}
    factored = factor_schema(schema)
    assert len(factored["$defs"]) > len(definitions)
    assert factored["$defs"]["w0"] == definitions["w0"]
    valid = {"op": "add", "args": [{"column": "T.x"}, {"op": "multiply", "args": [2, 3]}]}
    invalid = {"op": "add", "args": [{"column": "T.x"}, {"op": "*", "args": []}]}
    for expr, expected in ((valid, True), (invalid, False)):
        datum = {"a": {"expression": expr, "rationale": "Arithmetic rule"}, "existing": "existing definition"}
        assert Draft202012Validator(schema).is_valid(datum) == Draft202012Validator(factored).is_valid(datum) == expected


@pytest.mark.parametrize("mode", ["semantic", "full", "compact"])
def test_requests_without_ontology_evidence_pass_through_unmodified(tmp_path, mode):
    class Spy:
        def __init__(self):
            self.mode = mode
            self.allow_legacy_shared_plans = True
        def complete(self, request):
            self.request = request
            return LLMResponse("{}", "mechanical-test")
    provider = Spy(); adapter = CompleteEvidenceAdapter(provider, tmp_path / "projection")
    request = LLMRequest("system", {"request_kind": "generator_extension"}, {})
    adapter.complete(request)
    assert provider.request is request and adapter.mode == mode and adapter.allow_legacy_shared_plans
    assert not (tmp_path / "projection").exists()


def test_public_transport_option_selects_the_tracked_adapter(tmp_path):
    provider = StubOllama(mode="semantic")
    args = SimpleNamespace(evidence_transport="lossless", out=tmp_path)
    assert isinstance(model_transport(provider, args), CompleteEvidenceAdapter)
    args.evidence_transport = "off"
    assert model_transport(provider, args) is provider


def test_shared_profile_supports_explicit_transport_override():
    from contracts.providers.profile import apply_profile
    profile = Path(__file__).resolve().parents[1] / "configs/pragya_qwen38_shared.example.json"
    args = SimpleNamespace(profile=profile, evidence_transport="off")
    apply_profile(args, ["--profile", str(profile), "--evidence-transport", "off"])
    assert args.mode == "shared" and args.num_ctx == 262144 and args.evidence_transport == "off"


def test_custom_decision_factories_keep_their_logical_request_interface(tmp_path):
    class LocalDecisionProvider:
        mode = "full"
    provider = LocalDecisionProvider()
    args = SimpleNamespace(evidence_transport="lossless", out=tmp_path, provider="local:factory")
    assert model_transport(provider, args) is provider
    provider.supports_evidence_transport = True
    assert isinstance(model_transport(provider, args), CompleteEvidenceAdapter)


def test_public_pipeline_uses_wire_transport_and_populates_from_original_response_format(tmp_path, monkeypatch):
    from contracts.semantic import SemanticDecision, SemanticPlan
    from scripts import run_pipeline
    source = tmp_path / "source.ttl"
    source.write_text('''@prefix : <urn:wire-test:> .
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        :Record a owl:Class .
        :name a owl:DatatypeProperty; rdfs:domain :Record; rdfs:range xsd:string .
        :number a owl:DatatypeProperty; rdfs:domain :Record; rdfs:range xsd:integer .''')
    observed = []
    class MechanicalServer(OllamaAdapter):
        def api(self, path, data=None):
            if path == "/api/version":
                return {"version": "offline-test"}
            if path == "/api/tags":
                return {"models": [{"name": self.model}]}
            assert path == "/api/chat"
            wire = json.loads(data["messages"][1]["content"])
            observed.append(wire)
            logical = unpack_payload(wire)
            attributes = {a["attribute_ref"]: a for a in logical["attributes"]}
            decisions = []
            for target in logical["targets"]:
                if target["canonical_law"] != "needs_decision":
                    continue
                dtype = attributes[target["target"]]["dtype"]
                method, params = ("synthetic_name", {"prefix": "Offline"}) if dtype == "string" else ("sample_integer", {"min": 1, "max": 9})
                decisions.append(SemanticDecision(target["target"], "independent", "Mechanical offline transport test, not model inference.", method, parameters=params))
            return {"model": self.model, "message": {"content": json.dumps(asdict(SemanticPlan(decisions)))}, "done_reason": "stop"}
    monkeypatch.setattr(run_pipeline, "OllamaAdapter", MechanicalServer)
    out = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["run_pipeline", "--ontology", str(source), "--out", str(out),
        "--model", "offline-wire-test", "--mode", "semantic", "--num-ctx", "65536", "--rows", "3", "--assurance", "off"])
    assert run_pipeline.main() == 0
    assert observed and all("__wire_codec__" in wire for wire in observed)
    report = json.loads((out / "pipeline_report.json").read_text())
    assert report["population"]["total_rows"] == 3 and report["status"] == "complete"
    assert list((out / "prompt_projection").glob("*/request.json"))
    assert (out / "generated_contract.json").exists() and list((out / "population/tables").glob("*.csv"))
