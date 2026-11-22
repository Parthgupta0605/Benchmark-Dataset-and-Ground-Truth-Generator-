from dataclasses import asdict
from pathlib import Path
import json
from contracts import Planner, Registry, install_builtins
from contracts.llm import LLMRequest
from contracts.providers.evidence_projection import project_request
from contracts.semantic import SEMANTIC_PROMPT, semantic_context, semantic_schema
from scripts.run_pipeline import load_pipeline_inputs


def test_projection_keeps_every_assertion_and_enforced_fact_without_mutation(tmp_path):
    _, bundle, _, _ = load_pipeline_inputs(Path('examples/generalization/retail_inventory_final.owl'))
    registry = Registry(); install_builtins(registry)
    planner = Planner(registry, None, tmp_path, planning_mode='semantic')
    for table in bundle.tables:
        payload = planner._payload(bundle, table)
        original = LLMRequest(SEMANTIC_PROMPT, semantic_context(payload), semantic_schema(payload))
        before = asdict(original)
        projected = project_request(original)
        assert asdict(original) == before
        assert projected.response_schema == original.response_schema
        assert projected.payload['ontology_evidence']['statements'] == original.payload['ontology_evidence']['statements']
        assert len(projected.payload['ontology_evidence']['statements']) == 140
        ids = {s['id'] for s in projected.payload['ontology_evidence']['statements']}
        for old, new in zip(original.payload['evidence'], projected.payload['evidence']):
            if 'assertion_ref' in new:
                assert new['assertion_ref'] in ids
                assert new['evidence_id'] == old['evidence_id']
                assert not old['machine_enforced']
            else:
                assert old == new
        for key in ('targets', 'attributes', 'relations', 'requirements', 'generators', 'shared_uses'):
            assert projected.payload[key] == original.payload[key]
        budget = len((projected.system + json.dumps(projected.payload,ensure_ascii=False) + json.dumps(projected.response_schema,ensure_ascii=False)).encode())
        assert budget + 4096 < 196608


def test_legacy_request_unchanged():
    request = LLMRequest('system', {'table':'X'}, {'type':'object'})
    assert project_request(request) is request


def test_generator_extension_request_is_unchanged():
    request=LLMRequest('system', {'request_kind':'generator_extension','trusted_evidence':[]}, {})
    assert project_request(request) is request
