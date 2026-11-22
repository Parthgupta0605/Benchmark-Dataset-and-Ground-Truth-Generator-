import copy
import json
from dataclasses import asdict

import pytest

from contracts.demo import demo_bundle, reviewed_response
from contracts.llm import build_request
from contracts.planner import Planner
from contracts.registry import Registry, atomic_json, install_builtins
from examples.contracts.saved_response_provider import SavedResponseProvider, input_fingerprint


def saved_request(tmp_path):
    registry = Registry()
    install_builtins(registry)
    bundle = demo_bundle()
    request = build_request(Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[0]))
    proposal = reviewed_response(request)
    atomic_json(tmp_path / "persons.json", {"input_fingerprint": input_fingerprint(request.payload),
                                          "response": asdict(proposal)})
    return request, proposal


def test_saved_response_is_explicitly_offline(tmp_path):
    request, proposal = saved_request(tmp_path)
    response = SavedResponseProvider(tmp_path).complete(request)
    assert json.loads(response.text) == asdict(proposal)
    assert response.model == "offline-assistant-authored"
    assert response.usage["api_calls"] == 0


def test_saved_response_rejects_different_ontology_or_policy(tmp_path):
    request, _ = saved_request(tmp_path)
    for key in ("ontology", "policy"):
        changed = copy.deepcopy(request)
        changed.payload[key]["content_hash" if key == "ontology" else "locale"] = "changed"
        with pytest.raises(ValueError, match="different schema/ontology/policy"):
            SavedResponseProvider(tmp_path).complete(changed)


def test_saved_response_rejects_wrong_response_table(tmp_path):
    request, proposal = saved_request(tmp_path)
    proposal.table_id = "accounts"
    atomic_json(tmp_path / "persons.json", {"input_fingerprint": input_fingerprint(request.payload),
                                          "response": asdict(proposal)})
    with pytest.raises(ValueError, match="table does not match"):
        SavedResponseProvider(tmp_path).complete(request)
