import copy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from contracts import Planner, Registry, install_builtins
from contracts.demo import demo_bundle, reviewed_response
from contracts.llm import build_request
from contracts.models import decode
from contracts.providers.ollama import OllamaAdapter
from contracts.providers.profile import apply_profile
from contracts.required_variations import select_required_variations
from examples.contracts.population_scan import fixture


ROOT = Path(__file__).resolve().parents[1]


def test_full_profile_and_explicit_override():
    args = SimpleNamespace(profile=ROOT / "configs/pragya_qwen38.json", model="old", num_ctx=8192)
    apply_profile(args, ["--profile", str(args.profile), "--num-ctx", "8192"])
    assert args.model == "qwen3.8:27b-bf16" and args.mode == "full" and args.num_ctx == 8192
    assert args.temperature == 0.7 and args.thinking is False
    assert args.num_thread == 8


def test_full_transport_preserves_structured_request_and_sampling(tmp_path):
    registry = Registry()
    install_builtins(registry)
    request = build_request(Planner(registry, None, tmp_path)._payload(demo_bundle(), demo_bundle().tables[0]))
    class Stub(OllamaAdapter):
        def api(self, path, data=None):
            self.sent = data
            return {"model": "qwen3.8:27b-bf16", "message": {"content": json.dumps(asdict(reviewed_response(request)))}, "done_reason": "stop"}
    provider = Stub("qwen3.8:27b-bf16", mode="full", temperature=.7, top_p=.8, presence_penalty=1.5, num_ctx=32768, max_tokens=12288, trace_dir=tmp_path / "calls", num_thread=8)
    response = provider.complete(request)
    assert response.usage["api_calls"] == 1
    assert json.loads(response.text)["table_id"] == request.payload["table"]["id"]
    assert provider.sent["format"] == request.response_schema
    assert json.loads(provider.sent["messages"][1]["content"])["response_schema"] == request.response_schema
    assert provider.sent["options"]["presence_penalty"] == 1.5
    assert provider.sent["options"]["num_thread"] == 8
    assert provider.sent["options"]["temperature"] == .7 and not provider.sent["think"]
    assert len(list((tmp_path / "calls").glob("*.json"))) == 1


def test_required_unit_selection_never_invents_variants():
    bundle, results, registry = fixture()
    before = asdict(registry.data)
    rule = {"id": "weight", "column_id": "transaction.weight", "hard": True, "kind": "visible_unit",
        "parameters": {"visible_unit": "lb", "tolerance": "0.0005"}, "evidence": {"origin": "schema_explicit", "source": "test"}}
    scenario, selected = select_required_variations(bundle, results, registry, {}, {"requirements": [rule]})
    assert scenario["variations"]["transaction.weight"] == "pounds"
    assert len(selected) == 1 and asdict(registry.data) == before
    rule["parameters"]["visible_unit"] = "F"
    scenario, selected = select_required_variations(bundle, results, registry, {}, {"requirements": [rule]})
    assert not selected and not scenario.get("variations")


def test_full_planner_exposes_parent_canonical_ids(tmp_path):
    from contracts.registry import contract_id
    bundle = demo_bundle()
    registry = Registry()
    install_builtins(registry)
    payload = Planner(registry, None, tmp_path)._payload(bundle, bundle.tables[1])
    person = next(t for t in payload["table_inventory"] if t["id"] == "persons")
    for original, supplied in zip(bundle.tables[0].columns, person["columns"]):
        assert supplied["canonical_contract"]["id"] == contract_id(original.identity)
