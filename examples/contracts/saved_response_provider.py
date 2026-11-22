"""Replay saved assistant-authored proposals; makes no model/API calls.

Used for inspecting a real schema -> contract -> validation run before selecting
a live provider. The input fingerprint prevents replay against another schema.
"""
import hashlib
import json
import os
from pathlib import Path

from contracts.llm import LLMResponse
from contracts.models import to_json
from contracts.planner import artifact_name


def input_fingerprint(payload):
    names = ("table", "ontology", "policy", "relationships", "related_tables", "table_inventory", "versions")
    context = {name: payload[name] for name in names}
    catalog = payload["generator_catalog"]
    # Accepted methods can grow during a replay as implementations are checked.
    # Their references/content are validated by the planner; the type policy is fixed.
    context["catalog_policy"] = {name: catalog[name] for name in ("version", "type_policy", "extensible")}
    return hashlib.sha256(to_json(context).encode()).hexdigest()


class SavedResponseProvider:
    def __init__(self, directory):
        self.directory = Path(directory)

    def complete(self, request):
        table_id = request.payload["table"]["id"]
        packet = json.loads((self.directory / (artifact_name(table_id) + ".json")).read_text(encoding="utf-8"))
        if packet["input_fingerprint"] != input_fingerprint(request.payload):
            raise ValueError("Saved proposal belongs to different schema/ontology/policy inputs")
        if packet["response"]["table_id"] != table_id:
            raise ValueError("Saved proposal table does not match request")
        return LLMResponse(to_json(packet["response"]), "offline-assistant-authored",
            usage={"api_calls": 0, "source": "current-chat proposal replay", "tokens": "not measured"})


def make_provider():
    return SavedResponseProvider(os.environ.get("CONTRACT_RESPONSE_DIR", "contract_runs/paper_fig1/responses"))
