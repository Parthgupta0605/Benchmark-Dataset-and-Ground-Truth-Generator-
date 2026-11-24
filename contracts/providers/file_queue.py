"""Explicit file transport for externally dispatched model threads.

This adapter never supplies decisions or reviews a response. An external caller
receives the exact LLMRequest, authors response.txt, and records the thread's
receipt. The normal planner owns decoding, validation and bounded repairs.
"""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from contracts.llm import LLMResponse
from contracts.models import to_json
from contracts.registry import atomic_json


class FileQueueAdapter:
    mode = "semantic"
    supports_evidence_transport = True

    def __init__(self, directory, *, model="codex-isolated-session-model", timeout=1800, poll_seconds=0.25,
                 allow_relay=False, mode="semantic"):
        self.directory, self.model = Path(directory), model
        self.timeout, self.poll_seconds = timeout, poll_seconds
        self.allow_relay = allow_relay
        self.mode = mode
        self.counter = 0

    def _isolated_response(self, text, receipt, digest):
        if (receipt.get("request_sha256") != digest or receipt.get("fork_turns") != "none"
                or not receipt.get("agent_id")):
            raise ValueError("Response receipt does not identify an isolated thread for this request")
        if "response_sha256" in receipt and receipt["response_sha256"] != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("Isolated response does not match its receipt")
        usage = {"api_calls": 0, "external_model_responses": 1, "input_tokens": None, "output_tokens": None,
                 "response_bytes": len(text.encode())}
        return LLMResponse(text, self.model, usage), {"agent_id": receipt["agent_id"], "fork_turns": "none"}

    def _relay_response(self, reply, digest):
        if reply.get("request_sha256") != digest:
            raise ValueError("Relayed response does not match its request")
        if "error" in reply:
            raise RuntimeError("External model provider failed: " + reply["error"])
        if "receipt" in reply:
            receipt = reply["receipt"]
            if "response_sha256" not in receipt:
                raise ValueError("A relayed isolated receipt must include the response hash")
            return self._isolated_response(reply["text"], receipt, digest)
        response = LLMResponse(**reply["response"])
        response.usage = {**response.usage, "external_model_responses": 1}
        return response, {"response_origin": "external_relay", "model": response.model}

    def complete(self, request):
        self.counter += 1
        payload = asdict(request)
        digest = hashlib.sha256(to_json(payload).encode()).hexdigest()
        table = request.payload.get("table", "dataset-wide")
        kind = request.payload.get("request_kind", "shared_plan" if "tables" in request.payload else "semantic_plan")
        directory = self.directory / (f"{self.counter:02d}_" + uuid.uuid4().hex[:12])
        atomic_json(directory / "request.json", payload)
        started = time.monotonic()
        atomic_json(directory / "state.json", {"status": "pending", "request_sha256": digest,
            "request_kind": kind, "table": table, "sequence": self.counter,
            "transport": "external model relay" if self.allow_relay else "external isolated thread; no historical answers supplied"})
        if self.allow_relay:
            atomic_json(self.directory / "current.json", {"slot": directory.name})
        try:
            while True:
                if (directory / "cancel").exists():
                    raise ValueError("External dispatch cancelled")
                response = directory / "response.txt"
                receipt = directory / "agent_receipt.json"
                relay = directory / "relay_reply.json"
                if self.allow_relay and relay.is_file():
                    result, provenance = self._relay_response(json.loads(relay.read_text(encoding="utf-8")), digest)
                elif not self.allow_relay and response.exists() and receipt.exists():
                    result, provenance = self._isolated_response(response.read_text(encoding="utf-8"),
                        json.loads(receipt.read_text(encoding="utf-8")), digest)
                else:
                    result = None
                if result is not None:
                    current = json.loads((directory / "request.json").read_text(encoding="utf-8"))
                    if hashlib.sha256(to_json(current).encode()).hexdigest() != digest:
                        raise ValueError("Dispatched request was modified")
                    raw = result.text.encode()
                    if len(raw) > 2_000_000:
                        raise ValueError("External response exceeds byte limit")
                    if self.allow_relay:
                        response.write_bytes(raw)
                    elapsed = time.monotonic() - started
                    atomic_json(directory / "state.json", {"status": "received", "request_sha256": digest,
                        "response_sha256": hashlib.sha256(raw).hexdigest(), "response_bytes": len(raw),
                        "request_kind": kind, "table": table, "sequence": self.counter,
                        **provenance,
                        "request_wait_seconds": elapsed, "latency_scope": "dispatch/file/tools/coordination plus model; not pure inference"})
                    return result
                if time.monotonic() - started > self.timeout:
                    raise TimeoutError("External model response not received before deadline")
                time.sleep(self.poll_seconds)
        except Exception as exc:
            atomic_json(directory / "state.json", {"status": "transport_failed", "table": table, "request_kind": kind,
                "request_sha256": digest, "error_type": type(exc).__name__})
            raise


def make_relay_provider():
    """Provider factory for a PBS worker. The model itself runs in the relay client."""
    return FileQueueAdapter(os.environ["LAKEGEN_MODEL_QUEUE"],
                            timeout=float(os.environ["LAKEGEN_MODEL_RESPONSE_TIMEOUT"]), allow_relay=True,
                            mode=os.environ["LAKEGEN_MODEL_MODE"])
