"""Explicit file transport for externally dispatched model threads.

This adapter never supplies decisions or reviews a response. An external caller
receives the exact LLMRequest, authors response.txt, and records the thread's
receipt. The normal planner owns decoding, validation and bounded repairs.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import uuid

from contracts.llm import LLMResponse
from contracts.models import to_json
from contracts.registry import atomic_json


class FileQueueAdapter:
    mode = "semantic"

    def __init__(self, directory, *, model="codex-isolated-session-model", timeout=1800, poll_seconds=0.25):
        self.directory, self.model = Path(directory), model
        self.timeout, self.poll_seconds = timeout, poll_seconds
        self.counter = 0

    def complete(self, request):
        self.counter += 1
        payload = asdict(request)
        digest = hashlib.sha256(to_json(payload).encode()).hexdigest()
        directory = self.directory / (f"{self.counter:02d}_" + uuid.uuid4().hex[:12])
        atomic_json(directory / "request.json", payload)
        started = time.monotonic()
        atomic_json(directory / "state.json", {"status": "pending", "request_sha256": digest,
            "request_kind": request.payload.get("request_kind", "semantic_plan"),
            "table": request.payload["table"], "sequence": self.counter,
            "transport": "external isolated thread; no historical answers supplied"})
        try:
            while True:
                if (directory / "cancel").exists():
                    raise ValueError("External dispatch cancelled")
                response = directory / "response.txt"
                receipt = directory / "agent_receipt.json"
                if response.exists() and receipt.exists():
                    evidence = json.loads(receipt.read_text(encoding="utf-8"))
                    if evidence.get("request_sha256") != digest or evidence.get("fork_turns") != "none" or not evidence.get("agent_id"):
                        raise ValueError("Response receipt does not identify an isolated thread for this request")
                    current = json.loads((directory / "request.json").read_text(encoding="utf-8"))
                    if hashlib.sha256(to_json(current).encode()).hexdigest() != digest:
                        raise ValueError("Dispatched request was modified")
                    text = response.read_text(encoding="utf-8")
                    if len(text.encode()) > 2_000_000:
                        raise ValueError("External response exceeds byte limit")
                    elapsed = time.monotonic() - started
                    atomic_json(directory / "state.json", {"status": "received", "request_sha256": digest,
                        "response_sha256": hashlib.sha256(text.encode()).hexdigest(), "response_bytes": len(text.encode()),
                        "table": request.payload["table"], "sequence": self.counter,
                        "agent_id": evidence["agent_id"], "fork_turns": "none",
                        "request_wait_seconds": elapsed, "latency_scope": "dispatch/file/tools/coordination plus model; not pure inference"})
                    return LLMResponse(text, self.model, {"api_calls": 0, "external_model_responses": 1,
                        "input_tokens": None, "output_tokens": None, "response_bytes": len(text.encode())}, {})
                if time.monotonic() - started > self.timeout:
                    raise TimeoutError("External model response not received before deadline")
                time.sleep(self.poll_seconds)
        except Exception as exc:
            atomic_json(directory / "state.json", {"status": "transport_failed", "table": request.payload["table"],
                "request_sha256": digest, "error_type": type(exc).__name__})
            raise
