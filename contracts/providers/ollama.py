"""Ollama HTTP provider, with compact per-attribute decisions for small models."""
import json
import math
import os
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from contracts.decisions import DECISION_PROMPT, assemble_proposal, decision_context, decision_schema
from contracts.llm import ContextBudgetError, LLMResponse
from contracts.models import to_json
from contracts.registry import atomic_json

DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def _compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class OllamaAdapter:
    supports_evidence_transport = True

    def __init__(self, model=DEFAULT_MODEL, base_url="http://127.0.0.1:11434", *,
                 num_ctx=4096, max_tokens=1536, timeout=300, seed=42, mode="compact", trace_dir=None,
                 temperature=0, top_p=None, presence_penalty=None, thinking=False, num_thread=None):
        if mode not in ("compact", "full", "semantic", "shared") or num_ctx < 512 or max_tokens < 1 or timeout <= 0:
            raise ValueError("Invalid Ollama configuration")
        self.model, self.base_url = model, base_url.rstrip("/")
        self.num_ctx, self.max_tokens, self.timeout, self.seed = num_ctx, max_tokens, timeout, seed
        self.mode, self.trace_dir = mode, Path(trace_dir) if trace_dir else None
        if not math.isfinite(temperature) or not 0 <= temperature <= 2 or (top_p is not None and not 0 < top_p <= 1) or (presence_penalty is not None and (not math.isfinite(presence_penalty) or not -2 <= presence_penalty <= 2)):
            raise ValueError("Invalid model sampling settings")
        self.temperature, self.top_p, self.presence_penalty, self.thinking = temperature, top_p, presence_penalty, thinking
        if num_thread is not None and (type(num_thread) is not int or num_thread < 1):
            raise ValueError("num_thread must be a positive integer")
        self.num_thread = num_thread

    def api(self, path, data=None):
        request = Request(self.base_url + path, data=None if data is None else _compact_json(data).encode("utf-8"),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            # Do not expose configured URLs/auth or arbitrary HTTP exception bodies.
            raise RuntimeError(f"Ollama HTTP {exc.code}; check the local service and model name") from None

    def _chat(self, system, payload, schema):
        user_message = _compact_json(payload)
        if payload.get("ontology_evidence") is not None:
            # Explicitly prefer refusal over server-side silent context clipping.
            # Count the message text and the schema in their transmitted encoding.
            input_bytes = len((system + user_message + _compact_json(schema)).encode("utf-8"))
            if input_bytes + self.max_tokens > self.num_ctx:
                error = ContextBudgetError(input_bytes, self.max_tokens, self.num_ctx)
                if self.trace_dir:
                    atomic_json(self.trace_dir / (uuid.uuid4().hex + "-context-budget.json"), error.diagnostic)
                raise error
        body = {"model": self.model, "messages": [{"role": "system", "content": system},
            {"role": "user", "content": user_message}],
            "format": schema, "stream": False, "think": self.thinking, "keep_alive": "5m",
            "options": {"num_ctx": self.num_ctx, "num_predict": self.max_tokens, "temperature": self.temperature, "seed": self.seed}}
        if self.top_p is not None:
            body["options"]["top_p"] = self.top_p
        if self.presence_penalty is not None:
            body["options"]["presence_penalty"] = self.presence_penalty
        if self.num_thread is not None:
            body["options"]["num_thread"] = self.num_thread
        started = time.monotonic()
        response = self.api("/api/chat", body)
        if self.trace_dir:
            atomic_json(self.trace_dir / (uuid.uuid4().hex + ".json"),
                {"request": body, "response": response, "latency_seconds": time.monotonic() - started})
        content = response.get("message", {}).get("content", "")
        if not content.strip():
            raise ValueError("Ollama returned empty content")
        if response.get("done_reason") == "length":
            # Preserve raw output for the planner's bounded repair path.
            return content, response
        return content, response

    def complete(self, request):
        responses = []
        if self.mode in ("full", "semantic", "shared"):
            visible_payload = {**request.payload, "response_schema": request.response_schema} if self.mode == "full" else request.payload
            text, response = self._chat(request.system, visible_payload, request.response_schema)
            responses.append(response)
        else:
            decisions, seen = {}, set()
            fixed = {d["id"] for d in request.payload["fixed_definitions"]}
            for column in request.payload["table"]["columns"]:
                id = request.payload["expected_contract_ids"].get(column["id"])
                if id in fixed or id in seen or ((column["primary_key"] or column["foreign_table"]) and column["dtype"] == "integer"):
                    continue
                seen.add(id)
                raw, response = self._chat(DECISION_PROMPT, decision_context(request.payload, column), decision_schema(request.payload, column))
                responses.append(response)
                try:
                    decisions[column["id"]] = json.loads(raw)
                except ValueError:
                    decisions[column["id"]] = {"invalid_raw_response": raw}
            try:
                text = to_json(assemble_proposal(request.payload, decisions, self.model))
            except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
                text = json.dumps({"assembly_error": str(exc), "decisions": decisions})
        usage = {"provider": "ollama", "mode": self.mode, "api_calls": len(responses),
            "input_tokens": sum(r.get("prompt_eval_count", 0) for r in responses),
            "output_tokens": sum(r.get("eval_count", 0) for r in responses), "num_ctx": self.num_ctx,
            "generation_seconds": sum(r.get("eval_duration", 0) for r in responses) / 1e9}
        return LLMResponse(text, responses[-1].get("model", self.model) if responses else self.model,
            usage, {"temperature": self.temperature, "top_p": self.top_p, "presence_penalty": self.presence_penalty,
                    "thinking": self.thinking, "max_tokens": self.max_tokens, "seed": self.seed,
                    "num_thread": self.num_thread})


def make_provider():
    return OllamaAdapter(os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL), os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        num_ctx=int(os.environ.get("OLLAMA_NUM_CTX", "4096")), max_tokens=int(os.environ.get("OLLAMA_MAX_TOKENS", "1536")),
        timeout=float(os.environ.get("OLLAMA_TIMEOUT", "300")), mode=os.environ.get("OLLAMA_MODE", "compact"),
        trace_dir=os.environ.get("OLLAMA_TRACE_DIR"))
