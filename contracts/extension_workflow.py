"""Bounded propose -> independent review -> register -> resume orchestration.

The model authors the method and its intended binding. A trusted reviewer owns
fixtures/checks. Acceptance never bypasses the normal contract compiler/validator.
Core-system patches remain development-time proposals and are never applied here.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import uuid

from .capabilities import (CapabilityIntent, CapabilityRequest, ExtensionProposal, IntentSlot,
    ReuseConsidered, extension_request, persist_request, request_id, review_runtime_extension, validate_request)
from .catalog import generator_catalog
from .llm import LLMRequest
from .models import ContractRef, decode, json_schema
from .registry import atomic_json
from .semantic import SemanticDecision, SemanticError, compile_semantic, trusted_inventory


@dataclass
class ExtensionCompletion:
    proposal: ExtensionProposal
    decision: SemanticDecision
    reuse_considered: list[ReuseConsidered] = field(default_factory=list)


class ExtensionCoordinator:
    def __init__(self, provider, reviewer=None, *, max_extensions=3, repair_budget=0):
        if type(max_extensions) is not int or not 1 <= max_extensions <= 10:
            raise ValueError("Extension limit must be 1..10")
        if type(repair_budget) is not int or not 0 <= repair_budget <= 10:
            raise ValueError("Extension repair budget must be 0..10")
        self.repair_budget = repair_budget
        self.provider, self.reviewer, self.max_extensions = provider, reviewer, max_extensions
        self._events, self._attempts = {}, {}

    def resolve(self, registry, gap, payload, original, directory):
        previous = None
        for attempt in range(self.repair_budget + 1):
            trial = Path(directory) / f"proposal_{attempt}"
            try:
                return self._resolve_attempt(registry, gap, payload, original, trial, previous)
            except (ValueError, TypeError, KeyError) as exc:
                if isinstance(exc, SemanticError) and exc.code in ("method_pending", "extension_core_pending", "runtime_validator_missing"):
                    raise
                prior = trial / "response.txt"
                previous = {"errors": [str(exc)], "previous_response": prior.read_text(encoding="utf-8") if prior.exists() else None,
                    "instruction": "Repair the proposal and binding while preserving the intended law and source constraints; do not change the target."}
                atomic_json(trial / "proposal_rejection.json", previous)
                if attempt == self.repair_budget:
                    raise SemanticError("extension_proposal_invalid", str(exc), original["target"], pending=True) from exc

    def _resolve_attempt(self, registry, gap, payload, original, directory, repair=None):
        inventory = trusted_inventory(payload)
        gap = validate_request(gap, inventory)
        directory = Path(directory)
        record = persist_request(directory, gap, inventory=inventory)
        base = extension_request(gap, registry, source_context={"trusted_evidence": record["trusted_evidence"],
            "trusted_source_diagnostics": record["trusted_source_diagnostics"]})
        request = LLMRequest(base.system + "\nReturn ExtensionCompletion: proposal plus the concrete SemanticDecision that uses it on the original target. Supply raw generator parameters, a truthful family, parameter_bindings, pattern and rationale. Use the exact proposed method ID/version in that decision. Preserve source constraints, semantic sources and intended law. Choose explicit synthetic parameters when evidence is absent and label them as assumptions. Do not leave an implementable method as another unsupported decision. Do not return dataset rows or perform acceptance. Code must work in the documented restricted worker with only its allowed builtins/imports; no I/O, clocks, unseeded randomness, reflection or core edits. No identifier or attribute may begin with underscore, including helper names. MethodSpec.reproducibility must be EXACTLY entity_key_seed_method_version, without added prose. parameter_schema supports ONLY type, properties, required, additionalProperties, minimum, maximum, enum, items, minItems, maxItems, minLength, maxLength, description; do NOT use format or pattern there. Express date/pattern checks in implementation and decision.pattern instead. validation_conditions must identify meaningful testable output invariants, not claim acceptance.",
            {**base.payload, "table": payload["table"]["name"], "request_kind": "generator_extension",
                "original_decision": original,
                "extension_repair": repair,
                "worker_policy": {"allowed_imports": ["math","decimal","random","hashlib","datetime","re","string","fractions"],
                    "builtins": "str int float bool len range enumerate zip list dict set tuple min max sum abs round sorted isinstance ValueError TypeError Exception",
                    "limits": "256 MiB address space, 2s CPU, 5s wall per call, 1 MB output; bound work per chunk"}},
            json_schema(ExtensionCompletion))
        from .semantic import semantic_constraint_schema
        request.response_schema["properties"]["decision"]["properties"]["constraints"] = semantic_constraint_schema()
        request.system += ("\nThe generate(context, parameters, entity_keys) ABI returns a list of output records. "
            "context.inputs is a LIST of per-row dictionaries aligned with entity_keys, not a dictionary of input columns. "
            "Use context.seed and stable entity identity for randomness; respect context.contract_id for independent streams. "
            "decision.constraints may use only executable constraint keys advertised by its schema; "
            "put explanatory identity/type/null-policy statements in rationale or proposal preconditions.")
        atomic_json(directory / "llm_request.json", asdict(request))
        response = self.provider.complete(request)
        if len(response.text.encode()) > payload["policy"]["max_response_bytes"]:
            raise SemanticError("extension_response_size", "Extension response exceeds byte limit", original["target"], pending=True)
        (directory / "response.txt").write_text(response.text, encoding="utf-8")
        atomic_json(directory / "provider.json", {"model": response.model, "usage": response.usage})
        completion = decode(ExtensionCompletion, json.loads(response.text))
        enriched = replace(gap, proposal=completion.proposal,
            reuse_considered=completion.reuse_considered or gap.reuse_considered)
        validate_request(enriched, inventory)
        persist_request(directory, enriched, inventory=inventory)
        decision, proposal = completion.decision, completion.proposal
        if decision.target != original["target"]:
            raise SemanticError("extension_target", "Extension cannot change its target", original["target"], pending=True)
        if proposal.scope != "runtime_method":
            raise SemanticError("extension_core_pending", "Core-system proposal retained for development review", decision.target, pending=True)
        spec = proposal.method
        if spec.reproducibility != "entity_key_seed_method_version":
            raise ValueError("MethodSpec.reproducibility must equal entity_key_seed_method_version exactly")
        if decision.kind not in ("independent", "method") or (decision.method_id, decision.method_version) != (spec.id, spec.version):
            raise SemanticError("extension_binding", "Decision must use the proposed method ID/version", decision.target, pending=True)
        if decision.new_method is not None and asdict(decision.new_method) != asdict(spec):
            raise SemanticError("extension_binding", "Conflicting method implementations", decision.target, pending=True)
        if not decision.family or not spec.implementation:
            raise SemanticError("extension_binding", "Generator implementation and explicit law family required", decision.target, pending=True)
        from .method_builder import preflight
        from .validator import parameter_errors
        preflight(spec)
        errors = parameter_errors(decision.parameters, spec.parameter_schema)
        if errors:
            raise SemanticError("extension_parameters", "; ".join(errors), decision.target, pending=True)
        if self.reviewer is None:
            raise SemanticError("method_pending", "Proposal generated; independent review is required before resuming", decision.target, pending=True)
        review = self.reviewer(registry, enriched, completion, directory, payload)
        if review.get("disposition") == "rejected":
            raise ValueError("Independent method review rejected proposal: " + json.dumps(review))
        if review.get("disposition") not in ("accepted", "reused"):
            raise SemanticError("method_pending", review.get("reason", "Extension not accepted"), decision.target, pending=True)
        registered = registry.method(ContractRef(spec.id, spec.version))
        if registered is None or registered.state != "accepted" or asdict(registered.spec) != asdict(spec):
            raise SemanticError("method_pending", "Review did not register the exact proposed immutable method", decision.target, pending=True)
        missing = [name for name in spec.validation_conditions if name not in registry.runtime_checks]
        if missing:
            raise SemanticError("runtime_validator_missing", ", ".join(missing), decision.target, pending=True)
        # Persist the reusable generation metadata with this method's reviewed record.
        # Never mutate a previously accepted record: a reuser supplies its own decision.
        decision.new_method = None
        decision.capability = None
        decision.provenance_class = "model_hypothesis"
        result = {"target": decision.target, "request_id": request_id(enriched), "disposition": review["disposition"],
            "method": {"id": spec.id, "version": spec.version}, "implementation_hash": registered.implementation_hash,
            "decision": asdict(decision), "review": review, "proposal_model": response.model}
        atomic_json(directory / "resolution.json", result)
        return asdict(decision), result

    def compile(self, planner, bundle, table, payload, merged, model, run_dir):
        key = str(run_dir)
        events = self._events.setdefault(key, [])
        while True:
            try:
                # Direct proposed new_method is handled before compiler validation.
                pending = next((d for d in merged["decisions"] if d.get("new_method") and not
                    (planner.registry.method(ContractRef(d["new_method"]["id"], d["new_method"]["version"])) and
                     planner.registry.method(ContractRef(d["new_method"]["id"], d["new_method"]["version"])).state == "accepted")), None)
                if pending:
                    raise SemanticError("method_pending", "Proposed method requires extension review", pending["target"], pending=True)
                proposal, compiled = compile_semantic(payload, merged, model)
                proposal.planning["extensions"] = events
                compiled["extensions"] = events
                atomic_json(Path(run_dir) / "semantic-decisions-resolved.json", merged)
                return proposal, compiled
            except SemanticError as exc:
                if not exc.pending or exc.code not in ("unsupported_capability", "method_pending"):
                    raise
                original = next((d for d in merged["decisions"] if d["target"] == exc.target), None)
                attempts = self._attempts.get(key, 0)
                if original is None or attempts >= self.max_extensions:
                    raise
                inventory = trusted_inventory(payload)
                if any(s["attribute_ref"] not in inventory["attributes"] for s in original.get("sources", [])):
                    raise SemanticError("unknown_attribute", "Unknown extension input", exc.target)
                gap = exc.capability or (decode(CapabilityRequest, original["capability"]) if original.get("capability") else None)
                if gap is None:
                    gap = CapabilityRequest("generator", CapabilityIntent(original["rationale"],
                        [IntentSlot(s["attribute_ref"], inventory["attributes"][s["attribute_ref"]]["dtype"], s.get("role")) for s in original.get("sources", [])],
                        [IntentSlot(exc.target, inventory["attributes"][exc.target]["dtype"])], [], "declared target"), str(exc))
                attempts += 1
                self._attempts[key] = attempts
                directory = Path(run_dir) / "extensions" / f"{attempts:02d}"
                decision, event = self.resolve(planner.registry, gap, payload, original, directory)
                events.append(event)
                merged["decisions"] = [decision if d["target"] == exc.target else d for d in merged["decisions"]]
                # Newly accepted methods must be visible to the existing compiler now.
                payload["generator_catalog"] = generator_catalog(planner.registry)


class FileReviewGate:
    """A trusted developer supplies review.py + a hash-bound explicit receipt.

    This is not an LLM judging itself. Only the independently trusted reviewer
    may write the receipt and Python validators. No acceptance occurs on timeout.
    """
    def __init__(self, *, timeout=1800, poll_seconds=0.25):
        self.timeout, self.poll_seconds = timeout, poll_seconds

    def __call__(self, registry, gap, completion, directory, payload):
        directory = Path(directory)
        atomic_json(directory / "review_request.json", {"status": "awaiting_independent_review", "request": asdict(gap),
            "decision": asdict(completion.decision), "table": payload["table"], "hard_requirements": payload.get("hard_requirements", [])})
        started = time.monotonic()
        while not (directory / "review_receipt.json").exists():
            if time.monotonic() - started > self.timeout:
                return {"disposition": "pending_review", "reason": "Independent reviewer did not respond"}
            time.sleep(self.poll_seconds)
        receipt = json.loads((directory / "review_receipt.json").read_text(encoding="utf-8"))
        if receipt.get("disposition") != "review_for_acceptance":
            return {"disposition": "rejected", "reason": receipt.get("reason", "Reviewer declined proposed code")}
        source = (directory / receipt["source_file"]).resolve()
        if source.parent != directory.resolve() or hashlib.sha256(source.read_bytes()).hexdigest() != receipt["source_sha256"]:
            raise ValueError("Trusted review source hash/path mismatch")
        module_spec = importlib.util.spec_from_file_location("trusted_extension_review_" + uuid.uuid4().hex, source)
        module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
        return review_runtime_extension(registry, gap, module.fixtures, module.checks,
            reviewer=receipt["reviewer"], artifact_dir=directory, inventory=trusted_inventory(payload))
