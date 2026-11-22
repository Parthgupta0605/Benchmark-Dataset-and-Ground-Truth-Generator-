"""Registry-first planning, bounded repairs, provider-independent caching/reporting."""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .llm import PROMPT_VERSION, build_request
from .catalog import generator_catalog
from .models import (INTERFACE_VERSION, PROTOTYPE_TYPES, VALIDATOR_VERSION, ContractRef, GenerationPolicy,
                     InputBundle, Issue, PlanResult, Proposal, ValidationReport, decode, to_json)
from .registry import Registry, atomic_json, contract_id
from .validator import validate


def preview_contracts(proposal, registry, report):
    """Check actual values from already accepted generators before committing plans."""
    if not report.executable:
        return report
    from .method_builder import sample_attribute
    staged = Registry()
    staged.runtime_checks = dict(registry.runtime_checks)
    staged.vocabulary_cache = dict(registry.vocabulary_cache)
    staged.data = decode(type(registry.data), asdict(registry.data))
    for definition in proposal.definitions:
        staged.add_contract(definition)
    for definition in proposal.definitions:
        method = staged.method(definition.method) if definition.method else None
        if not method or method.state != "accepted" or method.spec.inputs:
            continue
        try:
            # One distinct entity avoids imposing a runtime population size on
            # unique finite domains. Repeat identity still checks stable rendering.
            sample_attribute(staged, ContractRef(definition.id, definition.version), [1, 1], seed=17)
        except (ValueError, TypeError, ArithmeticError, KeyError) as exc:
            return ValidationReport("failed", report.issues + [Issue("sample_check", definition.id + ": " + str(exc))], report.execution_order, False)
    return report


def artifact_name(identifier):
    # IDs from alternate adapters can be IRIs or contain path separators.
    reserved = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", identifier) and not identifier.endswith(".") and identifier.split(".")[0].upper() not in reserved:
        return identifier
    return "table_" + hashlib.sha256(identifier.encode()).hexdigest()[:24]


class Planner:
    def __init__(self, registry: Registry, provider, output_dir: str | Path,
                 policy: GenerationPolicy | None = None, *, planning_mode=None, acceptance_spec=None, extension_coordinator=None,
                 shared_plan=None, population_hints=None):
        self.registry, self.provider = registry, provider
        self.output_dir = Path(output_dir)
        provider_mode = getattr(provider, "mode", None)
        self.planning_mode = planning_mode or ("shared" if shared_plan is not None else
            provider_mode if provider_mode in ("semantic", "shared") else "legacy")
        self.shared_planning = self.planning_mode == "shared" or shared_plan is not None
        if self.planning_mode == "shared":
            self.planning_mode = "semantic"
        self.shared_plan, self._shared_input = None, shared_plan
        self.population_hints = population_hints or {}
        self.shared_provider_metadata = []
        self._shared_bundle_key = None
        if self.planning_mode not in ("semantic", "legacy"):
            raise ValueError("Unknown planning mode")
        if self.shared_planning and self.planning_mode != "semantic":
            raise ValueError("Shared resource planning requires the semantic compiler")
        self.acceptance_spec, self._outcomes = acceptance_spec, {}
        self.extension_coordinator = extension_coordinator
        self.policy = decode(GenerationPolicy, asdict(policy or GenerationPolicy()))
        if not 0 <= self.policy.repair_budget <= 10:
            raise ValueError("repair_budget must be between 0 and 10")
        if self.policy.max_response_bytes < 1 or self.policy.max_resources < 0 or self.policy.max_resource_items < 0:
            raise ValueError("invalid response/resource limits")

    def plan_shared(self, bundle):
        """One model decision for the schema, followed by deterministic resource reuse."""
        from .llm import LLMRequest
        from .shared_models import SharedPlan, shared_plan_schema
        from .shared_planning import SHARED_PROMPT, validate_shared
        from .registry import install_shared_methods
        from .models import json_schema
        from .vocabulary_preparation import prepare_vocabularies, suggestion_catalog, resource_description, PREPARATION_VERSION
        bundle_key = hashlib.sha256(to_json([asdict(bundle), self.population_hints, PREPARATION_VERSION]).encode()).hexdigest()
        if self.shared_plan is not None and self._shared_bundle_key == bundle_key:
            return self.shared_plan
        self.shared_plan = None
        self.shared_provider_metadata = []
        install_shared_methods(self.registry)
        recipe_catalog = suggestion_catalog(self.registry)
        # Outputs of this very plan become registry resources. They must not
        # invalidate its cache on reload; executable method changes still do.
        recipe_catalog.pop("shared_resources", None)
        schema_key = hashlib.sha256(to_json({"bundle": asdict(bundle), "policy": asdict(self.policy),
            "prompt": SHARED_PROMPT, "schema": shared_plan_schema(semantic_only=True, registry=self.registry), "population_hints": self.population_hints,
            "vocabulary_preparation": PREPARATION_VERSION,
            "generator_catalog": recipe_catalog}).encode()).hexdigest()
        folder = self.output_dir / "shared_planning" / schema_key
        folder.mkdir(parents=True, exist_ok=True)
        cached = folder / "plan.json"
        if self._shared_input is not None:
            source = "supplied_plan"
            raw_plan = asdict(self._shared_input) if isinstance(self._shared_input, SharedPlan) else self._shared_input
        elif cached.exists():
            source = "cached_plan"
            raw_plan = json.loads(cached.read_text(encoding="utf-8"))
        else:
            source = "model_proposal"
            payload = {"tables": [asdict(t) for t in bundle.tables],
                "attribute_handles": [t.name + "." + c.name for t in bundle.tables for c in t.columns],
                "ontology_evidence": bundle.ontology_evidence, "relationships": [asdict(r) for r in bundle.relationships],
                "existing_resources": [resource_description(r) for r in self.registry.data.vocabularies],
                "generator_catalog": suggestion_catalog(self.registry),
                "policy": asdict(self.policy), "input_unresolved": bundle.unresolved,
                "population_hints": self.population_hints}
            if self.acceptance_spec is not None:
                payload["hard_requirements"] = self.acceptance_spec
            from .semantic import trusted_inventory
            # One trusted inventory already spans table_inventory. Rebuilding it
            # for every table would repeat the entire schema/path enumeration.
            inventory = (trusted_inventory(self._payload(bundle, bundle.tables[0]))
                         if bundle.tables else {"relations": {}})
            names = {t.id: t.name for t in bundle.tables}
            handles_by_id = {c.id: t.name + "." + c.name for t in bundle.tables for c in t.columns}
            payload["relation_paths"] = {ref: {"from_table": names[path["from_table"]],
                "to_table": names[path["to_table"]], "fk_handles": [handles_by_id[c] for c in path["fk_columns"]]}
                for ref, path in inventory["relations"].items()}
            payload["structural_joins"] = [{"source": handles_by_id[c.id], "target": handles_by_id[c.foreign_column],
                "kind": "pk_fk", "predicate": "equality", "provenance": "schema_reference"}
                for table in bundle.tables for c in table.columns if c.foreign_table]
            for attempt in range(self.policy.repair_budget + 1):
                request = LLMRequest(SHARED_PROMPT, payload, shared_plan_schema(semantic_only=True, registry=self.registry))
                atomic_json(folder / f"request-{attempt}.json", asdict(request))
                started = time.monotonic()
                response = self.provider.complete(request)
                if len(response.text.encode()) > self.policy.max_response_bytes:
                    raise ValueError("Shared plan exceeds response byte limit")
                (folder / f"response-{attempt}.txt").write_text(response.text, encoding="utf-8")
                metadata = {"model": response.model, "usage": response.usage,
                    "latency_seconds": round(time.monotonic() - started, 6), "attempt": attempt}
                self.shared_provider_metadata.append(metadata)
                atomic_json(folder / f"provider-{attempt}.json", metadata)
                try:
                    raw_plan = json.loads(response.text)
                    if not isinstance(raw_plan, dict):
                        raise ValueError("Dataset plan must be a JSON object")
                    if raw_plan.get("version") != "4" and not getattr(self.provider, "allow_legacy_shared_plans", False):
                        raise ValueError("New model responses require SharedPlan version 4 with explicit semantic review; supply legacy plans explicitly")
                    validate_shared(bundle, raw_plan, self.registry, population_hints=self.population_hints, policy=self.policy)
                    break
                except (ValueError, TypeError) as exc:
                    from .dataset_intent import HumanReviewRequired
                    if isinstance(exc, HumanReviewRequired):
                        atomic_json(self.output_dir / "pending_review.json", exc.report)
                        raise
                    atomic_json(folder / f"validation-{attempt}.json", {"status": "failed", "error": str(exc)})
                    if attempt == self.policy.repair_budget:
                        atomic_json(self.output_dir / "pending_review.json", {"status": "needs_human_review",
                            "phase": "global_planning", "reasons": [str(exc)], "automatic_semantic_fallback": False})
                        raise
                    payload["repair"] = {"previous_response": response.text, "error": str(exc)}
        try:
            prepared, preparation = prepare_vocabularies(bundle, raw_plan, self.registry,
                population_hints=self.population_hints, policy=self.policy)
        except (ValueError, TypeError) as exc:
            atomic_json(self.output_dir / "pending_review.json", getattr(exc, "report", {
                "status": "needs_human_review", "phase": "vocabulary_preparation", "reasons": [str(exc)],
                "automatic_semantic_fallback": False}))
            raise
        plan = validate_shared(bundle, prepared, self.registry)
        if len(plan.resources) > self.policy.max_resources or any(
                (len(r.records) if r.kind == "records" else r.generator.capacity if r.kind == "generator" and r.generator.materialize
                 else sum(len(v) for v in r.components.values())) > self.policy.max_resource_items
                for r in plan.resources):
            raise ValueError("Shared resource proposal exceeds policy budgets")
        if not self.policy.allow_synthetic_assumptions and (plan.assignments or plan.relationships or plan.decisions or plan.representations):
            raise ValueError("Policy forbids synthetic shared-generation assumptions")
        staged = Registry()
        staged.runtime_checks = dict(self.registry.runtime_checks)
        staged.data = decode(type(self.registry.data), asdict(self.registry.data))
        for resource in plan.resources:
            staged.add_vocabulary(resource)
        install_shared_methods(staged)
        self.registry.data = staged.data
        self.registry.save()
        self.shared_plan = plan
        self._shared_bundle_key = bundle_key
        atomic_json(cached, raw_plan)
        atomic_json(self.output_dir / "shared_intent.json", raw_plan)
        atomic_json(self.output_dir / "vocabulary_preparation.json", preparation)
        atomic_json(self.output_dir / "shared_plan.json", plan)
        from .dataset_intent import coverage, relationship_inventory
        atomic_json(self.output_dir / "semantic_review.json", coverage(bundle, plan))
        atomic_json(self.output_dir / "relationship_inventory.json", relationship_inventory(bundle, plan,
            requirements=self.population_hints.get("required_value_overlaps", [])))
        from .generation_groups import generation_groups
        atomic_json(self.output_dir / "generation_groups.json", generation_groups(bundle, plan))
        atomic_json(self.output_dir / "shared_plan_provenance.json", {"source": source, "schema_key": schema_key,
            "provider_metadata": self.shared_provider_metadata,
            "user_required_value_overlaps": self.population_hints.get("required_value_overlaps", []),
            "resource_versions": [[r.id, r.version] for r in self.registry.data.vocabularies]})
        atomic_json(self.output_dir / "resource_catalog.json", [asdict(r) for r in self.registry.data.vocabularies])
        from .vocabularies import finite_records
        used_resources = {(a.resource_id, a.resource_version) for a in plan.assignments}
        atomic_json(self.output_dir / "materialized_vocabularies.json", [
            {"id": r.id, "version": r.version, "recipe": asdict(r.generator), "records": finite_records(r, self.registry)}
            for r in self.registry.data.vocabularies if (r.id, r.version) in used_resources and r.kind == "generator" and r.generator.materialize])
        atomic_json(self.output_dir / "generator_catalog.json", generator_catalog(self.registry))
        return plan

    def _payload(self, bundle, table):
        reused, missing, expected, versions, upgrades, usage = {}, [], {}, {}, [], {}
        for column in table.columns:
            if column.identity:
                expected[column.id] = contract_id(column.identity)
                versions[expected[column.id]] = self.registry.expected_version(column.identity)
                definition = self.registry.reusable(column.identity)
                if definition:
                    reused[definition.id] = asdict(definition)
                elif expected[column.id] not in missing:
                    missing.append(expected[column.id])
                    legacy = self.registry.find(column.identity)
                    if legacy:
                        upgrades.append(asdict(legacy))
        for candidate in bundle.tables:
            for column in candidate.columns:
                if column.identity and contract_id(column.identity) in set(expected.values()):
                    usage.setdefault(contract_id(column.identity), []).append({"table_id": candidate.id,
                        "column_id": column.id, "entity_owner_iri": column.semantic_owner_iri or column.identity.owner_iri,
                        "facts": [asdict(f) for f in column.facts]})
        related_classes = set(table.class_iris)
        for r in bundle.relationships:
            if r.domain_iri in table.class_iris or r.range_iri in table.class_iris:
                related_classes.update([r.domain_iri, r.range_iri])
        foreign_ids = {c.foreign_table for c in table.columns if c.foreign_table}
        # Conditional inputs may follow a declared multi-hop ancestor path.
        while True:
            ancestors = foreign_ids | {c.foreign_table for t in bundle.tables if t.id in foreign_ids
                                       for c in t.columns if c.foreign_table}
            if ancestors == foreign_ids:
                break
            foreign_ids = ancestors
        endpoints = [asdict(t) for t in bundle.tables if t.id != table.id and
                     (t.id in foreign_ids or set(t.class_iris) & related_classes)]
        relationships = [asdict(r) for r in bundle.relationships
                         if r.domain_iri in related_classes or r.range_iri in related_classes]
        payload = {"table": asdict(table), "related_tables": endpoints,
                "table_inventory": [{"id": t.id, "name": t.name, "class_iris": t.class_iris, "facts": [asdict(f) for f in t.facts],
                                     "columns": [{"id": c.id, "name": c.name, "dtype": c.dtype,
                                         "identity": asdict(c.identity) if c.identity else None,
                                         "canonical_contract": {"id": contract_id(c.identity), "version": self.registry.expected_version(c.identity)} if c.identity else None,
                                         "entity_path": c.entity_path, "property_iri": c.property_iri,
                                         "semantic_owner_iri": c.semantic_owner_iri, "facts": [asdict(f) for f in c.facts], "foreign_table": c.foreign_table,
                                         "foreign_column": c.foreign_column, "primary_key": c.primary_key} for c in t.columns]}
                                    for t in bundle.tables],
                "relationships": relationships, "ontology": asdict(bundle.ontology),
                "related_definitions": [asdict(d) for d in self.registry.data.contracts
                    if d.identity in [c.identity for related in bundle.tables if related.id != table.id
                        and related.id in foreign_ids
                        for c in related.columns]],
                "input_unresolved": bundle.unresolved, "policy": asdict(self.policy),
                "fixed_definitions": list(reused.values()), "missing_contract_ids": missing,
                "expected_contract_ids": expected,
                "expected_contract_versions": versions, "legacy_definitions_to_upgrade": upgrades,
                "attribute_usage": usage,
                "generator_catalog": generator_catalog(self.registry),
                "versions": {"prompt": PROMPT_VERSION, "validator": VALIDATOR_VERSION,
                             "interface": INTERFACE_VERSION}}
        if bundle.ontology_evidence is not None:
            payload["ontology_evidence"] = bundle.ontology_evidence
        if self.planning_mode == "semantic":
            from .semantic import COMPILER_VERSION, IR_VERSION
            payload["versions"].update(semantic_ir=IR_VERSION, compiler=COMPILER_VERSION)
            payload["versions"]["compiler_source_sha256"] = hashlib.sha256((Path(__file__).parent / "semantic.py").read_bytes()).hexdigest()
            payload["planning_mode"] = "semantic"
            if self.acceptance_spec is not None:
                from .acceptance import specification, _rule_shape
                spec = specification(self.acceptance_spec, bundle)
                cols = {c.id: c for t in bundle.tables for c in t.columns}
                owners = {c.id: t.id for t in bundle.tables for c in t.columns}
                from .acceptance import PARAMETERS
                for rule in spec.requirements:
                    if rule.hard and rule.kind in PARAMETERS:
                        _rule_shape(rule, cols, owners)
                payload["hard_requirements"] = [asdict(r) for r in spec.requirements]
        if self.shared_plan is not None:
            payload["shared_plan"] = asdict(self.shared_plan)
            payload["shared_resources"] = [asdict(r) for r in self.registry.data.vocabularies]
            from .generation_groups import generation_groups
            from .vocabularies import finite_records
            payload["shared_group_capacities"] = {}
            for group in generation_groups(bundle, self.shared_plan):
                resource = self.registry.vocabulary(group["resource_id"], group["resource_version"])
                if resource.kind == "generator" and resource.generator.materialize:
                    bank = finite_records(resource, self.registry)
                    payload["shared_group_capacities"][group["id"]] = {
                        field: len({to_json(row[field]) for i, row in enumerate(bank) if not group["weights"] or group["weights"][i] > 0})
                        for field in {m["field"] for m in group["members"]}}
            from .generation_groups import GROUP_COMPILER_VERSION
            payload["versions"]["group_compiler"] = GROUP_COMPILER_VERSION
            payload["versions"]["group_compiler_source_sha256"] = hashlib.sha256(
                (Path(__file__).parent / "generation_groups.py").read_bytes()).hexdigest()
        return payload

    def _key(self, payload):
        return hashlib.sha256(to_json(payload).encode()).hexdigest()

    def _normalize_cached(self, proposal):
        remaining, reused = [], {(r.id, r.version): r for r in proposal.reused}
        for definition in proposal.definitions:
            ref = ContractRef(definition.id, definition.version)
            existing = self.registry.get(ref)
            if existing and asdict(existing) == asdict(definition):
                reused[ref.id, ref.version] = ref
            else:
                remaining.append(definition)
        proposal.definitions, proposal.reused = remaining, list(reused.values())
        return proposal

    def plan(self, bundle: InputBundle, table_id: str) -> PlanResult:
        # Stable format checks run even for fake providers/programmatic callers.
        bundle = decode(InputBundle, asdict(bundle))
        if self.shared_planning:
            self.plan_shared(bundle)
        table = next((t for t in bundle.tables if t.id == table_id), None)
        if table is None:
            raise ValueError("unknown table ID")
        payload = self._payload(bundle, table)
        initial_key = self._key(payload)
        cache_path = self.output_dir / "cache" / (initial_key + ".json")
        run_dir = self.output_dir / "runs" / uuid.uuid4().hex / artifact_name(table_id)
        atomic_json(run_dir / "input.json", payload)
        if self.planning_mode == "semantic":
            from .semantic import trusted_inventory
            atomic_json(run_dir / "trusted_inventory.json", trusted_inventory(payload))
            blocked = [c.foreign_table for c in table.columns if c.foreign_table in self._outcomes
                       and not self._outcomes[c.foreign_table].validation.executable]
            if blocked:
                result = PlanResult(table_id, None, ValidationReport("needs_resolution",
                    [Issue("blocked_by_upstream_contract", ", ".join(sorted(set(blocked))), "unresolved")], [], False))
                self._write_result(run_dir, result)
                return result
        unsupported = [c for c in table.columns if c.dtype not in PROTOTYPE_TYPES]
        if unsupported:
            result = PlanResult(table_id, None, ValidationReport("needs_resolution",
                [Issue("unsupported_type", f"{c.id}: source type {c.dtype} is outside the prototype; explicit mapping or added support required", "unresolved") for c in unsupported], [], False))
            self._write_result(run_dir, result)
            return result
        if cache_path.exists():
            stored = decode(PlanResult, json.loads(cache_path.read_text(encoding="utf-8")))
            if stored.proposal:
                stored.proposal = self._normalize_cached(stored.proposal)
                stored.validation = validate(stored.proposal, bundle, self.registry, self.policy, requirements=self.acceptance_spec)
                if stored.validation.executable:
                    stored.cache_hit = True
                    self._write_result(run_dir, stored)
                    return stored
        metadata, previous, errors = [], None, []
        semantic_decisions, repair_targets = {}, []
        semantic_row_meaning = None
        semantic_correspondences = []
        repair_fields = set()
        result = None
        attempts = 1 if self.shared_plan is not None and self.shared_plan.version == "4" else self.policy.repair_budget + 1
        for attempt in range(attempts):
            request_payload = dict(payload)
            if attempt:
                request_payload["repair"] = {"previous_response": previous, "errors": errors}
            if self.planning_mode == "semantic":
                from .semantic import SEMANTIC_PROMPT, semantic_context, semantic_schema
                from .llm import LLMRequest
                if attempt:
                    request_payload["semantic_repair"] = {"targets": repair_targets, "errors": errors,
                        "previous_decisions": [semantic_decisions[t] for t in repair_targets if t in semantic_decisions],
                        "previous_correspondences": semantic_correspondences,
                        "previous_row_meaning": semantic_row_meaning,
                        "repairable_fields": sorted(repair_fields)}
                request = LLMRequest(SEMANTIC_PROMPT, semantic_context(request_payload), semantic_schema(request_payload))
            else:
                request = build_request(request_payload)
            atomic_json(run_dir / f"request-{attempt}.json", asdict(request))
            started = time.monotonic()
            try:
                if self.shared_plan is not None and self.planning_mode == "semantic" and not any(
                        t["canonical_law"] == "needs_decision" for t in request.payload["targets"]):
                    from .llm import LLMResponse
                    response = LLMResponse('{"decisions":[]}', "deterministic-shared-plan-compiler",
                        {"api_calls": 0, "shared_plan_reused": True})
                else:
                    response = self.provider.complete(request)
            except Exception as exc:
                # Provider exceptions can contain credentials/URLs. Record type only.
                from .llm import ContextBudgetError
                if isinstance(exc, ContextBudgetError):
                    atomic_json(run_dir / "context_budget.json", exc.diagnostic)
                    issue = Issue("input_context_budget", str(exc), "unresolved")
                else:
                    issue = Issue("provider_error", type(exc).__name__)
                report = ValidationReport("failed", [issue], [], False)
                result = PlanResult(table_id, None, report, attempt, provider_metadata=metadata)
                break
            safe_settings = {k: v for k, v in response.settings.items() if k in ("temperature", "top_p", "presence_penalty", "thinking", "max_tokens", "seed", "num_thread")}
            info = {"model": response.model, "usage": response.usage, "settings": safe_settings,
                    "latency_seconds": round(time.monotonic() - started, 6), "attempt": attempt}
            metadata.append(info)
            atomic_json(run_dir / f"provider-{attempt}.json", info)
            previous = response.text
            next_repair_fields = set()
            if len(previous.encode()) > self.policy.max_response_bytes:
                errors = [asdict(Issue("response_size", "Response exceeds policy byte limit"))]
                previous = "[oversized response omitted]"
                proposal = None
                report = ValidationReport("failed", [Issue("response_size", "Response exceeds policy byte limit")], [], False)
            else:
                (run_dir / f"response-{attempt}.txt").write_text(previous, encoding="utf-8")
                try:
                    raw = json.loads(previous)
                    if self.planning_mode == "semantic":
                        from .semantic import CorrespondenceDecision, SemanticPlan, SemanticError, compile_semantic
                        parsed = decode(SemanticPlan, raw)
                        incoming = [d.target for d in parsed.decisions]
                        if len(set(incoming)) != len(incoming):
                            raise SemanticError("duplicate_decision", "Duplicate targets in response")
                        if attempt and repair_targets and any(t not in repair_targets for t in incoming):
                            raise SemanticError("repair_scope", "Repair must only change requested targets")
                        # Retain omissions: compiler policy defaults are not model claims.
                        if parsed.row_meaning is not None:
                            if attempt and semantic_row_meaning is not None and semantic_row_meaning != parsed.row_meaning:
                                raise SemanticError("repair_scope", "Repair cannot change the retained row meaning")
                        changed_correspondences = parsed.correspondences != decode(list[CorrespondenceDecision], semantic_correspondences)
                        if (attempt and raw.get("correspondences") and changed_correspondences
                                and "correspondences" not in repair_fields):
                            raise SemanticError("repair_scope", "Repair cannot replace retained correspondence hypotheses")
                        # Presence is intentional: [] clears a rejected list; omission retains it.
                        # Apply only after every repair-scope check, so a rejected patch cannot
                        # mutate unrelated retained decisions or metadata on a later attempt.
                        semantic_decisions.update({d["target"]: d for d in raw["decisions"]})
                        if parsed.row_meaning is not None:
                            semantic_row_meaning = parsed.row_meaning
                        if "correspondences" in raw and (not attempt or "correspondences" in repair_fields or raw["correspondences"]):
                            semantic_correspondences = raw["correspondences"]
                        elif attempt and "correspondences" in raw and semantic_correspondences:
                            atomic_json(run_dir / f"metadata-retention-{attempt}.json", {
                                "field":"correspondences", "action":"retain_legacy_empty_default", "repairable_fields":sorted(repair_fields)})
                        merged = {"ir_version": parsed.ir_version, "decisions": list(semantic_decisions.values()),
                            "row_meaning": semantic_row_meaning, "correspondences": semantic_correspondences}
                        atomic_json(run_dir / f"semantic-decisions-{attempt}.json", merged)
                        if self.extension_coordinator:
                            try:
                                proposal, compiled = self.extension_coordinator.compile(self, bundle, table, payload, merged, response.model, run_dir)
                            finally:
                                # Retain reviewed resolutions if another field needs repair.
                                semantic_decisions.update({d["target"]: d for d in merged["decisions"]})
                        else:
                            proposal, compiled = compile_semantic(payload, merged, response.model)
                        proposal.planning["provider"] = info
                        atomic_json(run_dir / f"compilation-{attempt}.json", compiled)
                    else:
                        proposal = decode(Proposal, raw)
                    if proposal.table_id != table_id:
                        report = ValidationReport("failed", [Issue("response_table", "Response does not match requested table")], [], False)
                    else:
                        report = preview_contracts(proposal, self.registry, validate(proposal, bundle, self.registry, self.policy, requirements=self.acceptance_spec))
                    errors = [asdict(i) for i in report.issues if i.severity == "error"]
                except (ValueError, TypeError, RecursionError) as exc:
                    proposal = None
                    code, pending = getattr(exc, "code", "response_format"), getattr(exc, "pending", False)
                    if getattr(exc, "repair_field", None) == "correspondences":
                        next_repair_fields.add("correspondences")
                    report = ValidationReport("needs_resolution" if pending else "failed",
                        [Issue(code, str(exc), "unresolved" if pending else "error")], [], False)
                    errors = [asdict(i) for i in report.issues]
                    if self.planning_mode == "semantic":
                        from .capabilities import persist_request, CapabilityRequest, CapabilityIntent, IntentSlot, diagnostic_status
                        from .semantic import trusted_inventory
                        inventory = trusted_inventory(payload)
                        gap = getattr(exc, "capability", None)
                        target = getattr(exc, "target", None)
                        if gap is None and diagnostic_status(code) == "unsupported" and target in inventory["attributes"]:
                            decision = semantic_decisions.get(target, {})
                            gap = CapabilityRequest("generator" if code == "unsupported_capability" else "compiler_translation",
                                CapabilityIntent(decision.get("rationale") or str(exc),
                                    [IntentSlot(s["attribute_ref"], inventory["attributes"][s["attribute_ref"]]["dtype"], s.get("role"))
                                        for s in decision.get("sources", []) if s["attribute_ref"] in inventory["attributes"]],
                                    [IntentSlot(target, inventory["attributes"][target]["dtype"])],
                                    ["Proposed constraint " + k + ": " + to_json(v) for k, v in decision.get("constraints", {}).items()], "declared target",
                                    relation_refs=[s["relation_ref"] for s in decision.get("sources", []) if s.get("relation_ref") in inventory["relations"]]),
                                str(exc), evidence_ids=[e for e in decision.get("evidence_ids", []) if e.strip() in inventory["evidence"]],
                                assumptions=[decision.get("rationale", "Unverified model intent")])
                        if gap:
                            artifact = persist_request(run_dir / "capabilities", gap, inventory=inventory)
                            atomic_json(run_dir / "capability_request.json", artifact)
                        target = getattr(exc, "target", None)
                        targets = [t["target"] for t in semantic_context(payload)["targets"]]
                        repair_targets = [target] if target in targets else targets
                        atomic_json(run_dir / f"compilation-{attempt}.json", {"status": "pending" if pending else "rejected",
                            "root_cause": errors, "targets": repair_targets, "empirical_realism": "not_verified"})
                if self.planning_mode == "semantic" and report.status == "failed" and proposal:
                    handles = {c["id"]: payload["table"]["name"] + "." + c["name"] for c in payload["table"]["columns"]}
                    repair_targets = [h for c, h in handles.items() if any(c in e["message"] or payload["expected_contract_ids"].get(c, "__unknown__") in e["message"] for e in errors)] or list(semantic_decisions)
            repair_fields = next_repair_fields
            result = PlanResult(table_id, proposal, report, attempt, provider_metadata=metadata)
            if report.status != "failed":
                # Unavailable methods/resources are truthful pending results, not JSON repair errors.
                break
        if result.validation.executable:
            # Stage all writes so a conflict cannot commit half a proposal.
            staged = Registry()
            staged.data = decode(type(self.registry.data), asdict(self.registry.data))
            for definition in result.proposal.definitions:
                staged.add_contract(definition)
            self.registry.data = staged.data
            self.registry.save()
            atomic_json(cache_path, result)
            # Registry now contains new definitions; cache the final reuse context too.
            final_key = self._key(self._payload(bundle, table))
            atomic_json(self.output_dir / "cache" / (final_key + ".json"), result)
        elif self.shared_plan is not None and self.shared_plan.version == "4":
            atomic_json(self.output_dir / "pending_review.json", {"status": "needs_human_review",
                "table_id": table_id, "issues": [asdict(i) for i in result.validation.issues],
                "automatic_semantic_fallback": False, "accepted_global_decisions_retained": True})
        self._write_result(run_dir, result)
        return result

    def _write_result(self, run_dir, result):
        self._outcomes[result.table_id] = result
        if self.planning_mode == "semantic":
            from .capabilities import diagnostic_status
            if not result.validation.executable and result.proposal:
                from .capabilities import CapabilityRequest, CapabilityIntent, IntentSlot, persist_request
                from .semantic import trusted_inventory
                payload = json.loads((run_dir / "input.json").read_text(encoding="utf-8"))
                inventory = trusted_inventory(payload)
                for decision in result.proposal.planning.get("semantic_plan", {}).get("decisions", []):
                    target = decision["target"]
                    if decision.get("new_method"):
                        # Preserve the full code in methods.json/semantic decisions. A
                        # review proposal still needs independent acceptance criteria.
                        gap = CapabilityRequest("generator", CapabilityIntent(decision["rationale"],
                            [IntentSlot(s["attribute_ref"], inventory["attributes"][s["attribute_ref"]]["dtype"], s.get("role")) for s in decision["sources"]],
                            [IntentSlot(target, inventory["attributes"][target]["dtype"])], [], "declared target"),
                            "Proposed executable method requires explicit review before use", assumptions=[decision["rationale"]])
                        persist_request(run_dir / "capabilities", gap, inventory=inventory)
                if inventory["source_diagnostics"]:
                    slots = [IntentSlot(h, c["dtype"]) for h, c in inventory["attributes"].items()
                             if c["table_id"] == inventory["table_id"] and c["dtype"] in PROTOTYPE_TYPES]
                    if slots:
                        gap = CapabilityRequest("ontology_feature", CapabilityIntent("Preserve unsupported source semantics using a reviewed conversion rule", [], slots, [], "source schema"),
                            "; ".join(inventory["source_diagnostics"]))
                        persist_request(run_dir / "capabilities", gap, inventory=inventory)
            blocked = [i for i in result.validation.issues if i.code == "blocked_by_upstream_contract"]
            atomic_json(run_dir / "planning_diagnostics.json", {
                "classification": "blocked_by_upstream_contract" if blocked else "root_cause" if not result.validation.executable else "accepted",
                "root_cause": [asdict(i) for i in result.validation.issues if i.severity != "warning"],
                "dispositions": [{"code": i.code, "status": diagnostic_status(i.code)} for i in result.validation.issues if i.severity != "warning"],
                "other_failed_tables": [tid for tid, r in self._outcomes.items() if tid != result.table_id and not r.validation.executable],
                "independent_failure": bool(not blocked and not result.validation.executable),
                "empirical_realism": "not_verified"})
        atomic_json(run_dir / "result.json", result)
        if result.proposal:
            atomic_json(run_dir / "contracts.json", {"new": [asdict(d) for d in result.proposal.definitions],
                                                     "reused": [asdict(r) for r in result.proposal.reused]})
            atomic_json(run_dir / "bindings.json", [asdict(b) for b in result.proposal.bindings])
            atomic_json(run_dir / "dependencies.json", [asdict(d) for d in result.proposal.dependencies])
            atomic_json(run_dir / "resources.json", [asdict(r) for r in result.proposal.resources])
            atomic_json(run_dir / "methods.json", [asdict(m) for m in result.proposal.methods])
            if result.proposal.planning.get("generation_groups") is not None:
                atomic_json(run_dir / "generation_groups.json", result.proposal.planning["generation_groups"])
        atomic_json(run_dir / "validation.json", result.validation)

    def compile_dataset(self, bundle, results):
        """Finalize the complete operation DAG, independent of table planning order."""
        from .population_plan import build_plan
        if not all(r.proposal is not None and r.validation.executable for r in results):
            return None
        if {r.table_id for r in results} != {t.id for t in bundle.tables} or len(results) != len(bundle.tables):
            raise ValueError("Dataset compilation needs one accepted proposal per table")
        bindings = {b.column_id: b for r in results for b in r.proposal.bindings}
        try:
            plan = build_plan(bundle, [r.proposal for r in results], bindings)
        except ValueError as exc:
            atomic_json(self.output_dir / "generation_plan_validation.json", {
                "status": "needs_resolution", "error": str(exc), "execution_started": False})
            if self.shared_plan is not None and self.shared_plan.version == "4":
                atomic_json(self.output_dir / "pending_review.json", {"status": "needs_human_review",
                    "phase": "dataset_compilation", "reasons": [str(exc)], "automatic_semantic_fallback": False})
            raise
        atomic_json(self.output_dir / "generation_plan.json", plan)
        atomic_json(self.output_dir / "generation_plan_validation.json", {
            "status": "ready", "engine": plan.get("engine", "parent_scan"),
            "groups": len(plan.get("generation_groups", [])), "execution_started": False})
        return plan

    def plan_bundle(self, bundle):
        if self.shared_planning:
            self.plan_shared(bundle)
        if self.planning_mode == "semantic":
            from .population import table_order
            try:
                if self.shared_plan is not None:
                    from .shared_runtime import shared_table_order
                    order = shared_table_order(bundle, self.shared_plan)
                else:
                    order = table_order(bundle)
            except ValueError as exc:
                from .capabilities import CapabilityRequest, CapabilityIntent, IntentSlot, persist_request
                gap = CapabilityRequest("population_execution", CapabilityIntent("Preserve declared relationships with an explicit population strategy", [],
                    [IntentSlot(t.name + "." + c.name, c.dtype) for t in bundle.tables for c in t.columns],
                    ["preserve FK integrity; no dropped edges"], "whole schema"), str(exc))
                persist_request(self.output_dir / "capabilities", gap)
                raise
            results = [self.plan(bundle, tid) for tid in order]
            if self.shared_plan is not None:
                self.compile_dataset(bundle, results)
            return results
        return [self.plan(bundle, table.id) for table in bundle.tables]
