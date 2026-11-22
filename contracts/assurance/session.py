"""Removable orchestration adapter, frozen-plan gate and bounded execution audits."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from ..models import occurrence_definition, to_json
from ..registry import atomic_json, execution_sources
from .checks import check_construction, digest, executable_snapshot


class AssuranceError(ValueError):
    """Execution cannot be certified; a structured human-review request is saved."""


def _sources():
    result = execution_sources()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        result["assurance/" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


class AssuranceSession:
    """Opt-in sidecar. No model calls, generator substitution, or population scan.

    ``audit`` records failures without adding a publication gate; ``enforce``
    blocks on unsupported/violated obligations. Existing core validation remains
    active in both modes. ``off`` returns the original planner/populate path.
    """
    def __init__(self, output_dir, *, mode="enforce", sample_rows=8, method_rules=()):
        if mode not in ("off", "audit", "enforce"):
            raise ValueError("Assurance mode must be off, audit or enforce")
        if type(sample_rows) is not int or not 0 <= sample_rows <= 1024:
            raise ValueError("Assurance sample_rows must be an integer in 0..1024")
        self.output_dir, self.mode, self.sample_rows = Path(output_dir), mode, sample_rows
        self.method_rules = tuple(method_rules)
        self.certificate = None
        self.claims, self.events, self.reviews = [], [], []
        self._completed, self._started, self._policy = set(), None, None
        self._sample_reads = 0
        self._frozen_available = False
        self._review_context = None

    def wrap_planner(self, planner):
        return planner if self.mode == "off" else _PlannerAdapter(planner, self)

    def _record(self):
        result = {"version": "1", "mode": self.mode, "claims": self.claims,
            "status": "needs_review" if self.reviews else "execution_pending" if self.certificate else "not_certified",
            "certificate": self.certificate, "events": self.events,
            "pending_review": self.reviews, "population_scan": False,
            "sample_rows_per_table_per_operation": self.sample_rows,
            "sample_point_reads": self._sample_reads,
            "scope": "Construction and execution-plan assurance under a pinned trusted runtime; bounded output audits",
            "existing_validation": "Core scalar, materialized shared, join and publication checks are unchanged"}
        atomic_json(self.output_dir / "report.json", result)
        return result

    def _issues(self, phase, issues, *, category="assurance_exception", stop=True):
        if not issues:
            return
        request = {"phase": phase, "category": category, "issues": issues,
            "status": "awaiting_human_review", "resolution": None,
            "executable_context": "frozen_spec.json" if self._frozen_available else None,
            "planning_context": self._review_context,
            "allowed_resolutions": ["clarify or revise the model's contract", "supply a reviewed reusable capability and assurance rule",
                                    "correct the planner/generator implementation", "revise infeasible explicit parameters"],
            "policy": "No join inference, silent fallback, contract weakening or approval bypass"}
        identifier = "review_" + digest(request)[:24]
        request["id"] = identifier
        atomic_json(self.output_dir / "review_requests" / (identifier + ".json"), request)
        if identifier not in self.reviews:
            self.reviews.append(identifier)
        self._record()
        if stop and self.mode == "enforce":
            raise AssuranceError("Contract assurance needs human review (" + phase + "): " +
                                 "; ".join(str(i.get("message", i.get("guarantee", i))) for i in issues) +
                                 ". See " + str(self.output_dir / "review_requests" / (identifier + ".json")))

    def exception(self, phase, exc):
        if not isinstance(exc, AssuranceError):
            self._issues(phase, [{"type": type(exc).__name__, "message": str(exc)}], stop=False)

    def certify(self, bundle, results, registry, plan, policy, *, preserve_reviews=False):
        self.certificate = None
        self._frozen_available = False
        self.claims, self.events = [], []
        if not preserve_reviews:
            self.reviews = []
        self._policy = policy
        # A failed recertification must not leave an apparently current green
        # certificate at the same path. Historical snapshots are not approvals.
        atomic_json(self.output_dir / "certificate.json", {"status": "not_certified"})
        failures = [{"table_id": r.table_id, "message": i.message, "code": i.code}
                    for r in results if not r.validation.executable for i in r.validation.issues]
        self._issues("planning", failures)
        if any(r.proposal is None for r in results):
            self._issues("planning", [{"message": "No complete proposal to certify"}])
            return
        proposals = [r.proposal for r in results]
        # Preserve the concrete executable proposal even if assurance rejects it,
        # so human review is not left with only an error string.
        snapshot = executable_snapshot(bundle, proposals, registry, plan)
        atomic_json(self.output_dir / "frozen_spec.json", snapshot)
        self._frozen_available = True
        self.claims = check_construction(bundle, proposals, registry, plan, self.method_rules)
        self._issues("construction", [c for c in self.claims if c["status"] in ("violated", "unsupported")])
        self.certificate = {"version": "1", "input_sha256": digest(snapshot), "plan_sha256": digest(plan),
            "policy_sha256": digest(policy), "runtime_sources": _sources(),
            "method_rules": [{"method_id": r.method_id, "version": r.version, "spec_sha256": r.spec_sha256,
                              "reviewer": r.reviewer, "guarantee": r.guarantee} for r in self.method_rules],
            "construction_status": "verified" if not self.reviews else "needs_review",
            "assumptions": "Accepted generators and the pinned runtime implement their reviewed semantics",
            "limits": "Runtime-required scalar/coverage policies and empirical distributions are not abstractly certified"}
        atomic_json(self.output_dir / "certificate.json", self.certificate)
        self._record()

    def populate(self, bundle, results, registry, out, **kwargs):
        from ..population import populate
        if self.mode == "off":
            return populate(bundle, results, registry, out, **kwargs)
        try:
            return populate(bundle, results, registry, out, assurance=self, **kwargs)
        except Exception as exc:
            self.exception("population", exc)
            raise

    def before_execution(self, bundle, plans, registry, plan, counts, seed, scenario):
        self._completed, self._started, self._sample_reads = set(), None, 0
        self._runtime_plan, self._registry, self._bundle = deepcopy(plan), registry, bundle
        self._proposals = list(plans.values())
        self._columns = {c.id: c for t in bundle.tables for c in t.columns}
        self._audit_evidence = {}
        self._units = {u["id"]: deepcopy(u) for u in plan.get("execution_units", [])}
        self._groups = {g["id"]: deepcopy(g) for g in plan.get("generation_groups", [])}
        self._seed = seed
        issues = []
        if self.reviews and self.mode == "enforce":
            issues.append({"message": "Unresolved human-review requests remain; explicitly recertify the resolved specification"})
        if self.certificate is None:
            issues.append({"message": "No frozen assurance certificate; compile through the wrapped planner first"})
        else:
            snapshot = executable_snapshot(bundle, plans.values(), registry, plan)
            if digest(snapshot) != self.certificate["input_sha256"]:
                issues.append({"message": "Executable contract/resources/methods or rebuilt plan changed after certification"})
            if _sources() != self.certificate["runtime_sources"] or digest(self._policy) != self.certificate["policy_sha256"]:
                issues.append({"message": "Runtime source or generation policy changed after certification"})
        if plan.get("engine") != "column_group_dag":
            issues.append({"message": "Execution assurance does not support the legacy engine"})
        # Runtime scenario membership overrides are not part of accepted contracts.
        # Explicitly surface them rather than certify a different relational law.
        accepted = {c: asdict(r) for p in plans.values() for c, r in p.memberships.items()}
        if any(accepted.get(c) != asdict(r) for c, r in scenario.memberships.items()):
            issues.append({"message": "Scenario overrides membership laws outside the frozen contract; review/replan required"})
        self._issues("execution_preflight", issues)
        self.events = [{"kind": "execution_started", "seed": seed, "requested_counts": dict(counts),
                        "scenario_sha256": digest(scenario), "plan_sha256": digest(plan)}]
        self._record()

    def before_unit(self, unit):
        issues = []
        if self._started is not None or unit["id"] in self._completed:
            issues.append({"message": "Operation started twice or before previous operation completed: " + unit["id"]})
        if unit != self._units.get(unit["id"]):
            issues.append({"message": "Execution unit differs from frozen runtime schedule: " + unit["id"]})
        if any(a not in self._completed for a, b in self._runtime_plan.get("dependency_edges", []) if b == unit["id"]):
            issues.append({"message": "Operation started before its producers: " + unit["id"]})
        self._issues("execution_order", issues)
        self._started = unit["id"]

    def _ordinals(self, table, count, namespace):
        budget = min(count, self.sample_rows)
        rng = random.Random(int(digest([self._seed, "assurance-audit", namespace, table]), 16))
        return sorted(rng.sample(range(1, count + 1), budget))

    def _support_witness(self, unit, shared, counts):
        from ..vocabularies import finite_records
        rel = next(r for r in shared.plan.relationships if r.id == unit["relationship"])
        sets, issues = [], []
        for endpoint, expected in ((rel.source, rel.source_distinct), (rel.target, rel.target_distinct)):
            table, column = shared.attrs[endpoint]
            assignment = shared.assignments[column.id]
            support = shared.supports[table.id, assignment.group]
            resource = shared.registry.vocabulary(assignment.resource_id, assignment.resource_version)
            bank = finite_records(resource, shared.registry)
            values = {to_json(bank[i][assignment.field]) for i in support}
            if len(values) != expected or counts[table.id] < expected or any(
                    assignment.weights and assignment.weights[i] <= 0 for i in support):
                issues.append({"message": "Invalid support/coverage witness: " + rel.id})
            sets.append(values)
        intersection = len(sets[0] & sets[1])
        denominator = len(sets[0] | sets[1]) if rel.metric == "jaccard" else len(sets[0] if rel.metric == "source_containment" else sets[1])
        observed = intersection / denominator if denominator else None
        if observed is None or abs(observed - rel.target_overlap) > rel.tolerance + 1e-12:
            issues.append({"message": "Constructed support violates overlap contract: " + rel.id})
        return issues, {"relationship_id": rel.id, "source_distinct": len(sets[0]), "target_distinct": len(sets[1]),
                        "intersection": intersection, "metric": rel.metric, "constructed_overlap": observed,
                        "basis": "bounded support sets plus ordinal coverage schedule; not a population distinct scan"}

    def _audit_group(self, group, store, counts):
        from ..join_observations import value_token
        from ..vocabularies import finite_records
        resource = self._registry.vocabulary(group["resource_id"], group["resource_version"])
        bank = finite_records(resource, self._registry)
        issues, seen, projections = [], {}, {}
        dependency_values = {}
        reads, comparisons = 0, 0
        by_table = {}
        for member in group["members"]:
            by_table.setdefault(member["table_id"], []).append(member)
        for table, members in by_table.items():
            for ordinal in self._ordinals(table, counts[table], group["id"]):
                row, _ = store.get(table, ordinal)
                self._sample_reads += 1
                reads += 1
                # Different entity roles in the same table have different coordinates.
                tuples = {}
                for member in members:
                    key_column, column = member["key_column"], member["column_id"]
                    from ..entity_alignment import resolved_key
                    target = member.get("key_target") or key_column
                    dtype = self._columns[target].dtype if key_column else None
                    parents = store.get(table, ordinal)[1] if member.get("key_path") else {}
                    before = store.additional_parent_reads
                    key = value_token(resolved_key(member, row, parents, store, self._columns), dtype) if key_column else ordinal
                    self._sample_reads += store.additional_parent_reads - before
                    value = row[column]
                    if key_column and (key is None or value is None):
                        issues.append({"message": "Sampled null aligned key/value: " + column})
                    token = to_json([key, member["field"]])
                    if value is not None:
                        if token in seen:
                            previous, occurrence = seen[token]
                            comparisons += occurrence != column
                            if previous != to_json(value):
                                issues.append({"message": "Sampled equal logical keys have different canonical values: " + column})
                        seen[token] = to_json(value), column
                        tuples.setdefault(to_json(key), {})[member["field"]] = value
                if bank is not None:
                    for values in tuples.values():
                        fields = tuple(sorted(values))
                        if fields not in projections:
                            projections[fields] = {to_json([record[f] for f in fields]) for record in bank}
                        if to_json([values[f] for f in fields]) not in projections[fields]:
                            issues.append({"message": "Sampled tuple is outside its declared resource: " + table})
                elif resource.kind == "generator":
                    for values in tuples.values():
                        for output, determinants in resource.dependencies.items():
                            if {output, *determinants} <= set(values):
                                coordinate = to_json([output, [value_token(values[f], resource.fields[f]) for f in determinants]])
                                value = value_token(values[output], resource.fields[output])
                                if coordinate in dependency_values and dependency_values[coordinate] != value:
                                    issues.append({"message": "Sampled virtual vocabulary dependency failed: " + output})
                                dependency_values[coordinate] = value
        self._audit_evidence[group["id"]] = {"sampled_rows": reads,
            "sampled_cross_occurrence_key_comparisons": comparisons,
            "alignment_observation": "not_exercised" if group["kind"] == "equivalent_values" and not comparisons else "sampled",
            "note": "Construction guarantee and sampled matching-key evidence are separate"}
        return issues

    def after_unit(self, unit, store, counts, shared, emitted_rows):
        issues, witness = [], None
        if self._started != unit["id"]:
            issues.append({"message": "Operation completed without its matching start: " + unit["id"]})
        if emitted_rows is not None:
            expected_tables = {m["table_id"] for m in self._groups[unit["group"]]["members"]} if unit["kind"] == "generation_group" else (
                {unit["table_id"]} if unit["outputs"] else set())
            if set(emitted_rows) != expected_tables:
                issues.append({"message": "Operation omitted an emission receipt: " + unit["id"]})
            for table, emitted in emitted_rows.items():
                if emitted != counts[table]:
                    issues.append({"message": "Operation emitted unexpected row count: " + unit["id"] + " / " + table})
        if unit["kind"] == "overlap_support":
            extra, witness = self._support_witness(unit, shared, counts)
            issues.extend(extra)
        elif unit["kind"] == "generation_group":
            issues.extend(self._audit_group(self._groups[unit["group"]], store, counts))
        self._issues("execution_audit", issues)
        self.events.append({"kind": "unit_completed", "unit": unit["id"], "emitted_rows": emitted_rows,
                            "support_witness": witness, "sample_status": "not_performed" if not self.sample_rows else "bounded_audit"})
        self._completed.add(unit["id"])
        self._started = None

    def finish(self, stage, store, report, manifest, plans, registry, counts, selected, scenario):
        from ..variations import select
        issues = []
        if self._started is not None or self._completed != set(self._units):
            issues.append({"message": "Execution did not complete exactly the certified operations"})
        if self.certificate and (digest(executable_snapshot(self._bundle, plans.values(), registry, self._runtime_plan)) != self.certificate["input_sha256"] or
                                 _sources() != self.certificate["runtime_sources"]):
            issues.append({"message": "Executable specification or runtime changed during generation"})
        bindings = {b.column_id: b for p in plans.values() for b in p.bindings}
        not_exercised = []
        for table in self._bundle.tables:
            if not counts[table.id]:
                not_exercised.append(table.id)
            for ordinal in self._ordinals(table.id, counts[table.id], "visible"):
                encoded = store.db.execute("SELECT canonical,visible FROM rows WHERE tab=? AND ordinal=?", (table.id, ordinal)).fetchone()
                canonical, visible = map(json.loads, encoded)
                self._sample_reads += 1
                for column in table.columns:
                    definition = occurrence_definition(registry.get(bindings[column.id].contract), bindings[column.id])
                    choice = selected[column.id]
                    if definition.variation_scope == "row":
                        choice = select(definition, self._seed, column.id, row=ordinal, forced=scenario.variations.get(column.id))
                    value = canonical[column.id]
                    if choice and value is not None:
                        if choice.kind == "mapping":
                            value = choice.mapping[to_json(value)]
                        elif choice.kind == "method" and choice.method.id == "render_case" and choice.method.version == "1":
                            value = getattr(value, choice.parameters["case"].value)()
                        elif choice.kind != "identity":
                            continue  # Existing validators cover other transformations.
                    if to_json(value) != to_json(visible[column.id]):
                        issues.append({"message": "Sampled visible output violates declared rendering: " + column.id})
        self._issues("publication_audit", issues)
        self.events.append({"kind": "execution_finished", "actual_counts": dict(counts),
                            "not_exercised_empty_tables": not_exercised})
        receipt = self._record()
        receipt["status"] = "needs_review" if self.reviews else "verified_with_existing_runtime_checks"
        receipt["bounded_audits"] = "not_performed" if not self._sample_reads else "performed; not exhaustive output proof"
        receipt["group_audit_evidence"] = self._audit_evidence
        receipt["not_exercised_empty_tables"] = not_exercised
        atomic_json(self.output_dir / "report.json", receipt)
        atomic_json(stage / "private" / "contract_assurance.json", receipt)
        manifest["contract_assurance"] = {k: receipt[k] for k in ("status", "mode", "population_scan", "sample_point_reads", "bounded_audits")}
        manifest["contract_assurance"]["certificate_sha256"] = digest(self.certificate)
        report["contract_assurance"] = manifest["contract_assurance"]


class _PlannerAdapter:
    """Delegation keeps the assurance implementation out of the core planner."""
    def __init__(self, planner, session):
        self._planner, self._session = planner, session

    def __getattr__(self, name):
        return getattr(self._planner, name)

    def _call(self, name, *args, **kwargs):
        if name in ("plan_shared", "plan_bundle"):
            self._session._frozen_available = False
        if args:
            self._session._review_context = {"attribute_handles": [t.name + "." + c.name for t in args[0].tables for c in t.columns]}
        provider = self._planner.provider
        observed = _ProposalObserver(provider, self._session, self.policy.max_response_bytes,
                                     args[0], self.registry) if (
            provider is not None and name in ("plan", "plan_bundle", "plan_shared")) else None
        try:
            try:
                if observed is not None:
                    self._planner.provider = observed
                return getattr(self._planner, name)(*args, **kwargs)
            finally:
                if observed is not None:
                    self._planner.provider = provider
        except Exception as exc:
            proposed = self._planner.shared_plan or self._planner._shared_input
            if proposed is not None:
                self._session._review_context["shared_plan_proposal"] = json.loads(to_json(proposed))
            elif name in ("plan_shared", "plan_bundle"):
                responses = list((self.output_dir / "shared_planning").glob("*/response-*.txt"))
                if responses:
                    response = max(responses, key=lambda p: p.stat().st_mtime_ns)
                    # Planner response budgets are bounded; do not copy oversized
                    # payloads or execute anything from this diagnostic context.
                    if response.stat().st_size <= self.policy.max_response_bytes:
                        self._session._review_context["last_shared_model_response"] = response.read_text(encoding="utf-8")
            self._session.exception(name, exc)
            raise

    def plan_shared(self, bundle):
        return self._call("plan_shared", bundle)

    def plan(self, bundle, table_id):
        result = self._call("plan", bundle, table_id)
        if not result.validation.executable:
            self._session._issues("planning", [{"code": i.code, "message": i.message, "table_id": table_id}
                                                for i in result.validation.issues])
        return result

    def compile_dataset(self, bundle, results):
        plan = self._call("compile_dataset", bundle, results)
        if plan is not None:
            try:
                self._session.certify(bundle, results, self.registry, plan, self.policy, preserve_reviews=True)
            except Exception as exc:
                self._session.exception("construction", exc)
                raise
        else:
            self._session._issues("planning", [{"table_id": r.table_id, "code": i.code, "message": i.message}
                                               for r in results if not r.validation.executable for i in r.validation.issues] or
                                              [{"message": "No complete executable dataset plan"}])
        return plan

    def plan_bundle(self, bundle):
        results = self._call("plan_bundle", bundle)
        # The core shared planner already finalized this plan. Certify that saved
        # artifact rather than calling the compiler a second time here.
        if all(r.validation.executable for r in results) and self.shared_plan is not None:
            plan = json.loads((self.output_dir / "generation_plan.json").read_text(encoding="utf-8"))
            try:
                self._session.certify(bundle, results, self.registry, plan, self.policy, preserve_reviews=True)
            except Exception as exc:
                self._session.exception("construction", exc)
                raise
        else:
            self._session._issues("planning", [{"table_id": r.table_id, "code": i.code, "message": i.message}
                                               for r in results if not r.validation.executable for i in r.validation.issues] or
                                              [{"message": "No executable shared dataset plan to certify"}])
        return results


class _ProposalObserver:
    """Surface explicit model uncertainty before it can become a repair prompt.

    The observer makes no additional requests and never edits a response. Its
    temporary provider adapter is restored even when planning raises an error.
    """
    def __init__(self, provider, session, byte_limit, bundle, registry):
        self.provider, self.session, self.byte_limit = provider, session, byte_limit
        self.bundle, self.registry = bundle, registry

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def complete(self, request):
        response = self.provider.complete(request)
        if len(response.text.encode()) > self.byte_limit:
            return response  # Existing provider-size validation owns this case.
        try:
            proposal = json.loads(response.text)
        except (ValueError, TypeError):
            return response  # Routine JSON repair retains the existing behaviour.
        if isinstance(proposal, dict) and isinstance(proposal.get("unresolved"), list) and proposal["unresolved"]:
            self.session._review_context = dict(self.session._review_context or {}, model_proposal=proposal,
                                                model=response.model)
            self.session._issues("model_uncertainty", [{"message": str(reason)} for reason in proposal["unresolved"]],
                                 category="semantic_clarification")
            return response
        if {"resources", "assignments", "relationships"} <= set(request.response_schema.get("properties", {})):
            from ..shared_planning import validate_shared
            try:
                validate_shared(self.bundle, proposal, self.registry)
            except (ValueError, TypeError) as exc:
                self.session._review_context = dict(self.session._review_context or {}, model_proposal=proposal,
                                                    model=response.model)
                self.session._issues("model_requirement", [{"message": str(exc)}], category="unsupported_or_infeasible_requirement")
        return response
