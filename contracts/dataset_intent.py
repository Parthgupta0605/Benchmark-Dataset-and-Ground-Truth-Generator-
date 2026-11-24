"""Reconcile model-authored dataset semantics before committing generation laws."""
from dataclasses import asdict


class HumanReviewRequired(ValueError):
    def __init__(self, reasons):
        self.report = {"status": "needs_human_review", "reasons": list(reasons),
                       "automatic_semantic_fallback": False}
        super().__init__("Dataset semantics need human review: " + "; ".join(reasons))


def canonical_reuse_targets(bundle, attrs, covered, registry):
    """Find nonstructural occurrences whose definition is already available in planning order."""
    from .registry import contract_id
    from .shared_runtime import shared_table_order

    table_rank = {tid: rank for rank, tid in enumerate(shared_table_order(bundle, None))}
    defined, reused = set(), set()
    for target, (_, column) in sorted(attrs.items(), key=lambda item: table_rank[item[1][0].id]):
        if column.primary_key or column.foreign_table or column.entity_path or column.identity is None:
            continue
        identity = contract_id(column.identity)
        if target in covered:
            defined.add(identity)
        elif identity in defined or registry.reusable(column.identity):
            reused.add(target)
    return reused


def reconcile(bundle, plan, registry):
    """Assignments are provisional in v4; explicit decisions own their outputs."""
    if plan.version != "4":
        if plan.decisions or plan.column_reviews or plan.representations or plan.correspondences or plan.value_domains:
            raise ValueError("Dataset decisions, domains and representations require SharedPlan version 4")
        return plan
    from .shared_planning import handles
    if plan.unresolved:
        raise HumanReviewRequired(plan.unresolved)
    attrs = handles(bundle)
    eligible = {h for h, (_, c) in attrs.items() if not c.primary_key and not c.foreign_table}
    decisions = {}
    for decision in plan.decisions:
        if decision.target not in eligible or decision.target in decisions or not decision.rationale.strip():
            raise ValueError("Dataset decision needs a unique nonstructural target and rationale: " + decision.target)
        if decision.kind == "representation":
            raise ValueError("Use representations for occurrence views; decisions select canonical value laws")
        decisions[decision.target] = decision
    reviews = {}
    for review in plan.column_reviews:
        if review.target not in eligible or review.target in reviews or not review.rationale.strip():
            raise ValueError("Semantic review needs a unique supplied target and rationale: " + review.target)
        reviews[review.target] = review
    if set(reviews) != eligible:
        raise ValueError("Global semantic review must cover every nonstructural column: " +
                         ", ".join(sorted(eligible - set(reviews))))
    reasons = list(plan.unresolved)
    reasons.extend(r.target + ": " + r.rationale for r in reviews.values() if r.disposition == "unresolved")
    reasons.extend(d.target + ": " + d.rationale for d in decisions.values() if d.kind == "unsupported_capability")
    if reasons:
        raise HumanReviewRequired(reasons)
    # Resolve ownership before resource preparation and group construction.
    plan.assignments = [a for a in plan.assignments if a.target not in decisions]
    covered = {a.target for a in plan.assignments}
    covered.update(getattr(r, side) for r in plan.relationships if r.kind == "keyed_reuse" for side in ("source", "target"))
    reused = canonical_reuse_targets(bundle, attrs, covered | decisions.keys(), registry)
    for target, review in reviews.items():
        c = attrs[target][1]
        expected = ("decision" if target in decisions else "inherited" if c.entity_path or target in reused
                    else "resource" if target in covered else None)
        if review.disposition != expected:
            raise ValueError("Semantic review does not match executable ownership: " + target +
                "; expected disposition=" + repr(expected) + ", got " + repr(review.disposition))
    for rel in plan.relationships:
        if rel.source in decisions or rel.target in decisions:
            raise ValueError("A derived output cannot also be written by a shared relationship: " + rel.id)
    for target, representation in plan.representations.items():
        if target not in eligible:
            raise ValueError("Representation target must be a supplied nonstructural column: " + target)
    if plan.value_domains:
        from jsonschema import Draft202012Validator
        from .shared_models import value_domain_schema
        for target, domain in plan.value_domains.items():
            if target not in eligible or attrs[target][1].entity_path:
                raise ValueError("Value domain target must own its canonical column: " + target)
            schema = value_domain_schema(attrs[target][1].dtype)
            error = next(Draft202012Validator(schema).iter_errors(domain), None)
            if error:
                raise ValueError(f"Invalid value domain for {target}: {error.message}")
    for resource in plan.resources:
        if set(resource.field_intents) - set(resource.fields) or set(resource.units) - set(resource.fields):
            raise ValueError("Resource intent/unit metadata references an unknown field: " + resource.id)
        for field, unit in resource.units.items():
            from .unit_rules import normalize_unit
            if resource.fields[field] not in ("integer", "decimal"):
                raise ValueError("Physical units require numeric resource fields")
            normalize_unit(unit)
    return plan


def coverage(bundle, plan):
    from .shared_planning import handles
    attrs = handles(bundle)
    return {"version": "1", "status": "covered_by_declared_laws" if plan.version == "4" else "legacy_not_reviewed",
            "reviewed_columns": len(plan.column_reviews),
            "nonstructural_columns": sum(not c.primary_key and not c.foreign_table for _, c in attrs.values()),
            "value_domains": plan.value_domains,
            "decisions": [asdict(d) for d in plan.decisions], "column_reviews": [asdict(r) for r in plan.column_reviews],
            "semantic_completeness": "not_proven; review covers declared decisions and supplied columns",
            "empirical_realism": "not_established"}


def relationship_inventory(bundle, plan, *, requirements=None):
    """Expose all supported axes without manufacturing certified join positives."""
    from .shared_planning import handles
    attrs = handles(bundle)
    by_id = {c.id: h for h, (_, c) in attrs.items()}
    result = [{"kind": "pk_fk", "source": h, "target": by_id[c.foreign_column],
               "basis": "schema_reference", "predicate": "equality"}
              for h, (_, c) in attrs.items() if c.foreign_table]
    for rel in plan.relationships:
        views = [plan.representations.get(rel.source), plan.representations.get(rel.target) or rel.rendering]
        kinds = {view.kind for view in views if view is not None}
        predicate = "unit_conversion" if "unit" in kinds else (
            "registered_transformation" if "method" in kinds else
            "case_normalized_equality" if "case" in kinds else
            "mapped_equality" if "mapping" in kinds else "equality")
        result.append({"id": rel.id, "kind": "shared_entity" if rel.kind == "keyed_reuse" else "value_overlap",
                       "source": rel.source, "target": rel.target, "predicate": predicate,
                       "basis": "model_hypothesis", "execution_relationship": rel.kind})
        if rel.kind == "value_overlap":
            supplied = any(r.get("source") == rel.source and r.get("target") == rel.target
                and r.get("metric") == rel.metric and r.get("target_overlap") == rel.target_overlap
                and r.get("tolerance") == rel.tolerance for r in requirements or [])
            result[-1]["target_provenance"] = ("user_requirement" if supplied else
                "model_hypothesis" if requirements is not None else "see_shared_plan_provenance")
            if rel.evidence.origin == "schema_explicit":
                result[-1].update(basis="user_requirement", target_provenance="user_requirement")
    for decision in plan.decisions:
        if decision.kind in ("independent", "unsupported_capability"):
            continue
        entry = {"kind": "value_dependency", "target": decision.target, "operation": decision.kind,
                 "sources": [asdict(source) for source in decision.sources], "basis": decision.provenance_class}
        if decision.kind == "determinant_sample":
            entry["dependency_type"] = "functional"
        result.append(entry)
    vocabulary_dependencies = [{"resource_id": resource.id, "resource_version": resource.version,
        "dependent_field": field, "determinant_fields": determinants, "dependency_type": "functional",
        "basis": resource.evidence.origin}
        for resource in plan.resources for field, determinants in resource.dependencies.items() if determinants]
    return {"relationships": result, "certification": "declarations_only",
            "vocabulary_dependencies": vocabulary_dependencies,
            "note": "Formulas/aggregates are value dependencies, not automatically invertible equality joins"}
