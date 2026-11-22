"""Choose among model-declared variants to satisfy an explicit runtime requirement.

No generator, definition or new transform is authored here. Missing alternatives
remain a semantic preflight failure rather than a silently invented conversion.
"""
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal

from .unit_rules import conversion, unit_metadata
from .models import occurrence_definition


def select_required_variations(bundle, results, registry, scenario, spec):
    scenario = deepcopy(scenario)
    definitions = {b.column_id: occurrence_definition(registry.get(b.contract), b) for r in results for b in r.proposal.bindings}
    selections = []
    for rule in spec.get("requirements", []):
        if not rule["hard"] or rule["kind"] != "visible_unit":
            continue
        c, p = rule["column_id"], rule["parameters"]
        definition = definitions.get(c)
        if not definition or definition.variation_scope != "column":
            continue
        desired = unit_metadata(p["visible_unit"], definition.dtype)
        candidates = []
        for variant in definition.allowed_variations:
            if variant.kind not in ("identity", "affine") or unit_metadata(variant.unit, definition.dtype).get("symbol") != desired.get("symbol"):
                continue
            try:
                factor, offset = conversion(definition.canonical_unit, p["visible_unit"])
                if abs(Decimal(variant.factor) - factor) <= Decimal("1e-9") and abs(Decimal(variant.offset) - offset) <= Decimal("1e-9") and Decimal(variant.tolerance) <= Decimal(p["tolerance"]):
                    candidates.append(variant)
            except (ValueError, ArithmeticError):
                continue
        if not candidates:
            continue
        forced = scenario.setdefault("variations", {}).get(c)
        if forced and forced not in {v.id for v in candidates}:
            raise ValueError("Explicit variation restriction conflicts with hard visible-unit requirement: " + rule["id"])
        chosen = next(v for v in candidates if v.id == forced) if forced else sorted(candidates, key=lambda v: (v.kind != "identity", v.id))[0]
        scenario["variations"][c] = chosen.id
        selections.append({"requirement_id": rule["id"], "column_id": c, "selected": chosen.id,
            "evidence": rule["evidence"], "policy": "deterministic selection from already accepted model-declared alternatives"})
    return scenario, selections
