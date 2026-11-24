"""Recover partial shared proposals using existing validators and typed synthetic laws."""
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from math import ceil, floor

from jsonschema import Draft202012Validator

from .models import PROTOTYPE_TYPES
from .registry import contract_id
from .shared_planning import handles
from .temporal import bound_value, format_timestamp
from .vocabulary_preparation import _rows


def law_priority(law):
    kind = law["kind"]
    if kind in ("copy", "formula", "aggregate", "mapping") or (kind == "vocabulary" and law.get("sources")):
        return 0
    return 2 if kind == "independent" else 1


def rank_intent(raw, schema):
    """Separate ranked alternatives from the single-writer compiler input."""
    intent = deepcopy(raw)
    preferences = intent.pop("preferred_rules", {})
    backups = intent.get("columns")
    backups = backups if isinstance(backups, dict) else {}
    intent["columns"] = dict(backups)
    slots = schema["properties"]["columns"]["properties"]
    preference_slots = schema["properties"]["preferred_rules"]["properties"]
    validator = Draft202012Validator(schema)
    issues, alternatives = [], {}
    if not isinstance(preferences, dict):
        issues.append({"reason": "preferred_rules must map writable handles to candidate lists"})
        preferences = {}
    for target, candidates in preferences.items():
        if target not in preference_slots or not isinstance(candidates, list) or not 1 <= len(candidates) <= 2:
            issues.append({"target": target, "reason": "invalid preferred candidate list"})
            continue
        candidate_schema = preference_slots[target]["items"]
        valid = []
        for law in candidates:
            if validator.evolve(schema=candidate_schema).is_valid(law):
                valid.append(law)
            else:
                issues.append({"target": target, "proposal": law, "reason": "candidate does not match the typed interface"})
        if valid:
            ordered = sorted(valid, key=law_priority)
            intent["columns"][target] = ordered[0]
            alternatives[target] = [law for law in ordered[1:] if law != ordered[0]]
            if target in backups and backups[target] not in ordered:
                alternatives[target].append(backups[target])
    valid_backups = {target: law for target, law in backups.items()
                     if target in slots and isinstance(law, dict) and law.get("kind") == "independent"
                     and validator.evolve(schema=slots[target]).is_valid(law)}
    audit = {"missing_independent_backups": sorted(set(slots) - valid_backups.keys()),
             "invalid_candidates": issues, "proposed_targets": sorted(preferences)}
    return intent, alternatives, valid_backups, audit


def default_law(column, rows, policy, facts):
    """Choose a mechanical generator using only type and enforceable bounds."""
    dtype = column.dtype
    if dtype not in PROTOTYPE_TYPES:
        raise ValueError("No default generator for " + dtype)
    limit = max(1000, rows)
    if dtype == "string":
        if "enum" in facts:
            values = list(dict.fromkeys(facts["enum"]))
            method, parameters = "sample_categorical", {"values": values, "weights": [1] * len(values)}
        elif facts.get("max_length") == 0:
            method, parameters = "sample_categorical", {"values": [""], "weights": [1]}
        else:
            length = max(facts.get("min_length", 0), min(8, facts.get("max_length", 8)))
            width = min(length, 32)
            method = "formatted_identifier"
            parameters = {"alphabet": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "width": width,
                          "prefix": "X" * (length - width), "suffix": "", "start": 0}
    elif dtype == "boolean":
        allowed = facts.get("enum", [False, True])
        method = "sample_boolean"
        parameters = {"probability_true": 0.5 if len(set(allowed)) > 1 else float(allowed[0])}
    elif dtype in ("integer", "decimal"):
        low, high = facts.get("min"), facts.get("max")
        if "enum" in facts:
            value = next((v for v in facts["enum"] if
                          (low is None or Decimal(str(v)) >= Decimal(str(low))) and
                          (high is None or Decimal(str(v)) <= Decimal(str(high)))), None)
            if value is None:
                raise ValueError("No enumerated value within numeric bounds")
            low = high = value
        if low is None:
            low = min(0, float(high) - limit) if high is not None else 0
        if high is None:
            high = max(limit, float(low) + limit)
        if dtype == "integer":
            method, parameters = "sample_integer", {"min": ceil(Decimal(str(low))), "max": floor(Decimal(str(high)))}
        else:
            precision = max(-Decimal(str(v)).normalize().as_tuple().exponent for v in (low, high))
            scale = min(8, max(2, precision))
            method = "sample_decimal"
            parameters = {"min": float(low), "max": float(high), "scale": scale}
    else:
        anchor = date.fromisoformat(policy.reference_date or "2020-01-01")
        if dtype == "datetime":
            anchor = datetime.combine(anchor, datetime.min.time(), timezone.utc)
        start = bound_value(dtype, facts["min"]) if "min" in facts else None
        end = bound_value(dtype, facts["max"]) if "max" in facts else None
        if "enum" in facts:
            values = (bound_value(dtype, item) for item in facts["enum"])
            value = next((v for v in values if (start is None or v >= start) and (end is None or v <= end)), None)
            if value is None:
                raise ValueError("No enumerated value within temporal bounds")
            start = end = value
        window = timedelta(days=min(limit, 36500))
        if start is None:
            start = min(anchor, end) if end is not None else anchor
        if end is None:
            latest = datetime.max.replace(tzinfo=timezone.utc) if dtype == "datetime" else date.max
            end = start + min(window, latest - start)
        render = format_timestamp if dtype == "datetime" else date.isoformat
        method = "sample_" + dtype
        parameters = {"start": render(start), "end": render(end)}
        if dtype == "datetime":
            parameters["step_seconds"] = 1
    return {"kind": "independent", "rationale": "Synthetic typed default after an unusable or missing model rule.",
            "method_id": method, "parameters": parameters}


def recover_intent(bundle, raw, hints, policy, schema, evaluate, hard_requirements, original_error,
                   *, registry, alternatives=None, model_backups=None):
    """Retain executable rules, using local compilation to isolate a failed component."""
    attrs = handles(bundle)
    slots = schema["properties"]["columns"]["properties"]
    validator = Draft202012Validator(schema)
    proposed = raw.get("columns")
    proposed = dict(proposed) if isinstance(proposed, dict) else {}
    alternatives, model_backups = alternatives or {}, model_backups or {}
    defaults, replacements, omissions = {}, {}, []
    required_pairs = {(rule["source"], rule["target"]) for rule in hints.get("required_value_overlaps", [])}
    protected = {handle for pair in required_pairs for handle in pair}
    source_rules = {}
    for rule in hard_requirements:
        if rule["hard"]:
            source_rules.setdefault(rule["column_id"], []).append(rule)

    def rejection(target, law):
        if law is None:
            return "missing model rule"
        if not validator.evolve(schema=slots[target]).is_valid(law):
            return "invalid model rule"
        if law["kind"] == "copy" and law["source"]["attribute_ref"] == target:
            return "self-copy"
        sources = [law["source"]] if law["kind"] == "copy" else law.get("sources", [])
        for source in sources:
            if source["attribute_ref"] not in attrs:
                return "unknown source: " + source["attribute_ref"]
        return None

    for target in slots:
        table, column = attrs[target]
        facts = {f.predicate: f.value for f in column.facts}
        for rule in source_rules.get(column.id, []):
            if rule["kind"] in ("date_after", "functional_mapping") and not rule["parameters"].get("allow_identity"):
                protected.add(target)
            if rule["kind"] in ("date_interval", "datetime_interval"):
                from .temporal import bound_value
                for key, param, tighter in (("min", "start", max), ("max", "end", min)):
                    value = rule["parameters"][param]
                    facts[key] = tighter((facts[key], value), key=lambda v: bound_value(column.dtype, v)) if key in facts else value
        if target not in protected:
            defaults[target] = (column, _rows(table, hints), facts)
        law = proposed.get(target)
        reason = rejection(target, law)
        if reason:
            candidates = [*alternatives.get(target, []), model_backups.get(target)]
            alternate = next((item for item in candidates if not rejection(target, item)), None)
            if alternate is not None:
                proposed[target] = alternate
                omissions.append({"section": "columns", "target": target, "item": law, "reason": reason})
                continue
            if target in protected:
                raise ValueError("No usable model rule for an explicit requirement: " + target)
            replacements[target] = reason
    for target in sorted(set(proposed) - slots.keys()):
        omissions.append({"section": "columns", "target": target, "reason": "outside model-owned columns"})

    intent = {"resources": [], "columns": {target: law for target, law in proposed.items()
              if target in slots and target not in replacements}, "relationships": [], "unresolved": []}
    for section in ("resources", "relationships", "correspondences"):
        items = raw.get(section, [])
        item_schema = schema["properties"][section]["items"]
        for item in items if isinstance(items, list) else ():
            if validator.evolve(schema=item_schema).is_valid(item):
                intent.setdefault(section, []).append(item)
            else:
                omissions.append({"section": section, "reason": "invalid model item"})
    for item in raw.get("unresolved", []) if isinstance(raw.get("unresolved"), list) else ():
        if isinstance(item, str):
            omissions.append({"section": "unresolved", "reason": item})
    for section in ("value_domains", "representations"):
        entries = raw.get(section, {})
        if not isinstance(entries, dict):
            omissions.append({"section": section, "item": entries, "reason": "expected a map keyed by column"})
            continue
        entry_slots = schema["properties"][section]["properties"]
        for target, entry in entries.items():
            if target in entry_slots and validator.evolve(schema=entry_slots[target]).is_valid(entry):
                intent.setdefault(section, {})[target] = entry
            else:
                omissions.append({"section": section, "target": target, "item": entry,
                                  "reason": "invalid or unsupported typed item"})
    if "assumptions" in raw and validator.evolve(schema=schema["properties"]["assumptions"]).is_valid(raw["assumptions"]):
        intent["assumptions"] = raw["assumptions"]

    from .shared_runtime import shared_table_order
    table_rank = {tid: rank for rank, tid in enumerate(shared_table_order(bundle, None))}
    ordered_slots = sorted(slots, key=lambda target: table_rank[attrs[target][0].id])
    identities = {target: contract_id(attrs[target][1].identity) for target in slots if attrs[target][1].identity}
    fixed = {identities[target] for target in identities if registry.reusable(attrs[target][1].identity)}

    def test(candidate):
        candidate = deepcopy(candidate)
        covered = {endpoint for rel in candidate["relationships"] if rel["kind"] == "keyed_reuse" or rel.get("vocabulary")
                   for endpoint in (rel["source"], rel["target"])}
        substitutions = {}
        defined = set(fixed)
        for target in ordered_slots:
            identity = identities.get(target)
            if target in candidate["columns"] or target in covered:
                if identity is not None:
                    defined.add(identity)
                continue
            if target not in defaults or identity in defined:
                continue
            column, rows, facts = defaults[target]
            domain = candidate.get("value_domains", {}).get(target, {})
            candidate["columns"][target] = default_law(column, rows, policy, {**domain, **facts})
            substitutions[target] = replacements.get(target, "model rule cannot be compiled with retained rules")
            if identity is not None:
                defined.add(identity)
        used = {law["resource_id"] for law in candidate["columns"].values() if law["kind"] == "vocabulary"}
        used.update(rel["vocabulary"]["resource_id"] for rel in candidate["relationships"] if rel.get("vocabulary"))
        candidate["resources"] = [item for item in candidate["resources"] if item["id"] in used]
        return evaluate(candidate, substitutions), substitutions

    # A relationship without compatible declarations cannot be run as a join.
    columns = intent["columns"]
    for rel in intent["relationships"][:]:
        pair = rel["source"], rel["target"]
        if rel["kind"] != "value_overlap" or rel.get("vocabulary") or pair in required_pairs or pair[::-1] in required_pairs:
            continue
        laws = [columns.get(endpoint, {}) for endpoint in pair]
        if any(law.get("kind") != "vocabulary" for law in laws):
            intent["relationships"].remove(rel)
            omissions.append({"section": "relationships", "item": rel, "reason": "missing vocabulary bindings"})
    try:
        result, substitutions = test(intent)
    except (ValueError, TypeError, ArithmeticError):
        # Start from a feasible baseline, then admit proposals without model retries.
        baseline = {"resources": intent["resources"], "columns": {target: columns[target] for target in protected},
                    "relationships": [rel for rel in intent["relationships"] if
                                      (rel["source"], rel["target"]) in required_pairs or
                                      (rel["target"], rel["source"]) in required_pairs], "unresolved": []}
        result, substitutions = test(baseline)

        def admit(section, item):
            nonlocal baseline, result, substitutions
            trial = deepcopy(baseline)
            if section in ("columns", "value_domains", "representations"):
                trial.setdefault(section, {}).update(item)
            else:
                trial.setdefault(section, []).extend(item)
            try:
                result, substitutions = test(trial)
            except (ValueError, TypeError, ArithmeticError) as exc:
                omissions.append({"section": section, "item": item, "reason": str(exc)})
                if section == "columns":
                    replacements.update({target: str(exc) for target in item})
                return False
            else:
                baseline = trial
                return True

        eligible_backups = {target: law for target, law in model_backups.items() if target not in protected}
        if eligible_backups and not admit("columns", eligible_backups):
            for target, law in eligible_backups.items():
                admit("columns", {target: law})
        pending = {target: law for target, law in columns.items() if target not in protected}
        # Keep joint resources together and isolated from unrelated generators.
        for resource in sorted({law["resource_id"] for law in pending.values() if law["kind"] == "vocabulary"}):
            members = {target: law for target, law in pending.items() if law.get("resource_id") == resource}
            if admit("columns", members):
                for target in members:
                    pending.pop(target)
        ordered = sorted(pending.items(), key=lambda item: law_priority(item[1])) if alternatives else pending.items()
        for target, law in ordered:
            for candidate in [law, *alternatives.get(target, [])]:
                if not rejection(target, candidate) and admit("columns", {target: candidate}):
                    break
        for rel in intent["relationships"]:
            if rel not in baseline["relationships"]:
                admit("relationships", [rel])
        for section in ("correspondences", "assumptions"):
            for item in intent.get(section, []):
                admit(section, [item])
        for section in ("value_domains", "representations"):
            for target, item in intent.get(section, {}).items():
                admit(section, {target: item})
        result, substitutions = test(baseline)
    retained_resources = {item["id"] for item in result[0]["resources"]}
    omissions.extend({"section": "resources", "resource_id": resource["id"], "reason": "no retained bindings"}
                     for resource in intent["resources"] if resource["id"] not in retained_resources)
    return result, {"trigger": str(original_error), "defaulted_columns": substitutions, "omitted_model_items": omissions}
