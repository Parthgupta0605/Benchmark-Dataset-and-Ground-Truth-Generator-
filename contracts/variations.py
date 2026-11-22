"""Contract-declared rendering. Arithmetic and inheritance always use canonical data."""
import hashlib
import json
import math
import random
from decimal import Decimal, InvalidOperation, localcontext

from .expressions import ROUNDING
from .method_builder import sample_records, typed
from .models import to_json
from .validator import parameter_errors


def stream(seed, *namespace):
    return random.Random(int(hashlib.sha256(to_json([seed, *namespace]).encode()).hexdigest(), 16))


def variation_errors(definition, registry):
    errors, seen = [], set()
    variants = definition.allowed_variations
    weighted = any(v.weight is not None for v in variants)
    unit_variations = [v for v in variants if v.unit is not None or v.category == "unit"]
    if unit_variations and definition.variation_scope != "column":
        errors.append("Unit variations must use column scope; row-level mixtures are unsupported")
    if weighted and (any(v.weight is None for v in variants) or
                     not any(v.weight is not None and v.weight > 0 for v in variants) or
                     not math.isfinite(sum(v.weight or 0 for v in variants))):
        errors.append("selection weights must be supplied for every alternative and have a positive total")
    for v in variants:
        if definition.canonical_unit and definition.dtype in ("integer", "decimal") and v.kind != "identity" and v.unit is None:
            errors.append(v.id + ": numeric unit-bearing variations require an explicit output unit")
        if v.category == "abbreviation" and definition.dtype != "string":
            errors.append(v.id + ": abbreviations require a string attribute")
        if v.unit is not None or v.category == "unit":
            try:
                from .unit_rules import conversion
                if not definition.canonical_unit or not v.unit or definition.dtype not in ("integer", "decimal"):
                    raise ValueError("Unit variations require numeric values and explicit canonical/output units")
                if v.kind not in ("identity", "affine"):
                    raise ValueError("Prototype unit conversions must be identity or verified affine transformations")
                expected_factor, expected_offset = conversion(definition.canonical_unit, v.unit)
                if abs(Decimal(v.factor) - expected_factor) > Decimal("1e-9") or abs(Decimal(v.offset) - expected_offset) > Decimal("1e-9"):
                    raise ValueError("Declared conversion disagrees with the registered units")
            except (ValueError, ArithmeticError) as exc:
                errors.append(v.id + ": " + str(exc))
        if not v.id.strip() or v.id in seen:
            errors.append("variation IDs must be nonempty and unique")
        seen.add(v.id)
        if v.weight is not None and (not math.isfinite(v.weight) or v.weight < 0):
            errors.append(v.id + ": weight must be finite and nonnegative")
        try:
            factor, offset, tolerance = map(Decimal, (v.factor, v.offset, v.tolerance))
            if not all(x.is_finite() for x in (factor, offset, tolerance)) or tolerance < 0:
                raise ValueError()
            if v.kind == "affine" and (factor == 0 or definition.dtype not in ("integer", "decimal")):
                raise ValueError()
            if v.rounding not in ROUNDING or (v.scale is not None and not 0 <= v.scale <= 8):
                raise ValueError()
        except (ValueError, InvalidOperation, TypeError):
            errors.append(v.id + ": invalid numeric transformation/rounding/tolerance")
        if v.kind != "affine" and (v.factor != "1" or v.offset != "0" or v.scale is not None):
            errors.append(v.id + ": numeric settings are only supported for affine variations")
        if v.kind == "mapping" and (not v.mapping or any(not typed(x, definition.dtype) for x in v.mapping.values())):
            errors.append(v.id + ": mapping must be nonempty and preserve the physical type")
        if v.kind == "mapping":
            for key in v.mapping:
                try:
                    if not typed(json.loads(key), definition.dtype):
                        raise ValueError()
                except (ValueError, TypeError):
                    errors.append(v.id + ": mapping keys must be JSON-encoded canonical values of the declared type")
        if v.kind == "method":
            method = registry.method(v.method) if v.method else None
            if not method or method.state != "accepted":
                errors.append(v.id + ": transformation method is unavailable or not accepted")
            elif method.spec.inputs != {"value": definition.dtype} or method.spec.outputs != {"value": definition.dtype}:
                errors.append(v.id + ": transformation needs one typed value input and output")
            elif method.spec.resources:
                errors.append(v.id + ": external transformation resources require verified resolution")
            else:
                errors.extend(parameter_errors({k: p.value for k, p in v.parameters.items()}, method.spec.parameter_schema))
        elif v.method or v.parameters:
            errors.append(v.id + ": method parameters require a method variation")
        if v.mapping and v.kind != "mapping":
            errors.append(v.id + ": mapping entries require a mapping variation")
    return errors


def select(definition, seed, column_id, *, row=None, forced=None):
    alternatives = definition.allowed_variations
    if forced is not None:
        matches = [v for v in alternatives if v.id == forced]
        if not matches:
            raise ValueError(column_id + ": selected variation is not in the contract: " + forced)
        return matches[0]
    if not alternatives:
        return None
    if len(alternatives) == 1:
        return alternatives[0]
    rng = stream(seed, "representation", column_id, row)
    return rng.choices(alternatives, weights=[v.weight for v in alternatives] if alternatives[0].weight is not None else None)[0]


def render(value, variation, definition, registry, seed, key):
    if value is None or variation is None or variation.kind == "identity":
        return value
    if variation.kind == "mapping":
        # JSON tokens distinguish booleans, strings, numbers and null. No implicit str coercion.
        token = to_json(value)
        if token not in variation.mapping:
            raise ValueError(variation.id + ": unavailable mapping for " + token)
        result = variation.mapping[token]
    elif variation.kind == "affine":
        with localcontext() as context:
            context.prec = 50
            exact = Decimal(str(value)) * Decimal(variation.factor) + Decimal(variation.offset)
            result = exact if variation.scale is None else exact.quantize(Decimal(1).scaleb(-variation.scale), rounding=ROUNDING[variation.rounding])
            if abs(result - exact) > Decimal(variation.tolerance):
                raise ValueError(variation.id + ": rounding exceeds declared output-unit tolerance")
            if definition.dtype == "integer" and result != result.to_integral_value():
                raise ValueError(variation.id + ": conversion does not preserve integer type")
            result = int(result) if definition.dtype == "integer" else str(result)
    else:
        result = sample_records(registry, variation.method, {k: p.value for k, p in variation.parameters.items()},
            [key], {"seed": seed, "contract_id": definition.id + ":variation:" + variation.id,
                    "inputs": [{"value": value}]})[0]["value"]
    if not typed(result, definition.dtype):
        raise ValueError(variation.id + ": transformation violates output type")
    return result
