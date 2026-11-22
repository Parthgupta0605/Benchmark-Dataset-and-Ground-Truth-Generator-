"""Shared hard constraints and generator support; independent of sample statistics."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import re

from .temporal import bound_value, temporal_grid
from .unit_rules import same_unit

CONSTRAINTS = {"unique", "nullable", "min", "max", "unit", "enum", "min_length", "max_length", "regex"}


def decimal_grid(parameters):
    scale = parameters["scale"]
    if type(scale) is not int or not 0 <= scale <= 8:
        raise ValueError("Decimal scale must be an integer in [0,8]")
    factor = Decimal(10) ** scale
    low = int((Decimal(str(parameters["min"])) * factor).to_integral_value(rounding=ROUND_CEILING))
    high = int((Decimal(str(parameters["max"])) * factor).to_integral_value(rounding=ROUND_FLOOR))
    if low > high:
        raise ValueError("Decimal bounds contain an empty representable grid")
    return low, high, factor


def constraint_errors(definition):
    errors = []
    unknown = set(definition.constraints) - CONSTRAINTS
    if unknown:
        errors.append("Unsupported constraints: " + ", ".join(sorted(unknown)))
    for name, parameter in definition.constraints.items():
        value = parameter.value
        if name in ("unique", "nullable") and type(value) is not bool:
            errors.append(name + " must be boolean")
        if name in ("min_length", "max_length") and (definition.dtype != "string" or type(value) is not int or value < 0):
            errors.append(name + " requires a nonnegative integer and a string column")
        if name == "regex":
            try:
                if definition.dtype != "string" or not isinstance(value, str) or len(value) > 256:
                    raise ValueError()
                re.compile(value)
            except (ValueError, re.error):
                errors.append("regex requires a valid bounded string pattern")
        if name == "enum":
            from .method_builder import typed
            if not isinstance(value, list) or not value or any(not typed(v, definition.dtype) for v in value):
                errors.append("enum requires nonempty typed values")
        if name in ("min", "max"):
            try:
                if definition.dtype not in ("integer", "decimal", "date", "datetime"):
                    raise ValueError()
                parsed = bound_value(definition.dtype, value)
                if isinstance(parsed, Decimal) and not parsed.is_finite():
                    raise ValueError()
            except (ValueError, TypeError, ArithmeticError):
                errors.append(name + " requires a valid bound for the column type")
        if name == "unit":
            if not isinstance(value, str) or not value.strip():
                errors.append("unit must be a nonempty string")
            elif not same_unit(value, definition.canonical_unit):
                errors.append("unit constraint must agree with canonical_unit")
    low, high = (definition.constraints.get(k) for k in ("min_length", "max_length"))
    if low and high and type(low.value) is int and type(high.value) is int and low.value > high.value:
        errors.append("min_length exceeds max_length")
    context_unit = definition.identity.context.get("unit")
    if context_unit and not same_unit(definition.canonical_unit, context_unit):
        errors.append("identity unit must agree with canonical_unit")
    return errors


def check_support(definition, value):
    if value is None or definition.method is None:
        return
    method = definition.method.id
    params = {k: p.value for k, p in definition.parameters.items()}
    if method in ("sample_integer", "sample_decimal", "sample_normal", "sample_lognormal"):
        number = Decimal(str(value))
        if ("min" in params and number < Decimal(str(params["min"]))) or ("max" in params and number > Decimal(str(params["max"]))):
            raise ValueError("Value violates declared generator support bounds: " + definition.id)
        if method == "sample_lognormal" and number <= 0:
            raise ValueError("Value violates positive lognormal support")
    elif method == "sample_categorical":
        support = [v for v, weight in zip(params["values"], params["weights"]) if weight > 0]
        if value not in support:
            raise ValueError("Value violates declared categorical support")
    elif method == "sample_boolean":
        probability = params["probability_true"]
        if (probability == 0 and value is True) or (probability == 1 and value is False):
            raise ValueError("Value violates declared Bernoulli support")
    elif method in ("sample_date", "sample_datetime"):
        start, step, capacity = temporal_grid(definition.dtype, params)
        number = bound_value(definition.dtype, value)
        delta = (number - start).days if method == "sample_date" else int((number - start).total_seconds())
        if delta < 0 or delta % step or delta // step >= capacity:
            raise ValueError("Value violates declared temporal grid")
