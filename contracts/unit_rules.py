"""Small verified unit-conversion catalog, not implicit currency conversion."""
from decimal import Decimal, localcontext
from fractions import Fraction

UNITS = {
    "kg": ("mass", "1", "0"), "lb": ("mass", "0.45359237", "0"), "g": ("mass", "0.001", "0"),
    "m": ("length", "1", "0"), "cm": ("length", "0.01", "0"), "km": ("length", "1000", "0"),
    "K": ("temperature", "1", "0"), "C": ("temperature", "1", "273.15"),
    "F": ("temperature", "5/9", "45967/180"),
}
ALIASES = {"°C": "C", "°F": "F", "degC": "C", "degF": "F",
    "Celsius": "C", "celsius": "C", "Fahrenheit": "F", "fahrenheit": "F"}
DESCRIPTORS = {"city", "string", "unit", "integer", "decimal", "boolean", "date", "datetime", "category"}


def same_unit(a, b):
    """Equivalence of reviewed aliases, never conversion/relabeling of numbers."""
    return isinstance(a, str) and isinstance(b, str) and ALIASES.get(a, a) == ALIASES.get(b, b)


def normalize_unit(value):
    symbol = ALIASES.get(value, value)
    if symbol not in UNITS:
        raise ValueError("Unregistered physical unit: " + str(value))
    return symbol


def unit_metadata(value, dtype):
    """Describe legacy metadata without rewriting accepted immutable definitions."""
    symbol = ALIASES.get(value, value)
    if value is None:
        return {"kind": "absent", "status": "not_declared", "symbol": None}
    if symbol in UNITS and dtype in ("integer", "decimal"):
        return {"kind": "physical_unit", "status": "registered", "symbol": symbol, "dimension": UNITS[symbol][0]}
    return {"kind": "semantic_descriptor" if value.lower() in DESCRIPTORS else "unverified_unit",
        "status": "unverified", "symbol": value, "reason": "Physical units require numeric values and a reviewed registry entry"}


def conversion(canonical_unit, output_unit):
    canonical_unit, output_unit = ALIASES.get(canonical_unit, canonical_unit), ALIASES.get(output_unit, output_unit)
    if canonical_unit in DESCRIPTORS or output_unit in DESCRIPTORS:
        raise ValueError("Datatype/category descriptors are not physical measurement units")
    if canonical_unit not in UNITS or output_unit not in UNITS:
        raise ValueError("Unit conversion requires a registered unit pair: " + str(canonical_unit) + " -> " + str(output_unit))
    if canonical_unit == output_unit:
        return Decimal(1), Decimal(0)
    a, b = UNITS[canonical_unit], UNITS[output_unit]
    if a[0] != b[0]:
        raise ValueError("Unit conversion dimensions are incompatible")
    with localcontext() as ctx:
        ctx.prec = 50
        factor = Fraction(a[1]) / Fraction(b[1])
        offset = (Fraction(a[2]) - Fraction(b[2])) / Fraction(b[1])
        return (Decimal(factor.numerator) / Decimal(factor.denominator),
                Decimal(offset.numerator) / Decimal(offset.denominator))
