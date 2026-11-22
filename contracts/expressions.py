"""Small typed expression language: no eval, and Decimal for arithmetic."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP

from .models import Expression

OPS = {"add": (2, None), "multiply": (2, None), "subtract": (2, 2), "divide": (2, 2)}
ROUNDING = {"half_even": ROUND_HALF_EVEN, "half_up": ROUND_HALF_UP}


def numeric_expression_schema(columns):
    """Recursive numeric AST grammar shared by semantic response schemas.

    Numeric operands have an unambiguous legacy shorthand. Strings must be
    explicit column/literal objects; booleans and arbitrary operations are not ASTs.
    Definitions are installed at the enclosing response schema root.
    """
    node_ref = {"$ref": "#/$defs/numeric_expression_node"}
    operations = []
    for op, (minimum, maximum) in OPS.items():
        args = {"type": "array", "items": node_ref, "minItems": minimum}
        if maximum is not None:
            args["maxItems"] = maximum
        operations.append({"type": "object", "properties": {"op": {"enum": [op]}, "args": args},
            "required": ["op", "args"], "additionalProperties": False})
    literal = {"anyOf": [{"type": "number"}, {"type": "string",
        "pattern": r"^\s*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\s*$"}]}
    return {"$ref": "#/$defs/numeric_expression_operation"}, {
        "numeric_expression_operation": {"oneOf": operations},
        "numeric_expression_node": {"anyOf": [
            {"type": "object", "properties": {"column": {"enum": list(columns)}},
                "required": ["column"], "additionalProperties": False},
            {"type": "object", "properties": {"literal": literal},
                "required": ["literal"], "additionalProperties": False},
            {"$ref": "#/$defs/numeric_expression_operation"}, {"type": "number"}]}}


def normalize_expression(expr):
    """Canonicalize only finite numeric operand shorthand; never infer an input.

    Output always uses the existing expression-node representation. Unknown
    operators, strings, booleans, nonfinite literals and arity errors still fail.
    """
    def visit(node):
        if isinstance(node, Expression):
            node = node.__dict__
        if type(node) in (int, float):
            if not Decimal(str(node)).is_finite():
                raise ValueError("literal must be a finite decimal")
            return {"literal": node}
        if not isinstance(node, dict):
            raise ValueError("expression node must be an object or a finite number")
        if set(node) in ({"column"}, {"literal"}):
            return dict(node)
        if set(node) == {"op", "args"} and isinstance(node["args"], list):
            return {"op": node["op"], "args": [visit(arg) for arg in node["args"]]}
        raise ValueError("unsupported expression node")
    result = visit(expr)
    expression_columns(result)
    return result


def expression_columns(expr: Expression | dict) -> list[str]:
    data = expr.__dict__ if isinstance(expr, Expression) else expr
    if not isinstance(data, dict):
        raise ValueError("expression node must be an object")
    if set(data) == {"column"} and isinstance(data["column"], str):
        return [data["column"]]
    if set(data) == {"literal"} and type(data["literal"]) in (int, float, str):
        try:
            if not Decimal(str(data["literal"])).is_finite():
                raise ValueError("non-finite literal")
        except Exception as exc:
            raise ValueError("literal must be a finite decimal") from exc
        return []
    if set(data) != {"op", "args"} or data["op"] not in OPS or not isinstance(data["args"], list):
        raise ValueError("unsupported expression operation")
    minimum, maximum = OPS[data["op"]]
    if len(data["args"]) < minimum or (maximum is not None and len(data["args"]) > maximum):
        raise ValueError("wrong expression arity")
    return sorted({column for arg in data["args"] for column in expression_columns(arg)})


def evaluate(expr: Expression | dict, values: dict, scale: int | None = None, rounding="half_even") -> Decimal:
    expression_columns(expr)
    def visit(node):
        node = node.__dict__ if isinstance(node, Expression) else node
        if "column" in node:
            return Decimal(str(values[node["column"]]))
        if "literal" in node:
            return Decimal(str(node["literal"]))
        args = [visit(a) for a in node["args"]]
        if node["op"] == "add":
            return sum(args, Decimal(0))
        if node["op"] == "multiply":
            result = Decimal(1)
            for arg in args:
                result *= arg
            return result
        return args[0] - args[1] if node["op"] == "subtract" else args[0] / args[1]
    result = visit(expr)
    if scale is not None:
        if type(scale) is not int or not 0 <= scale <= 8 or rounding not in ROUNDING:
            raise ValueError("invalid decimal rounding policy")
        result = result.quantize(Decimal(1).scaleb(-scale), rounding=ROUNDING[rounding])
    return result
