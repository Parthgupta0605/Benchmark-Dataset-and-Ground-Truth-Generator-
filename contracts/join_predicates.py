"""Independent visible-predicate observations from accepted declarations.

No rendering/generator function or inferred canonical value is used to decide a
visible match. SQLite stores distinct value pairs; ordinal pairs remain queryable.
Identity agreement is a separate intersection with private lineage.
"""
from decimal import Decimal
from fractions import Fraction
import json
import math

from .models import occurrence_definition


def _selected(rep):
    if rep["scope"] == "row":
        return rep["alternatives"]
    if rep["selected"] is None:
        return [{"kind": "identity"}]
    return [v for v in rep["alternatives"] if v["id"] == rep["selected"]]


def _normalizer(rep, definition, dtype):
    from .join_observations import value_token
    variants = _selected(rep)
    if len(variants) == 1 and variants[0]["kind"] == "identity":
        return lambda token: token
    if any(v["kind"] not in ("identity", "mapping") for v in variants):
        raise ValueError("Row/method normalization needs an explicit reviewed matching policy")
    inverse = {}
    def put(visible, canonical):
        if visible in inverse and inverse[visible] != canonical:
            raise ValueError("Ambiguous/noninjective visible mapping cannot recover canonical meaning")
        inverse[visible] = canonical
    for v in variants:
        if v.get("weight") == 0:
            continue
        if v["kind"] == "identity":
            support = definition.parameters.get("values")
            if definition.constraints.get("enum"):
                support = definition.constraints["enum"]
            if support is None:
                raise ValueError("Row identity/mapping mixture needs a finite declared canonical vocabulary")
            for value in support.value:
                token = value_token(value, dtype)
                if token is not None:
                    put(token, token)
        else:
            for canonical, visible in v["mapping"].items():
                canonical = value_token(json.loads(canonical), dtype)
                visible = value_token(visible, dtype)
                if visible is not None:
                    put(visible, canonical)
    def normalize(token):
        if token not in inverse:
            raise ValueError("Visible value is outside accepted normalization support")
        return inverse[token]
    return normalize


def normalized_reference_matches(source, target, source_rep, target_rep, source_definition, target_definition):
    """An actual referenced row, with only explicitly accepted finite renderings."""
    from .join_observations import value_token
    a, b = value_token(source, source_definition.dtype), value_token(target, target_definition.dtype)
    if a is None or b is None:
        return False
    return _normalizer(source_rep, source_definition, source_definition.dtype)(a) == _normalizer(
        target_rep, target_definition, target_definition.dtype)(b)


def measure_visible_predicate(db, pair, columns, bindings, registry):
    """Measure one declared predicate; explicit refusal leaves it unverified."""
    a, b = (pair[side]["column_ids"][0] for side in ("source", "target"))
    kind = pair["predicate"]["kind"]
    db.execute("DROP TABLE IF EXISTS temp.predicate_values")
    db.execute("CREATE TEMP TABLE predicate_values(s TEXT,t TEXT,ns INTEGER,nt INTEGER,PRIMARY KEY(s,t))")
    reason = "Accepted visible predicate evaluated independently; no canonical values used for matching"
    try:
        if kind == "equality":
            db.execute("INSERT INTO predicate_values SELECT s.value,t.value,s.n,t.n FROM frequencies s JOIN frequencies t ON s.value=t.value WHERE s.col=? AND t.col=? AND s.predicate='visible' AND t.predicate='visible'", (a, b))
        elif kind in ("declared_value_normalization", "declared_case_normalization"):
            db.execute("DROP TABLE IF EXISTS temp.normalized_values")
            db.execute("CREATE TEMP TABLE normalized_values(side TEXT,value TEXT,norm TEXT,n INTEGER,PRIMARY KEY(side,value))")
            db.execute("CREATE INDEX temp.normalized_lookup ON normalized_values(side,norm)")
            for side, col in (("source", a), ("target", b)):
                definition = occurrence_definition(registry.get(bindings[col].contract), bindings[col])
                if kind == "declared_case_normalization":
                    if columns[col].dtype != "string":
                        raise ValueError("Case normalization requires strings")
                    from .join_observations import value_token
                    def normalize(token):
                        return value_token(json.loads(token[len("string:"):]).casefold(), "string")
                else:
                    normalize = _normalizer(pair["representations"][side], definition, columns[col].dtype)
                for token, count in db.execute("SELECT value,n FROM frequencies WHERE col=? AND predicate='visible'", (col,)):
                    norm = normalize(token)
                    if norm is not None:
                        db.execute("INSERT INTO normalized_values VALUES (?,?,?,?)", (side, token, norm, count))
            db.execute("INSERT INTO predicate_values SELECT s.value,t.value,s.n,t.n FROM normalized_values s JOIN normalized_values t ON s.norm=t.norm WHERE s.side='source' AND t.side='target'")
        elif kind == "affine_tolerance":
            if any(columns[c].dtype not in ("integer", "decimal") for c in (a, b)):
                raise ValueError("Affine predicates require numeric columns")
            factor = Fraction(pair["predicate"]["factor"])
            offset = Fraction(pair["predicate"]["offset"])
            tolerance = Fraction(pair["predicate"]["absolute_tolerance_target_units"])
            if not factor or tolerance < 0:
                raise ValueError("Invalid affine predicate")
            db.execute("DROP TABLE IF EXISTS temp.numeric_targets")
            db.execute("CREATE TEMP TABLE numeric_targets(token TEXT PRIMARY KEY,value TEXT,approx REAL,n INTEGER)")
            db.execute("CREATE INDEX temp.numeric_range ON numeric_targets(approx)")
            def numeric(token):
                if not token.startswith("numeric:"):
                    raise ValueError("Non-numeric visible value")
                value = Decimal(token[len("numeric:"):])
                if abs(value.as_tuple().exponent) > 10000 or len(value.as_tuple().digits) > 10000:
                    raise ValueError("Numeric precision exceeds bounded exact-predicate budget")
                if not math.isfinite(float(value)):
                    raise ValueError("Numeric magnitude exceeds supported candidate-index range")
                return value
            for token, count in db.execute("SELECT value,n FROM frequencies WHERE col=? AND predicate='visible'", (b,)):
                value = numeric(token)
                db.execute("INSERT INTO numeric_targets VALUES (?,?,?,?)", (token, str(value), float(value), count))
            for token, count in db.execute("SELECT value,n FROM frequencies WHERE col=? AND predicate='visible'", (a,)):
                value = Fraction(numeric(token)) * factor + offset
                lower, upper = float(value - tolerance), float(value + tolerance)
                if not math.isfinite(lower) or not math.isfinite(upper):
                    raise ValueError("Affine window exceeds supported candidate-index range")
                lower, upper = math.nextafter(lower, -math.inf), math.nextafter(upper, math.inf)
                for other, raw, n in db.execute("SELECT token,value,n FROM numeric_targets WHERE approx>=? AND approx<=?", (lower, upper)):
                    # REAL is only an outward-rounded candidate index. The final
                    # predicate uses exact rational arithmetic, never float equality.
                    if abs(Fraction(Decimal(raw)) - value) <= tolerance:
                        db.execute("INSERT INTO predicate_values VALUES (?,?,?,?)", (token, other, count, n))
        else:
            raise ValueError("Registered transforms need an independently reviewed visible matching method")
    except (ValueError, OverflowError, ArithmeticError) as exc:
        return {"kind": kind, "status": "not_measured", "reason": str(exc)}

    join_rows = db.execute("SELECT COALESCE(SUM(ns*nt),0) FROM predicate_values").fetchone()[0]
    source_rows = db.execute("SELECT COALESCE(SUM(n),0) FROM frequencies WHERE col=? AND predicate='visible' AND value IN (SELECT s FROM predicate_values)", (a,)).fetchone()[0]
    target_rows = db.execute("SELECT COALESCE(SUM(n),0) FROM frequencies WHERE col=? AND predicate='visible' AND value IN (SELECT t FROM predicate_values)", (b,)).fetchone()[0]
    per_source = db.execute("SELECT COALESCE(MAX(n),0) FROM (SELECT SUM(nt) n FROM predicate_values GROUP BY s)").fetchone()[0]
    per_target = db.execute("SELECT COALESCE(MAX(n),0) FROM (SELECT SUM(ns) n FROM predicate_values GROUP BY t)").fetchone()[0]
    agreement = db.execute("""SELECT COALESCE(SUM(s.n*t.n),0) FROM
        (SELECT visible,lineage,COUNT(*) n FROM cells WHERE col=? AND lineage IS NOT NULL GROUP BY visible,lineage) s
        JOIN predicate_values p ON p.s=s.visible JOIN
        (SELECT visible,lineage,COUNT(*) n FROM cells WHERE col=? AND lineage IS NOT NULL GROUP BY visible,lineage) t
        ON t.visible=p.t AND t.lineage=s.lineage""", (a, b)).fetchone()[0]
    totals = {}
    for side, col, matched in (("source", a, source_rows), ("target", b, target_rows)):
        rows, nonnull = db.execute("SELECT COUNT(*),COUNT(visible) FROM cells WHERE col=?", (col,)).fetchone()
        distinct = db.execute("SELECT COUNT(*) FROM frequencies WHERE col=? AND predicate='visible'", (col,)).fetchone()[0]
        totals[side] = {"rows": rows, "nonnull_rows": nonnull, "null_rows": rows - nonnull,
            "distinct_nonnull": distinct,
            "matched_rows": matched, "coverage_nonnull": matched / nonnull if nonnull else None,
            "coverage_all_rows": matched / rows if rows else None}
    return {"kind": kind, "status": "measured", "reason": reason, "nulls": "do_not_match",
        "multiset_join_rows": join_rows, **totals,
        "observed_cardinality": "no_matches" if not join_rows else ("many" if per_target > 1 else "one") + "_to_" + ("many" if per_source > 1 else "one"),
        "maximum_matches_per_source_row": per_source, "maximum_matches_per_target_row": per_target,
        "lineage_consistent_join_rows": agreement, "non_lineage_value_matches": join_rows - agreement,
        "distinct_value_pair_count": db.execute("SELECT COUNT(*) FROM predicate_values").fetchone()[0],
        "row_evidence": "private cells: evaluate the declared visible predicate on both non-null values; intersect lineage separately"}
