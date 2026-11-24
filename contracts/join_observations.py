"""Private, disk-backed measurements of declared joins; no discovery or utility score.

Equality counts include multiplicities and exclude nulls. Canonical equality is
not an assertion that an arbitrary visible transform can be inverted. Row
lineage remains a separate predicate, independent of coincidental value overlap.
"""
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path
import sqlite3

from .models import to_json
from .population_plan import reference_sources
from .registry import atomic_json

VERSION = "2"


def value_token(value, dtype):
    if value is None:
        return None
    if dtype in ("integer", "decimal"):
        # Decimal-valued JSON strings and integer JSON numbers compare numerically.
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError("Non-finite join value")
        if not number:
            return "numeric:0"
        parts = number.as_tuple()
        digits, exponent = list(parts.digits), parts.exponent
        while digits[-1] == 0:
            digits.pop(); exponent += 1
        return "numeric:" + ("-" if parts.sign else "") + "".join(map(str, digits)) + "e" + str(exponent)
    return dtype + ":" + to_json(value)


def _measure(db, source, target, predicate):
    totals = {}
    for label, col in (("source", source), ("target", target)):
        total, nonnull = db.execute(f"SELECT COUNT(*), COUNT({predicate}) FROM cells WHERE col=?", (col,)).fetchone()
        distinct = db.execute("SELECT COUNT(*) FROM frequencies WHERE col=? AND predicate=?", (col, predicate)).fetchone()[0]
        totals[label] = {"rows": total, "nonnull_rows": nonnull, "null_rows": total - nonnull, "distinct_nonnull": distinct}
    matched_source = matched_target = joins = matched_values = max_source = max_target = 0
    cursor = db.execute("SELECT a.n,b.n FROM frequencies a JOIN frequencies b ON a.value=b.value AND a.predicate=b.predicate WHERE a.col=? AND b.col=? AND a.predicate=?", (source, target, predicate))
    for a, b in cursor:
        matched_values += 1
        matched_source += a
        matched_target += b
        joins += a * b
        max_source, max_target = max(max_source, a), max(max_target, b)
    cardinality = "no_matches" if not joins else ("many" if max_source > 1 else "one") + "_to_" + ("many" if max_target > 1 else "one")
    for label, count in (("source", matched_source), ("target", matched_target)):
        totals[label].update(matched_rows=count, coverage_nonnull=count / totals[label]["nonnull_rows"] if totals[label]["nonnull_rows"] else None,
                             coverage_all_rows=count / totals[label]["rows"] if totals[label]["rows"] else None)
    return {"status": "measured", "nulls": "do_not_match", **totals,
            "matched_distinct_values": matched_values, "multiset_join_rows": joins,
            "observed_cardinality": cardinality,
            "maximum_matches_per_source_row": max_target, "maximum_matches_per_target_row": max_source}


def _key_alignment(db, pair, store, columns, predicate):
    """Count keyed row relationships separately from name/value equality and lineage."""
    if "alignment_keys" not in pair:
        return None
    db.execute("DROP TABLE IF EXISTS temp.aligned_values")
    db.execute("CREATE TEMP TABLE aligned_values(side TEXT,key TEXT,value TEXT,n INTEGER,PRIMARY KEY(side,key,value))")
    for side in ("source", "target"):
        key_column = pair["alignment_keys"][side]
        value_column = pair[side]["column_ids"][0]
        for chunk in store.scan(pair[side]["table_id"], 512):
            for _, canonical, parents, visible in chunk:
                from .entity_alignment import resolved_key
                path = pair.get("alignment_paths", {}).get(side, [])
                target = pair.get("alignment_target", key_column)
                member = {"key_column": key_column, "key_path": path, "key_target": target}
                key = value_token(resolved_key(member, canonical, parents, store, columns), columns[target].dtype)
                value = value_token(visible[value_column], columns[value_column].dtype)
                if key is not None and value is not None:
                    db.execute("INSERT INTO aligned_values VALUES (?,?,?,1) ON CONFLICT(side,key,value) DO UPDATE SET n=n+1", (side, key, value))
    intended = db.execute("SELECT COALESCE(SUM(s.n*t.n),0) FROM aligned_values s JOIN aligned_values t ON s.key=t.key WHERE s.side='source' AND t.side='target'").fetchone()[0]
    recovered = visible_differences = None
    if predicate["status"] == "measured":
        recovered, visible_differences = db.execute("""
            SELECT COALESCE(SUM(s.n*t.n),0), COALESCE(SUM(CASE WHEN s.value<>t.value THEN s.n*t.n END),0)
            FROM aligned_values s JOIN aligned_values t ON s.key=t.key
            JOIN predicate_values p ON p.s=s.value AND p.t=t.value
            WHERE s.side='source' AND t.side='target'
            """).fetchone()
    return {"status": "measured" if recovered is not None else "visible_predicate_not_measured",
        "basis": "explicit_equal_determinant_keys", "intended_row_pairs": intended,
        "recovered_row_pairs": recovered, "missed_row_pairs": intended - recovered if recovered is not None else None,
        "visible_different_recovered_row_pairs": visible_differences,
        "extra_value_matches": predicate["multiset_join_rows"] - recovered if recovered is not None else None,
        "entity_identity": "not_inferred_from_name_equality"}


def prepare_observations(bundle, proposals, registry, directory, store, report, manifest):
    from .ground_truth import declared_pairs, _file_hash
    proposals = list(proposals)
    document = declared_pairs(bundle, proposals, registry, manifest, report["tables"])
    bindings = {b.column_id: b for p in proposals for b in p.bindings}
    columns = {c.id: c for t in bundle.tables for c in t.columns}
    tables = {t.id: t for t in bundle.tables}
    owners = {c.id: t.id for t in bundle.tables for c in t.columns}
    sources = reference_sources(bundle, bindings)
    used = {p[side]["column_ids"][0] for p in document["pairs"] for side in ("source", "target")}

    @lru_cache(maxsize=128)
    def root_coordinate(col, ordinal):
        if col not in sources:
            return col, ordinal
        c = columns[col]
        if c.foreign_table:
            parent_ordinal = store.get(owners[col], ordinal)[1][col]
        else:
            owner, parent_ordinal = owners[col], ordinal
            for prop in bindings[col].entity_path:
                matches = [f for f in tables[owner].columns if f.foreign_table and f.entity_path == [prop]]
                if len(matches) != 1:
                    raise ValueError("Ambiguous inherited join lineage: " + col)
                fk = matches[0]
                parent_ordinal = store.get(owner, parent_ordinal)[1][fk.id]
                owner = fk.foreign_table
        return root_coordinate(sources[col], parent_ordinal)

    directory = Path(directory)
    private = directory / "private"
    private.mkdir(exist_ok=True)
    path = private / "join_observations.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA cache_size=-8192")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE cells(col TEXT, ordinal INTEGER, visible TEXT, canonical TEXT, lineage TEXT, PRIMARY KEY(col,ordinal))")
        for table in bundle.tables:
            selected = [c for c in table.columns if c.id in used]
            if not selected:
                continue
            for chunk in store.scan(table.id, 512):
                batch = []
                for ordinal, canonical, _, visible in chunk:
                    for c in selected:
                        batch.append((c.id, ordinal, value_token(visible[c.id], c.dtype), value_token(canonical[c.id], c.dtype),
                                      to_json(root_coordinate(c.id, ordinal)) if canonical[c.id] is not None else None))
                db.executemany("INSERT INTO cells VALUES (?,?,?,?,?)", batch)
        db.execute("CREATE TABLE frequencies(col TEXT,predicate TEXT,value TEXT,n INTEGER,PRIMARY KEY(col,predicate,value))")
        for predicate in ("visible", "canonical", "lineage"):
            db.execute(f"INSERT INTO frequencies SELECT col,?,{predicate},COUNT(*) FROM cells WHERE {predicate} IS NOT NULL GROUP BY col,{predicate}", (predicate,))
            db.execute(f"CREATE INDEX cells_{predicate} ON cells(col,{predicate})")
        measurements = []
        from .join_predicates import measure_visible_predicate
        for pair in document["pairs"]:
            a, b = pair["source"]["column_ids"][0], pair["target"]["column_ids"][0]
            basis = pair["evidence"]["basis"]
            lineage = _measure(db, a, b, "lineage") if basis == "declared_inheritance" else {"status": "not_implied_by_property_alone"}
            predicate = measure_visible_predicate(db, pair, columns, bindings, registry)
            if predicate["status"] == "measured" and lineage["status"] == "measured":
                predicate["intended_lineage_pairs"] = lineage["multiset_join_rows"]
                predicate["missed_lineage_pairs"] = lineage["multiset_join_rows"] - predicate["lineage_consistent_join_rows"]
            from .population_config import reference_cardinality
            unique_reference = any(reference_cardinality(columns[c]) for c in (a, b))
            measurements.append({"pair_id": pair["id"], "source_column": a, "target_column": b,
                "declared_cardinality": "one_to_one" if pair["kind"] == "pkfk" and unique_reference else
                    (("many_to_one" if pair.get("reference_direction") == "child_to_parent" else "one_to_many") if pair["kind"] == "pkfk" else "not_asserted"),
                "visible_equality": _measure(db, a, b, "visible"),
                "canonical_equality": _measure(db, a, b, "canonical"),
                "entity_lineage": lineage,
                "declared_visible_predicate": predicate,
                "row_evidence": {"database": "private/join_observations.sqlite3", "table": "cells", "row_key": ["col", "ordinal"],
                    "query": "Join source and target cells on the chosen non-null visible, canonical or lineage token; preserve both ordinals",
                    "frequencies_table": "frequencies", "pair_materialization": "query_on_demand; no quadratic row-pair JSON"}})
            alignment = _key_alignment(db, pair, store, columns, predicate)
            if alignment is not None:
                measurements[-1]["key_alignment"] = alignment
    db.close()
    # The connection is closed before hashing; finalized immutable files are sealed.
    record = {"version": VERSION, "scope": "declared_pairs_only", "statistics": "measured_properties_not_quality_scores",
              "non_exhaustive": True, "negatives": "not_generated", "pairs": measurements}
    atomic_json(private / "join_observations.json", record)
    manifest["join_observations"] = {"version": VERSION, "statistics_path": "private/join_observations.json",
        "statistics_sha256": _file_hash(private / "join_observations.json"), "evidence_path": "private/join_observations.sqlite3",
        "evidence_sha256": _file_hash(path)}


def attach_observations(document, directory, manifest):
    from .ground_truth import _file_hash, _hash
    metadata = manifest.get("join_observations")
    if metadata is None:
        return  # Legacy populations keep their original declarations-only behavior.
    for key in ("statistics", "evidence"):
        path = (Path(directory) / metadata[key + "_path"]).resolve()
        if not path.is_relative_to((Path(directory) / "private").resolve()) or _file_hash(path) != metadata[key + "_sha256"]:
            raise ValueError("Private join observation hash/path mismatch")
    stats = json.loads((Path(directory) / metadata["statistics_path"]).read_text(encoding="utf-8"))
    byid = {p["pair_id"]: p for p in stats["pairs"]}
    if len(byid) != len(stats["pairs"]) or set(byid) != {p["id"] for p in document["pairs"]}:
        raise ValueError("Measured join pair set differs from declarations")
    for pair in document["pairs"]:
        pair["observations"] = byid[pair["id"]]
        measured = pair["observations"]
        predicate_checked = measured["declared_visible_predicate"]["status"] == "measured"
        pair["certification"].update(status="materialized_predicate_measured" if predicate_checked else "lineage_measured_visible_predicate_unverified",
            visible_predicate_checked=predicate_checked, entity_lineage_checked=measured["entity_lineage"]["status"] == "measured",
            benchmark_certified=False)
        predicate = measured["declared_visible_predicate"]
        visible_matches = predicate.get("multiset_join_rows", measured["visible_equality"]["multiset_join_rows"]) if predicate_checked else None
        pair["certification"]["materialized_matching_rows"] = visible_matches
        pair["label_scope"] = "declared_relational_positive"
        pair["materialized_label"] = ("positive" if visible_matches else "no_matches") if predicate_checked else "unverified_visible_predicate"
        if predicate_checked and "missed_lineage_pairs" in predicate:
            pair["identity_join_status"] = ("no_materialized_identity_pairs" if not predicate["intended_lineage_pairs"] else
                "incomplete_lineage_recovery" if predicate["missed_lineage_pairs"] else
                "value_overlap_with_identity_collisions" if predicate["non_lineage_value_matches"] else "exact_lineage_match")
        else:
            pair["identity_join_status"] = "not_independently_verified"
    document["extractor_version"] = "5"
    document["certification"]["metrics"] = "measured_join_properties_only; no quality or utility score"
    if metadata.get("version") == "2":
        document["certification"]["predicate_recovery"] = "independently_measured_declared_predicates_only; no arbitrary recovery"
    document["provenance"]["join_observations"] = metadata
    document.pop("content_sha256", None)
    document["content_sha256"] = _hash(document)
