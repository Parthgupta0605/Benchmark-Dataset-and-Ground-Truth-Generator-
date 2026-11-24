"""Deterministic declared join pairs, separate from metrics and discovery algorithms."""
from collections import defaultdict
from dataclasses import asdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sqlite3
from decimal import Decimal

from .models import ContractRef, to_json, occurrence_definition
from .population_plan import reference_sources
from .registry import atomic_json

VERSION = "3"


def _bundle_value(bundle):
    value = asdict(bundle)
    if value.get("ontology_evidence") is None:
        value.pop("ontology_evidence", None)  # historical sealed input compatibility
    return value


def generation_snapshot(bundle, proposals, registry):
    proposals = sorted(proposals, key=lambda p: p.table_id)
    used = {(b.contract.id, b.contract.version) for p in proposals for b in p.bindings}
    definitions = [d for d in sorted(registry.data.contracts, key=lambda d: (d.id, d.version)) if (d.id, d.version) in used]
    refs = [d.method for d in definitions if d.method] + [v.method for d in definitions for v in d.allowed_variations if v.method]
    refs += [op.method for p in proposals for op in p.dependencies if op.method]
    refs += [v.method for p in proposals for b in p.bindings if b.representation
             for v in b.representation.allowed_variations if v.method]
    refs += [r.count_method for p in proposals for r in p.memberships.values() if r.count_method]
    from .vocabularies import referenced_generator_methods
    refs += referenced_generator_methods(registry, definitions)
    methods = [m for m in registry.data.methods if any(m.spec.id == r.id and m.spec.version == r.version for r in refs)]
    def snapshot_plan(proposal):
        value = {k: v for k, v in asdict(proposal).items() if k not in ("definitions", "reused", "methods")}
        # Preserve old snapshot serialization when optional additions are absent.
        if not value["planning"]:
            value.pop("planning")
        for binding in value["bindings"]:
            if binding["representation"] is None:
                binding.pop("representation")
        for op in value["dependencies"]:
            if not op["input_paths"]:
                op.pop("input_paths")
            for key in ("group_path", "aggregate_filter"):
                if not op[key]:
                    op.pop(key)
        return value
    snapshot = {"input": _bundle_value(bundle), "plans": [snapshot_plan(p) for p in proposals],
        "contracts": [asdict(d) for d in definitions],
        "methods": [{"spec": asdict(m.spec), "state": m.state, "implementation_hash": m.implementation_hash}
                    for m in sorted(methods, key=lambda m: (m.spec.id, m.spec.version))]}
    from .shared_planning import plan_from_proposals
    shared = plan_from_proposals(proposals)
    if shared is not None:
        resource_refs = {(a.resource_id, a.resource_version) for a in shared.assignments}
        resource_refs.update((d.parameters["resource_id"], d.parameters["resource_version"])
            for d in shared.decisions if d.kind == "determinant_sample" and d.parameters.get("key_fields"))
        snapshot["shared_resources"] = [asdict(r) for r in registry.data.vocabularies
            if (r.id, r.version) in resource_refs]
    return snapshot


def seal_population(bundle, proposals, registry, directory, store, report, manifest):
    snapshot = generation_snapshot(bundle, proposals, registry)
    seal = {"version": "1", "generation_inputs_sha256": _hash(snapshot),
            "manifest_sha256": _hash(manifest), "tables": report["tables"]}
    atomic_json(directory / "private" / "generation_inputs.json", snapshot)
    atomic_json(directory / "private" / "snapshot.json", seal)
    store.db.execute("CREATE TABLE snapshot_seal (digest TEXT NOT NULL)")
    store.db.execute("INSERT INTO snapshot_seal VALUES (?)", (_hash(seal),))


def finalize_seal(directory):
    path = directory / "private" / "snapshot.json"
    seal = json.loads(path.read_text(encoding="utf-8"))
    seal["canonical_sha256"] = _file_hash(directory / "canonical.sqlite3")
    atomic_json(path, seal)


def matching_type(source, target):
    """Classify representation mechanism without assigning a quality score."""
    variants = []
    for rep in (source, target):
        variants.extend(rep["alternatives"] if rep["scope"] == "row" else
            [v for v in rep["alternatives"] if v["id"] == rep["selected"]] if rep["selected"] else [{"kind": "identity"}])
    if any(v["kind"] == "method" and (v.get("method") or {}).get("id") == "render_case" for v in variants) and all(
            v["kind"] == "identity" or (v["kind"] == "method" and (v.get("method") or {}).get("id") == "render_case") for v in variants):
        return "case_normalization", {"kind": "declared_case_normalization", "nulls": "do_not_match"}
    if source["scope"] == "row" or target["scope"] == "row":
        return "row_mixture", {"kind": "declared_value_normalization", "status": "requires_row_variant_normalization"}
    def chosen(rep):
        if rep["selected"] is None:
            return {"kind": "identity", "factor": "1", "offset": "0", "tolerance": "0", "unit": rep["canonical_unit"]}
        return next(v for v in rep["alternatives"] if v["id"] == rep["selected"])
    a, b = chosen(source), chosen(target)
    def rendering_signature(v):
        if v["kind"] == "affine":
            return [v["kind"], v["factor"], v["offset"], v.get("scale"), v["rounding"], v.get("unit")]
        if v["kind"] == "mapping":
            return [v["kind"], v["mapping"]]
        return [v["kind"]]
    if a["kind"] == b["kind"] == "identity":
        return "exact", {"kind": "equality", "nulls": "do_not_match"}
    if a["kind"] in ("affine", "mapping") and rendering_signature(a) == rendering_signature(b):
        return "exact", {"kind": "equality", "nulls": "do_not_match"}
    if a["kind"] in ("identity", "affine") and b["kind"] in ("identity", "affine"):
        aa, ab, ba, bb = Decimal(a["factor"]), Decimal(a["offset"]), Decimal(b["factor"]), Decimal(b["offset"])
        factor, offset = ba / aa, bb - ab * ba / aa
        tolerance = Decimal(b["tolerance"]) + abs(factor) * Decimal(a["tolerance"])
        return "unit_conversion" if a.get("unit") or b.get("unit") else "affine_conversion", {
            "kind": "affine_tolerance", "transform_side": "source", "factor": str(factor), "offset": str(offset),
            "absolute_tolerance_target_units": str(tolerance), "nulls": "do_not_match",
            "rounding": "propagated declared error bounds; no exact inverse of rounded output assumed"}
    if a["kind"] in ("identity", "mapping") and b["kind"] in ("identity", "mapping"):
        return "value_mapping", {"kind": "declared_value_normalization", "status": "explicit_mapping", "nulls": "do_not_match"}
    return "registered_transformation", {"kind": "registered_method_normalization", "status": "requires_reviewed_inverse_or_matching_method"}


def _hash(value):
    return hashlib.sha256(to_json(value).encode("utf-8")).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def declared_pairs(bundle, proposals, registry, manifest, materialized_tables):
    """Extract declared cross-table pairs; never infer labels from sampled overlap.

    Related occurrences are grouped by explicit inherited sources. Property
    correspondence is recorded separately and never labels an entity join.
    Lists of columns leave room for composites; v1 emits single-column pairs only.
    """
    proposals = list(proposals)
    tables = {t.id: t for t in bundle.tables}
    columns = {c.id: c for t in bundle.tables for c in t.columns}
    owners = {c.id: t.id for t in bundle.tables for c in t.columns}
    plans = {p.table_id: p for p in proposals}
    bindings = {b.column_id: b for p in proposals for b in p.bindings}
    if (len(tables) != len(bundle.tables) or len(columns) != sum(len(t.columns) for t in bundle.tables)
            or len(plans) != len(proposals) or set(plans) != set(tables)
            or len(bindings) != sum(len(p.bindings) for p in proposals) or set(bindings) != set(columns)):
        raise ValueError("Ground truth requires unique table/column IDs and one complete proposal per table")
    for table_id, p in plans.items():
        if {b.column_id for b in p.bindings} != {c.id for c in tables[table_id].columns}:
            raise ValueError("Ground-truth bindings must belong to their proposal table: " + table_id)
    for c, b in bindings.items():
        d = registry.get(b.contract)
        if d is None or d.identity != columns[c].identity or d.dtype != columns[c].dtype:
            raise ValueError("Ground-truth column needs a compatible accepted contract: " + c)
        if b.entity_path != columns[c].entity_path:
            raise ValueError("Ground-truth binding changed the declared entity path: " + c)
        if columns[c].foreign_table and (columns[c].foreign_column not in columns or
                owners[columns[c].foreign_column] != columns[c].foreign_table or
                not columns[columns[c].foreign_column].primary_key):
            raise ValueError("Ground-truth FK needs a declared target PK: " + c)
    sources = reference_sources(bundle, bindings)
    for child, parent in sources.items():
        if bindings[child].contract != bindings[parent].contract:
            raise ValueError("Incompatible inherited contracts in ground truth: " + child)

    # Resolve roots once; only related groups are expanded into their output pairs.
    roots, active = {}, set()
    def root(c):
        if c in roots:
            return roots[c]
        if c in active:
            raise ValueError("Cyclic inherited sources in ground truth: " + c)
        active.add(c)
        roots[c] = root(sources[c]) if c in sources else c
        active.remove(c)
        return roots[c]
    groups = defaultdict(list)
    for c in sorted(columns):
        groups[root(c)].append(c)

    def endpoint(c):
        return {"table_id": owners[c], "table_name": tables[owners[c]].name,
                "column_ids": [c], "column_names": [columns[c].name]}

    def representation(c):
        value = manifest.get("variations", {}).get(c)
        if value is None or value.get("contract") != asdict(bindings[c].contract):
            raise ValueError("Missing/incompatible population representation metadata: " + c)
        definition = occurrence_definition(registry.get(bindings[c].contract), bindings[c])
        if value.get("scope") != definition.variation_scope or value.get("canonical_unit") != definition.canonical_unit or value.get("alternatives") != [asdict(v) for v in definition.allowed_variations]:
            raise ValueError("Population variation metadata conflicts with the accepted contract: " + c)
        if definition.variation_scope == "column" and ((definition.allowed_variations and value.get("selected") not in {v.id for v in definition.allowed_variations}) or (not definition.allowed_variations and value.get("selected") is not None)):
            raise ValueError("Invalid selected variation in ground truth: " + c)
        return {key: value[key] for key in ("contract", "scope", "canonical_unit", "selected", "alternatives")}

    def path(c):
        result = []
        while c in sources:
            parent = sources[c]
            p = plans[owners[c]]
            operations = [op for op in p.dependencies if op.kind == "lookup" and c in op.outputs]
            result.append({"column_id": c, "source_column_id": parent,
                "declaration": "schema_fk" if columns[c].foreign_table else "contract_inheritance",
                "binding": asdict(bindings[c]), "property_iri": columns[c].property_iri,
                "schema_facts": [asdict(f) for f in columns[c].facts],
                "lookup_operations": [asdict(op) for op in operations]})
            c = parent
        return result

    candidates = {}
    for origin, members in sorted(groups.items()):
        for a, b in combinations(members, 2):
            if owners[a] == owners[b]:
                continue
            candidates[a, b] = (origin, "declared_inheritance")
    # Semantic vocabulary correspondence and entity joins are different axes.
    correspondences = list((bundle.ontology_evidence or {}).get("correspondences", []))
    if bundle.ontology_evidence is None:
        semantic_groups = defaultdict(list)
        for c, column in sorted(columns.items()):
            if not column.primary_key and not column.foreign_table and column.property_iri:
                semantic_groups[column.property_iri].append(c)
        for prop, members in sorted(semantic_groups.items()):
            if len({owners[c] for c in members}) > 1:
                correspondences.append({"kind": "same_property_iri", "property_iris": [prop],
                    "column_contexts": [{"table_id": owners[c], "column_id": c,
                        "entity_owner_iri": columns[c].semantic_owner_iri or columns[c].identity.owner_iri} for c in members],
                    "row_identity": "not_implied", "value_equality": "not_implied", "join_label": "unresolved"})
    records = []
    for (a, b), (origin, basis) in sorted(candidates.items()):
        definition = registry.get(bindings[origin].contract)
        direct = (a if columns[a].foreign_column == b else b if columns[b].foreign_column == a else None)
        kind = "pkfk" if direct else "shared_entity_key" if basis == "declared_inheritance" and columns[origin].primary_key else "attribute_correspondence"
        relationship_id = "relationship_" + _hash([basis, origin, min(a, b), max(a, b)])[:24]
        evidence = {"basis": basis, "canonical_source": endpoint(origin) if basis == "declared_inheritance" else None,
            "contract": asdict(bindings[origin].contract),
            "identity": asdict(definition.identity), "contract_evidence": asdict(definition.evidence),
            "source_path": path(a), "target_path": path(b)}
        # Explicit directions keep future coverage/fanout measurements unambiguous.
        for source, target in ((a, b), (b, a)):
            oriented = dict(evidence, source_path=path(source), target_path=path(target),
                source_semantic_facts=[asdict(f) for f in columns[root(source)].facts if f.predicate == "shared_attribute_binding"],
                target_semantic_facts=[asdict(f) for f in columns[root(target)].facts if f.predicate == "shared_attribute_binding"])
            record = {"id": "join_" + _hash([source, target, kind])[:24],
                "relationship_id": relationship_id, "source": endpoint(source), "target": endpoint(target),
                "kind": kind, "label": "positive", "evidence": oriented,
                "certification": {"status": "declared_not_yet_measured", "basis": "accepted_relational_mapping_and_contract",
                    "ontology_entailment": "not_claimed", "model_assumptions_are_source_facts": False},
                "relationship_axes": {"attribute_correspondence": "same_canonical_attribute",
                    "entity_relationship": "declared_reference_path", "value_dependency": "reference_or_inherited_copy",
                    "representation_equivalence": "declared_transformation"},
                "representations": {"source": representation(source), "target": representation(target)},
                "row_relationship": "declared_entity_reference" if basis == "declared_inheritance" else "not_implied_by_property_alone"}
            record["join_type"], record["predicate"] = matching_type(record["representations"]["source"], record["representations"]["target"])
            if direct:
                record["reference_direction"] = "child_to_parent" if source == direct else "parent_to_child"
            records.append(record)
    from .shared_planning import plan_from_proposals, handles
    shared = plan_from_proposals(proposals)
    if shared is not None:
        attrs = handles(bundle)
        for rel in shared.relationships:
            left, right = attrs[rel.source][1].id, attrs[rel.target][1].id
            if owners[left] == owners[right]:
                continue
            for a, b in ((left, right), (right, left)):
                record = {"id": "join_" + _hash([rel.id, a, b])[:24],
                    "relationship_id": rel.id, "source": endpoint(a), "target": endpoint(b),
                    "kind": "analytical", "label": "positive", "row_relationship": "declared_value_relationship",
                    "evidence": {"basis": "explicit_shared_plan", "relationship": asdict(rel),
                        "entity_identity": "not_implied_by_value_relationship"},
                    "representations": {"source": representation(a), "target": representation(b)},
                    "certification": {"status": "declared_not_yet_measured", "basis": "explicit_generation_relationship",
                        "ontology_entailment": "not_claimed", "model_assumptions_are_source_facts": False}}
                record["join_type"], record["predicate"] = matching_type(record["representations"]["source"], record["representations"]["target"])
                if rel.kind == "keyed_reuse":
                    first, second = (rel.source_key, rel.target_key) if a == left else (rel.target_key, rel.source_key)
                    record["alignment_keys"] = {"source": attrs[first][1].id, "target": attrs[second][1].id}
                    paths = (rel.source_key_path, rel.target_key_path) if a == left else (rel.target_key_path, rel.source_key_path)
                    if any(paths):
                        record["alignment_paths"] = {side: [attrs[h][1].id for h in path] for side, path in zip(("source", "target"), paths)}
                        record["alignment_target"] = attrs[rel.alignment_target][1].id
                records.append(record)
    records.sort(key=lambda r: (r["source"]["table_id"], r["source"]["column_ids"],
                                r["target"]["table_id"], r["target"]["column_ids"]))
    used = {(b.contract.id, b.contract.version) for b in bindings.values()}
    def declaration_plan(p):
        value = asdict(p)
        if manifest.get("join_observations"):
            # New populations normalize accepted definitions vs reuse references;
            # either representation denotes the same immutable executable input.
            refs = {(r["id"], r["version"]) for r in value["reused"]}
            for d in p.definitions:
                accepted = registry.get(ContractRef(d.id, d.version))
                if accepted is None or asdict(accepted) != asdict(d):
                    raise ValueError("Ground-truth declaration conflicts with accepted contract")
                refs.add((d.id, d.version))
            value["definitions"] = []
            value["reused"] = [{"id": id, "version": version} for id, version in sorted(refs)]
        return value
    declarations = {"input": _bundle_value(bundle), "proposals": [declaration_plan(p) for p in sorted(proposals, key=lambda p: p.table_id)],
        "contracts": [asdict(d) for d in sorted(registry.data.contracts, key=lambda d: (d.id, d.version)) if (d.id, d.version) in used]}
    manifest_fields = ["seed", "variations", "scenario", "contract_memberships", "contracts", "generators",
                       "resources", "ontology", "planning_provenance"]
    manifest_fields.extend(k for k in ("shared_plan", "shared_resources", "shared_checks", "generation_groups") if k in manifest)
    document = {"format_version": VERSION, "extractor_version": VERSION,
        "scope": "declared_single_column_cross_table_pairs", "status": "generated",
        "label_policy": {"positive_sources": ["schema_fk", "contract_inheritance", "common_declared_inherited_source"],
            "unlisted_pairs": "unlabelled_not_negative", "same_contract_alone": "insufficient",
            "attribute_correspondence": "does_not_assert_an_identifying_row_join",
            "empty_tables": "retain_declarations_without_asserting_observed_matches"},
        "assurance": manifest.get("assurance", {"benchmark_status": "uncertified", "ground_truth_status": "declarations_only", "scenario_semantic_status": "not_performed", "certified_export_allowed": False}),
        "certification": {"benchmark_status": "uncertified", "certified_export_allowed": False,
            "declarations": "checked_against_accepted_population_inputs",
            "population": "completed_with_existing_materialized_checks", "predicate_recovery": "not_measured",
            "metrics": "not_computed", "negative_labels": "not_generated"},
        "provenance": {"declarations_sha256": _hash(declarations),
            "population_manifest_semantics_sha256": _hash({k: manifest[k] for k in manifest_fields if k in manifest}),
            "manifest_hash_fields": manifest_fields,
            "ontology": asdict(bundle.ontology),
            "tables": sorted(materialized_tables, key=lambda t: t["table_id"]),
            "private_lineage": "canonical.sqlite3:rows.parents and rows.representations"},
        "semantic_correspondences": correspondences,
        "model_correspondence_candidates": [{**c, "join_label": "unresolved", "entity_identity_certified": False}
            for p in proposals for c in p.planning.get("correspondence_candidates", [])],
        "accepted_value_dependencies": [{"table_id": p.table_id, "operation": asdict(op),
            "relationship_strength": "deterministic_declared_function" if op.kind in ("formula", "lookup", "determinant_sample") or
                (op.method and op.method.id == "lookup_mapping") else "conditional_or_joint_generation_not_a_functional_dependency_claim",
            "row_identity": "not_implied_by_dependency_alone", "join_label": "not_assigned_from_operation_alone"}
            for p in proposals for op in p.dependencies],
        "candidate_policy": {"unresolved_correspondences": "not_positive_or_negative", "explicit_negatives": [],
            "differentFrom": "individual_difference_does_not_prove_nonjoinable_columns"},
        "pairs": records}
    if shared is not None:
        document["shared_relationships"] = [asdict(r) for r in shared.relationships]
        document["label_policy"]["positive_sources"].append("explicit_shared_plan")
    document["content_sha256"] = _hash(document)
    return document


def export_ground_truth(bundle, proposals, registry, population_dir, *, report=None, store=None, certified=False):
    """Export private labels for completed population, verifying actual table hashes.

    May also run on an existing population directory without regenerating values.
    The caller owns report publication; this function writes only the label artifact.
    """
    if certified:
        raise ValueError("Certified ground-truth export is unavailable: benchmark certification is not implemented; export declarations only")
    population_dir = Path(population_dir)
    proposals = list(proposals)
    report = report if report is not None else json.loads((population_dir / "report.json").read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError("Ground-truth export requires completed population")
    manifest = json.loads((population_dir / "manifest.json").read_text(encoding="utf-8"))
    seal_path = population_dir / "private" / "snapshot.json"
    if not seal_path.exists():
        raise ValueError("Population predates sealed snapshots; regenerate into a fresh output before exporting labels")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    base_seal = {k: v for k, v in seal.items() if k != "canonical_sha256"}
    if _hash(manifest) != seal["manifest_sha256"] or _hash(generation_snapshot(bundle, proposals, registry)) != seal["generation_inputs_sha256"]:
        raise ValueError("Ground-truth snapshot mismatch: declarations or representation metadata changed since population")
    canonical_path = population_dir / "private" / "canonical.sqlite3"
    if store is None and (not canonical_path.exists() or _file_hash(canonical_path) != seal.get("canonical_sha256")):
        raise ValueError("Ground-truth canonical lineage snapshot mismatch")
    connection = store.db if store else sqlite3.connect(canonical_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if connection.execute("SELECT digest FROM snapshot_seal").fetchone()[0] != _hash(base_seal):
            raise ValueError("Ground-truth snapshot seal mismatch")
    finally:
        if store is None:
            connection.close()
    if manifest.get("ontology") != asdict(bundle.ontology):
        raise ValueError("Ground-truth input ontology does not match the population manifest")
    materialized = report.get("tables", [])
    if materialized != seal["tables"]:
        raise ValueError("Ground-truth materialized report does not match its sealed snapshot")
    if len(materialized) != len(bundle.tables) or {t["table_id"] for t in materialized} != {t.id for t in bundle.tables}:
        raise ValueError("Ground-truth materialized tables do not match the input bundle")
    for table in materialized:
        input_table = next(t for t in bundle.tables if t.id == table["table_id"])
        if table["name"] != input_table.name or [(c["name"], c["dtype"]) for c in table["columns"]] != [(c.name, c.dtype) for c in input_table.columns]:
            raise ValueError("Ground-truth CSV schema does not match the input bundle: " + input_table.id)
        path = (population_dir / table["path"]).resolve()
        if not path.is_relative_to(population_dir.resolve()) or _file_hash(path) != table["sha256"]:
            raise ValueError("Ground-truth CSV hash/path mismatch: " + table["table_id"])
    if manifest.get("assurance", {}).get("path"):
        from .acceptance import digest, verify_record
        spec = json.loads((population_dir / "private/scenario_acceptance_spec.json").read_text(encoding="utf-8"))
        record = json.loads((population_dir / "private/scenario_acceptance.json").read_text(encoding="utf-8"))
        if digest(record) != manifest["assurance"]["acceptance_sha256"] or digest(spec) != manifest["assurance"]["specification_sha256"]:
            raise ValueError("Scenario acceptance ledger/specification conflicts with sealed manifest")
        # During population the record was just computed on this open store. For
        # standalone export independently recompute to catch stale approvals.
        if store is None:
            verify_record(bundle, proposals, registry, population_dir, spec, record)
    document = declared_pairs(bundle, proposals, registry, manifest, materialized)
    from .join_observations import attach_observations
    attach_observations(document, population_dir, manifest)
    atomic_json(population_dir / "private" / "ground_truth.json", document)
    return {"status": "generated", "scope": document["scope"], "path": "private/ground_truth.json",
            "directed_pairs": len(document["pairs"]), "content_sha256": document["content_sha256"],
            "metrics": document["certification"]["metrics"], "benchmark_status": "uncertified", "assurance": document["assurance"]}
