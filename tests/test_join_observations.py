from collections import Counter
import json
import sqlite3

import pytest

from contracts.ground_truth import export_ground_truth
from contracts.join_observations import value_token
from contracts.population import populate
from examples.contracts.population_scan import fixture
from scripts.export_public_tables import export_public


def generate(tmp_path, scenario=None, counts=None):
    bundle, results, registry = fixture()
    report = populate(bundle, results, registry, tmp_path, row_counts=counts or {"Accounts": 12}, seed=42, scenario=scenario)
    truth = json.loads((tmp_path / "private/ground_truth.json").read_text())
    pairs = {(p["source"]["column_ids"][0], p["target"]["column_ids"][0]): p for p in truth["pairs"]}
    return bundle, results, registry, report, truth, pairs


def test_visible_canonical_and_entity_join_counts_are_independently_verified(tmp_path):
    bundle, results, registry, report, truth, pairs = generate(tmp_path)
    fk = pairs["transaction.account", "account.id"]["observations"]
    assert fk["declared_cardinality"] == "many_to_one"
    assert fk["visible_equality"]["multiset_join_rows"] == 32
    assert fk["visible_equality"]["observed_cardinality"] == "many_to_one"
    assert fk["visible_equality"]["source"]["coverage_nonnull"] == 1
    assert fk["visible_equality"]["target"]["coverage_nonnull"] == 8 / 12
    weight = pairs["transaction.weight", "account.weight"]["observations"]
    assert weight["visible_equality"]["multiset_join_rows"] == 0
    assert weight["canonical_equality"]["multiset_join_rows"] == 32
    assert weight["entity_lineage"]["multiset_join_rows"] == 32
    assert weight["declared_visible_predicate"]["status"] == "measured"
    assert weight["declared_visible_predicate"]["lineage_consistent_join_rows"] == 32
    # Independent cartesian oracle over the canonical store, not the frequency SQL.
    with sqlite3.connect(tmp_path / "private/canonical.sqlite3") as db:
        a = [json.loads(row[0]) for row in db.execute("SELECT canonical FROM rows WHERE tab='accounts'")]
        b = [json.loads(row[0]) for row in db.execute("SELECT canonical FROM rows WHERE tab='transactions'")]
    assert sum(x["account.weight"] == y["transaction.weight"] for x in a for y in b) == weight["canonical_equality"]["multiset_join_rows"]
    with sqlite3.connect(tmp_path / "private/join_observations.sqlite3") as db:
        actual = db.execute("SELECT COUNT(*) FROM cells s JOIN cells t ON s.lineage=t.lineage WHERE s.col='transaction.weight' AND t.col='account.weight'").fetchone()[0]
        assert actual == weight["entity_lineage"]["multiset_join_rows"]
    summary = export_ground_truth(bundle, [r.proposal for r in results], registry, tmp_path)
    assert summary["content_sha256"] == truth["content_sha256"]


def test_empty_populations_do_not_report_vacuous_observation_success(tmp_path):
    *_, pairs = generate(tmp_path, counts={"Accounts": 0}, scenario={"memberships": {"transaction.account": {"distinct_parents": 0, "children_per_parent": 4}}})
    for pair in pairs.values():
        for predicate in ("visible_equality", "canonical_equality", "entity_lineage"):
            stats = pair["observations"][predicate]
            assert stats["observed_cardinality"] == "no_matches"
            assert stats["source"]["coverage_nonnull"] is None
        assert pair["materialized_label"] in ("no_matches", "unverified_visible_predicate")
        assert not pair["certification"]["benchmark_certified"]


def test_one_to_one_is_measured_from_actual_membership_not_assumed_from_fk(tmp_path):
    *_, pairs = generate(tmp_path, scenario={"memberships": {"transaction.account": {"distinct_parents": 8, "children_per_parent": 1}}})
    pair = pairs["transaction.account", "account.id"]
    assert pair["observations"]["visible_equality"]["observed_cardinality"] == "one_to_one"
    assert pair["certification"]["materialized_matching_rows"] == 8
    assert pair["certification"]["entity_lineage_checked"]
    assert pair["materialized_label"] == "positive"
    assert pair["label_scope"] == "declared_relational_positive"
    transformed = pairs["transaction.weight", "account.weight"]
    assert transformed["materialized_label"] == "positive"
    assert transformed["certification"]["visible_predicate_checked"]


@pytest.mark.parametrize("file", ["join_observations.json", "join_observations.sqlite3"])
def test_tampered_observation_files_cannot_be_reexported(tmp_path, file):
    bundle, results, registry, *_ = generate(tmp_path)
    with (tmp_path / "private" / file).open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="observation hash/path"):
        export_ground_truth(bundle, [r.proposal for r in results], registry, tmp_path)


def test_measured_private_values_and_lineage_do_not_leak_to_public_export(tmp_path):
    generate(tmp_path / "private_run")
    export_public(tmp_path / "private_run", tmp_path / "public")
    files = [p.relative_to(tmp_path / "public").as_posix() for p in (tmp_path / "public").rglob("*") if p.is_file()]
    assert files and all(p == "metadata.json" or p.startswith("tables/") and p.endswith(".csv") for p in files)
    metadata = (tmp_path / "public/metadata.json").read_text()
    assert not any(k in metadata for k in ("lineage", "canonical", "ground_truth", "join_observations"))


def test_numeric_equality_tokens_preserve_arbitrary_precision_and_null_types():
    assert value_token("100.00", "decimal") == value_token(100, "integer")
    assert value_token("1234567890123456789012345678901", "decimal") != value_token("1234567890123456789012345678902", "decimal")
    assert value_token(None, "integer") is None
    assert value_token("1", "string") != value_token(1, "integer")
    assert value_token(True, "boolean") != value_token(1, "integer")


def test_failed_plausibility_diagnostic_does_not_override_valid_population(tmp_path, monkeypatch):
    import contracts.population_output as output
    monkeypatch.setattr(output, "distribution_sample_report", lambda *args: {"passed": False, "reason": "deliberately adverse heuristic"})
    bundle, results, registry = fixture()
    # Suppress child participation to exercise 200 independent parent values only.
    report = populate(bundle, results, registry, tmp_path, row_counts={"Accounts": 200},
        scenario={"memberships": {"transaction.account": {"distinct_parents": 0, "children_per_parent": 4}}})
    assert report["status"] == "complete"
    assert any(d["passed"] is False for d in report["distribution_checks"].values())
    assert all(c["passed"] for c in report["pk_checks"] + report["fk_checks"] + report["semantic_checks"])
