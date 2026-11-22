"""Declared pair extraction, without statistical metrics or algorithm evaluation."""
import copy
from dataclasses import asdict
import json

import pytest

from contracts.ground_truth import declared_pairs, export_ground_truth
from contracts.models import Binding, ContractRef, InputColumn, InputTable, Parameter, PlanResult, Proposal
from contracts.population import populate
from contracts.validator import validate
from examples.contracts.population_scan import EV, NS, fixture


def generate(path, *, chunk_size=7, scenario=None, counts=None, prepared=None):
    bundle, results, registry = prepared or fixture()
    report = populate(bundle, results, registry, path, row_counts=counts or {"Accounts": 12},
                      chunk_size=chunk_size, scenario=scenario)
    document = json.loads((path / "private" / "ground_truth.json").read_text())
    return bundle, results, registry, report, document


def test_expected_directed_pairs_and_provenance(tmp_path):
    _, _, _, report, truth = generate(tmp_path)
    pairs = {(r["source"]["column_ids"][0], r["target"]["column_ids"][0]): r for r in truth["pairs"]}
    assert set(pairs) == {("transaction.account", "account.id"), ("account.id", "transaction.account"),
                          ("transaction.weight", "account.weight"), ("account.weight", "transaction.weight")}
    forward, reverse = pairs["transaction.account", "account.id"], pairs["account.id", "transaction.account"]
    assert forward["kind"] == reverse["kind"] == "pkfk"
    assert forward["reference_direction"] == "child_to_parent"
    assert reverse["reference_direction"] == "parent_to_child"
    assert forward["relationship_id"] == reverse["relationship_id"]
    weight = pairs["transaction.weight", "account.weight"]
    assert weight["kind"] == "attribute_correspondence"
    assert weight["row_relationship"] == "declared_entity_reference"
    assert weight["representations"]["source"]["selected"] == "pounds"
    assert weight["representations"]["target"]["selected"] == "kilograms"
    assert weight["evidence"]["source_path"][0]["lookup_operations"][0]["id"] == "account_weight"
    assert truth["certification"]["metrics"].startswith("measured_join_properties_only")
    assert truth["label_policy"]["unlisted_pairs"] == "unlabelled_not_negative"
    assert truth["provenance"]["tables"] and truth["provenance"]["declarations_sha256"]
    assert report["scenario_ground_truth"] == "declared_pairs_with_measured_observations"
    assert report["ground_truth"]["directed_pairs"] == 4
    assert report["ground_truth"]["content_sha256"] == truth["content_sha256"]


def test_labels_and_hashes_are_stable_across_chunk_sizes(tmp_path):
    *_, first = generate(tmp_path / "one", chunk_size=1)
    *_, second = generate(tmp_path / "many", chunk_size=100)
    assert first == second


def test_representation_changes_preserve_pair_ids_not_the_artifact_hash(tmp_path):
    *_, first = generate(tmp_path / "kg", scenario={"variations": {"transaction.weight": "kilograms"}})
    *_, second = generate(tmp_path / "lb", scenario={"variations": {"transaction.weight": "pounds"}})
    assert [r["id"] for r in first["pairs"]] == [r["id"] for r in second["pairs"]]
    assert first["content_sha256"] != second["content_sha256"]


def test_zero_rows_do_not_erase_declared_pairs(tmp_path):
    *_, document = generate(tmp_path, counts={"Accounts": 0},
        scenario={"memberships": {"transaction.account": {"distinct_parents": 0, "children_per_parent": 4}}})
    assert len(document["pairs"]) == 4
    assert document["label_policy"]["empty_tables"].startswith("retain_declarations")


def test_same_contract_and_identical_values_without_inheritance_add_no_pairs(tmp_path):
    bundle, results, registry = fixture()
    source = bundle.tables[0].columns[1]
    independent = copy.deepcopy(source)
    independent.id = "independent.weight"
    table = InputTable("independent", "Independent", [NS + "Account"], [independent])
    bundle.tables.append(table)
    ref = results[0].proposal.bindings[1].contract
    p = Proposal(table.id, [], [ref], [Binding(independent.id, ref, "base")],
        row_meaning=Parameter("Independent observations", EV), assumptions=["Independent synthetic observations"])
    results.append(PlanResult(table.id, p, validate(p, bundle, registry)))
    *_, truth = generate(tmp_path, prepared=(bundle, results, registry))
    assert len(truth["pairs"]) == 4
    assert all("independent" not in (r["source"]["table_id"], r["target"]["table_id"]) for r in truth["pairs"])


def test_sibling_references_share_a_declared_root_without_duplicate_pairs(tmp_path):
    bundle, results, registry = fixture()
    c = copy.deepcopy(bundle.tables[1].columns[1])
    c.id = "second.account"
    table = InputTable("second", "Second", [NS + "Transaction"], [c])
    bundle.tables.append(table)
    b = copy.deepcopy(results[1].proposal.bindings[1])
    b.column_id = c.id
    p = Proposal(table.id, [], [b.contract], [b], row_meaning=Parameter("A second account projection", EV),
        assumptions=["Synthetic projection of account membership"])
    results.append(PlanResult(table.id, p, validate(p, bundle, registry)))
    *_, truth = generate(tmp_path, prepared=(bundle, results, registry))
    siblings = [r for r in truth["pairs"] if {r["source"]["column_ids"][0], r["target"]["column_ids"][0]} == {"second.account", "transaction.account"}]
    assert len(siblings) == 2 and all(r["kind"] == "shared_entity_key" for r in siblings)
    assert len({r["id"] for r in truth["pairs"]}) == len(truth["pairs"]) == 8


def test_existing_population_export_is_repeatable_and_does_not_change_data(tmp_path):
    bundle, results, registry, report, truth = generate(tmp_path)
    originals = {t["path"]: (tmp_path / t["path"]).read_bytes() for t in report["tables"]}
    summary = export_ground_truth(bundle, [r.proposal for r in results], registry, tmp_path)
    assert summary["content_sha256"] == truth["content_sha256"]
    assert all((tmp_path / path).read_bytes() == content for path, content in originals.items())


def test_tampered_csv_cannot_receive_updated_ground_truth(tmp_path):
    bundle, results, registry, report, _ = generate(tmp_path)
    saved = (tmp_path / "private" / "ground_truth.json").read_bytes()
    with (tmp_path / report["tables"][0]["path"]).open("a") as handle:
        handle.write("corrupt\n")
    with pytest.raises(ValueError, match="hash/path mismatch"):
        export_ground_truth(bundle, [r.proposal for r in results], registry, tmp_path)
    assert (tmp_path / "private" / "ground_truth.json").read_bytes() == saved


@pytest.mark.parametrize("error", ["missing_reference", "contract", "incomplete", "ontology"])
def test_invalid_declarations_or_mismatched_run_fail(tmp_path, error):
    bundle, results, registry, _, _ = generate(tmp_path)
    proposals = [r.proposal for r in results]
    if error == "missing_reference":
        bundle.tables[1].columns[1].foreign_column = "unknown"
    elif error == "contract":
        proposals[1].bindings[1].contract = proposals[1].bindings[0].contract
    elif error == "incomplete":
        proposals.pop()
    else:
        bundle.ontology.content_hash = "different-corpus"
    with pytest.raises(ValueError, match="Ground.truth|Ground-truth|ground truth|compatible accepted"):
        export_ground_truth(bundle, proposals, registry, tmp_path)


@pytest.mark.parametrize("format", ["reviewed", "pipeline", "planning_results"])
def test_standalone_cli_accepts_existing_contract_artifact_formats(tmp_path, monkeypatch, format):
    from scripts import export_ground_truth as cli
    from contracts.registry import atomic_json
    bundle, results, registry, _, _ = generate(tmp_path / "population")
    atomic_json(tmp_path / "input.json", bundle)
    registry.path = tmp_path / "registry.json"
    registry.save()
    proposals = [asdict(r.proposal) for r in results]
    payload = {"reviewed": {"proposals": proposals}, "pipeline": {"tables": [{"proposal": p} for p in proposals]},
               "planning_results": [asdict(r) for r in results]}[format]
    atomic_json(tmp_path / "plans.json", payload)
    monkeypatch.setattr("sys.argv", ["export_ground_truth", "--input", str(tmp_path / "input.json"),
        "--plans", str(tmp_path / "plans.json"), "--registry", str(tmp_path / "registry.json"),
        "--population", str(tmp_path / "population")])
    assert cli.main() == 0
    report = json.loads((tmp_path / "population" / "report.json").read_text())
    assert report["ground_truth"]["directed_pairs"] == 4
