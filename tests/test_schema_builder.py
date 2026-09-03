from pathlib import Path

import pytest

from lakegen.core.model import SchemaSet
from lakegen.ontology.parser import parse_ontology
from lakegen.ontology.schema_builder import BuildConfig, build_schemata

ONTOLOGIES = Path(__file__).resolve().parents[1] / "ontologies"


def load(name: str, cfg: BuildConfig | None = None) -> SchemaSet:
    return build_schemata(parse_ontology(ONTOLOGIES / f"{name}.ttl"), cfg)


@pytest.fixture(scope="module")
def fig1():
    return load("toy_paper_fig1")


def test_figure1_tables(fig1):
    assert set(fig1.tables) == {"Listed Security", "Organization", "Postal Address"}


def test_figure1_listed_security_columns(fig1):
    assert set(fig1["Listed Security"].column_names) == {
        "ID",
        "Currency",
        "Ticker Symbol",
        "Sector",
        "Account Number",
        "Legal Name",
        "listedBy",
    }


def test_figure1_organization_columns(fig1):
    assert set(fig1["Organization"].column_names) == {
        "ID",
        "Earnings",
        "Profit",
        "Sector",
        "IBAN",
        "locatedIn",
    }


def test_figure1_postal_address_columns(fig1):
    assert set(fig1["Postal Address"].column_names) == {
        "ID",
        "Address Line 1",
        "Address Line 2",
        "Zipcode",
        "State",
        "City",
    }


def test_every_table_has_single_primary_key(fig1):
    for table in fig1.tables.values():
        assert sum(c.is_primary_key for c in table.columns) == 1
        assert table.primary_key.name == "ID"


def test_figure1_references(fig1):
    refs = {(r.child_table, r.child_column, r.parent_table, r.parent_column) for r in fig1.references}
    assert refs == {
        ("Listed Security", "listedBy", "Organization", "ID"),
        ("Organization", "locatedIn", "Postal Address", "ID"),
    }


def test_inverse_pair_yields_one_reference(fig1):
    assert len(fig1.references) == 2


def test_shared_data_property_shares_semantic_type(fig1):
    a = fig1["Listed Security"].column("Sector").semantic_type
    b = fig1["Organization"].column("Sector").semantic_type
    assert a == b and a.endswith("#sector")


def test_foreign_key_points_at_parent_primary_key(fig1):
    fk = fig1["Listed Security"].column("listedBy").foreign_key
    assert (fk.table, fk.column) == ("Organization", "ID")


def test_dtype_mapped_from_range(fig1):
    assert fig1["Organization"].column("Earnings").dtype == "xsd:decimal"
    assert fig1["Postal Address"].column("City").dtype == "xsd:string"


def test_sparse_concepts_merge_into_host():
    schema = load("toy_sparse")
    assert set(schema.tables) == {"Securities Transaction", "Counterparty"}
    txn = schema["Securities Transaction"]
    assert "Currency" in txn.column_names
    assert "Amount" in txn.column_names


def test_merged_columns_keep_their_own_semantic_type():
    schema = load("toy_sparse")
    st = schema["Securities Transaction"].column("Amount").semantic_type
    assert st.endswith("#amount")


def test_concept_without_data_properties_is_dropped():
    schema = load("toy_sparse")
    assert any(c.endswith("#Rumour") for c in schema.dropped_concepts)


def test_merge_threshold_is_configurable():
    schema = load("toy_sparse", BuildConfig(min_data_properties=1))
    assert "Currency Name" in schema.tables
    assert "Monetary Amount" in schema.tables


def test_cyclic_ontology_produces_cycle():
    schema = load("toy_cyclic")
    edges = {(r.child_table, r.parent_table) for r in schema.references}
    assert ("Account", "Organization") in edges
    assert ("Organization", "Account") in edges


def test_class_table_inheritance_does_not_duplicate_parent_columns():
    schema = load("toy_restriction")
    assert set(schema["Bond"].column_names) == {
        "ID",
        "Coupon Rate",
        "Maturity Date",
        "issuedBy",
    }
    assert "ISIN" in schema["Instrument"].column_names


def test_class_table_inheritance_links_subclass_to_parent():
    schema = load("toy_restriction")
    pk = schema["Bond"].column("ID")
    assert pk.is_primary_key
    assert pk.foreign_key.table == "Instrument"
    assert pk.foreign_key.column == "ID"
    assert any(r.property_iri == "rdfs:subClassOf" for r in schema.references)


def test_leaf_only_drops_superclass_and_inherits_columns():
    schema = load("toy_restriction", BuildConfig(subclass_strategy="leaf_only"))
    assert "Instrument" not in schema.tables
    assert set(schema["Bond"].column_names) == {
        "ID",
        "ISIN",
        "Issue Date",
        "Coupon Rate",
        "Maturity Date",
        "issuedBy",
    }


def test_duplicate_strategy_reproduces_old_behaviour():
    schema = load("toy_restriction", BuildConfig(subclass_strategy="duplicate"))
    assert "ISIN" in schema["Bond"].column_names
    assert "ISIN" in schema["Instrument"].column_names


def test_roundtrip_serialisation(tmp_path, fig1):
    path = tmp_path / "schema.json"
    fig1.save(path)
    again = SchemaSet.load(path)
    assert again.to_dict() == fig1.to_dict()


def test_no_duplicate_column_names(fig1):
    for table in fig1.tables.values():
        assert len(set(table.column_names)) == len(table.column_names)
