from pathlib import Path

import pytest

from lakegen.ontology.parser import parse_ontology

ONTOLOGIES = Path(__file__).resolve().parents[1] / "ontologies"
NS = "http://example.org/toy-fibo#"


@pytest.fixture(scope="module")
def fig1():
    return parse_ontology(ONTOLOGIES / "toy_paper_fig1.ttl")


def test_concepts_found(fig1):
    assert {c.label for c in fig1.concepts.values()} == {
        "Listed Security",
        "Organization",
        "Postal Address",
    }


def test_no_warnings(fig1):
    assert fig1.warnings == []


def test_data_property_domain(fig1):
    assert fig1.data_properties[NS + "tickerSymbol"].domains == [NS + "ListedSecurity"]


def test_union_domain_is_expanded(fig1):
    domains = set(fig1.data_properties[NS + "sector"].domains)
    assert domains == {NS + "ListedSecurity", NS + "Organization"}


def test_range_preserved(fig1):
    assert fig1.data_properties[NS + "earnings"].range.endswith("decimal")


def test_functional_flag(fig1):
    assert fig1.object_properties[NS + "locatedIn"].functional is True
    assert fig1.object_properties[NS + "lists"].functional is False


def test_inverse_resolved_both_directions(fig1):
    assert fig1.object_properties[NS + "listedBy"].inverse_of == NS + "lists"
    assert fig1.object_properties[NS + "lists"].inverse_of == NS + "listedBy"


def test_data_properties_of_concept(fig1):
    labels = {p.label for p in fig1.data_properties_of(NS + "PostalAddress")}
    assert labels == {"Address Line 1", "Address Line 2", "City", "State", "Zipcode"}


def test_restriction_attaches_properties():
    onto = parse_ontology(ONTOLOGIES / "toy_restriction.ttl")
    ns = "http://example.org/toy-restriction#"
    assert onto.data_properties[ns + "isin"].domains == [ns + "Instrument"]
    assert onto.data_properties[ns + "couponRate"].domains == [ns + "Bond"]


def test_inherited_properties():
    onto = parse_ontology(ONTOLOGIES / "toy_restriction.ttl")
    ns = "http://example.org/toy-restriction#"
    labels = {p.label for p in onto.data_properties_of(ns + "Bond")}
    assert labels == {"ISIN", "Issue Date", "Coupon Rate", "Maturity Date"}
    without = {p.label for p in onto.data_properties_of(ns + "Bond", inherited=False)}
    assert without == {"Coupon Rate", "Maturity Date"}
