import itertools
from pathlib import Path

import pytest

from lakegen.ontology.audit import audit, check_invariants
from lakegen.ontology.parser import parse_ontology
from lakegen.ontology.schema_builder import BuildConfig, build_schemata

ONTOLOGIES = Path(__file__).resolve().parents[1] / "ontologies"
FILES = sorted(ONTOLOGIES.glob("*.ttl"))

CONFIGS = [
    BuildConfig(min_data_properties=mp, merge_strategy=ms,
                promote_unmergeable=pu, subclass_strategy=sc)
    for mp, ms, pu, sc in itertools.product(
        [1, 2, 3], ["single", "all", "never"], [True, False],
        ["class_table", "leaf_only", "duplicate"]
    )
]


def _ids(files):
    return [f.stem for f in files]


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
@pytest.mark.parametrize("cfg", CONFIGS, ids=range(len(CONFIGS)))
def test_invariants_hold_for_every_config(path, cfg):
    schema = build_schemata(parse_ontology(path), cfg)
    violations = check_invariants(schema)
    assert not violations, "\n".join(str(v) for v in violations)


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_every_concept_is_used_or_dropped_exactly_once(path):
    onto = parse_ontology(path)
    schema = build_schemata(onto)
    owners = [t.source_concepts[0] for t in schema.tables.values() if t.source_concepts]
    assert len(owners) == len(set(owners))
    placed = {c for t in schema.tables.values() for c in t.source_concepts}
    accounted = placed | set(schema.dropped_concepts)
    assert accounted == set(onto.concepts)


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_no_column_shares_a_name_with_a_different_semantic_type(path):
    schema = build_schemata(parse_ontology(path))
    for table in schema.tables.values():
        seen = {}
        for col in table.columns:
            assert col.name not in seen
            seen[col.name] = col.semantic_type


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_audit_reports_no_violations(path):
    onto = parse_ontology(path)
    result = audit(build_schemata(onto), len(onto.concepts))
    assert result.ok, result.report()


def test_merge_never_crosses_an_unrelated_concept():
    onto = parse_ontology(ONTOLOGIES / "toy_merge_direction.ttl")
    schema = build_schemata(onto)
    assert "Person" in schema.tables
    address = schema["Postal Address"]
    assert not any(c.name == "Gender" for c in address.columns)


def test_sparse_concept_with_two_hosts_is_not_merged_arbitrarily():
    onto = parse_ontology(ONTOLOGIES / "toy_merge_direction.ttl")
    schema = build_schemata(onto)
    assert "Monetary Amount" in schema.tables


def test_promote_disabled_drops_instead_of_promoting():
    onto = parse_ontology(ONTOLOGIES / "toy_merge_direction.ttl")
    schema = build_schemata(onto, BuildConfig(promote_unmergeable=False))
    assert "Monetary Amount" not in schema.tables
    assert any(c.endswith("#MonetaryAmount") for c in schema.dropped_concepts)


def test_intersection_domain_does_not_over_attach():
    onto = parse_ontology(ONTOLOGIES / "toy_merge_direction.ttl")
    ns = "http://example.org/toy-merge#"
    assert onto.data_properties[ns + "restrictedProp"].domains == []


def test_explain_covers_every_concept():
    from lakegen.ontology.explain import explain_concepts
    onto = parse_ontology(ONTOLOGIES / "toy_merge_direction.ttl")
    decisions = explain_concepts(onto)
    assert {d.iri for d in decisions} == set(onto.concepts)


def test_explain_agrees_with_builder():
    from lakegen.ontology.explain import explain_concepts
    for path in FILES:
        onto = parse_ontology(path)
        schema = build_schemata(onto)
        for d in explain_concepts(onto):
            if d.outcome == "dropped":
                assert d.table is None, f"{d.label} dropped but placed in {d.table}"
            else:
                assert d.table in schema.tables, f"{d.label} -> {d.table}"


def test_explain_records_inheritance_source():
    from lakegen.ontology.explain import explain_concepts
    onto = parse_ontology(ONTOLOGIES / "toy_restriction.ttl")
    cfg = BuildConfig(subclass_strategy="duplicate")
    bond = next(d for d in explain_concepts(onto, cfg) if d.label == "Bond")
    assert bond.inherited_from.get("ISIN") == "Instrument"


def test_merge_all_duplicates_into_every_host():
    onto = parse_ontology(ONTOLOGIES / "toy_merge_direction.ttl")
    schema = build_schemata(onto, BuildConfig(merge_strategy="all"))
    assert "Monetary Amount" not in schema.tables
    assert "Amount" in schema["Invoice"].column_names
    assert "Amount" in schema["Payment"].column_names
    a = schema["Invoice"].column("Amount").semantic_type
    b = schema["Payment"].column("Amount").semantic_type
    assert a == b and a.endswith("#amount")


def test_merged_concept_leaves_no_dangling_reference():
    onto = parse_ontology(ONTOLOGIES / "toy_merge_direction.ttl")
    schema = build_schemata(onto, BuildConfig(merge_strategy="all"))
    assert "paymentTotal" not in schema["Payment"].column_names
    assert "invoiceTotal" not in schema["Invoice"].column_names
    for r in schema.references:
        assert r.parent_table in schema.tables


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_build_is_deterministic(path):
    onto = parse_ontology(path)
    a = build_schemata(onto).to_dict()
    b = build_schemata(parse_ontology(path)).to_dict()
    assert a == b


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_every_column_traces_to_a_declared_property(path):
    onto = parse_ontology(path)
    schema = build_schemata(onto)
    known = set(onto.data_properties) | set(onto.object_properties)
    for table in schema.tables.values():
        for col in table.columns:
            if col.is_primary_key or col.semantic_type is None:
                continue
            if col.semantic_type.endswith("#id") or col.semantic_type == "rdfs:subClassOf":
                continue
            assert col.semantic_type in known, f"{table.name}.{col.name}"


@pytest.mark.parametrize("path", FILES, ids=_ids(FILES))
def test_every_table_traces_to_a_concept(path):
    onto = parse_ontology(path)
    schema = build_schemata(onto)
    for table in schema.tables.values():
        assert table.source_concepts
        for concept in table.source_concepts:
            assert concept in onto.concepts


def test_deprecated_concepts_are_excluded():
    onto = parse_ontology(ONTOLOGIES / "toy_deprecated.ttl")
    schema = build_schemata(onto)
    assert "Old Instrument" not in schema.tables
    assert any(c.endswith("#OldInstrument") for c in schema.dropped_concepts)
    kept = build_schemata(onto, BuildConfig(exclude_deprecated=False))
    assert "Old Instrument" in kept.tables


def test_cycles_are_detected():
    from lakegen.ontology.audit import dependency_cycles
    schema = build_schemata(parse_ontology(ONTOLOGIES / "toy_cyclic.ttl"))
    cycles = dependency_cycles(schema)
    assert cycles and {"Account", "Organization"} == set(cycles[0])


def test_acyclic_ontology_has_no_cycles():
    from lakegen.ontology.audit import dependency_cycles
    assert dependency_cycles(build_schemata(parse_ontology(ONTOLOGIES / "toy_paper_fig1.ttl"))) == []
