"""Offline, explicitly reviewed assumptions for unfamiliar ontology regressions.

Scenario choices belong here, never in the compiler or population engine.
"""
from pathlib import Path

from contracts import FakeAdapter
from contracts.models import Expression, to_json
from contracts.semantic import SemanticDecision, SemanticPlan, SourceRef
from scripts.run_pipeline import load_pipeline_inputs

HERE = Path(__file__).resolve().parent


def ontology_case(name="archive_loans"):
    schema, bundle, schema_audit, load_report = load_pipeline_inputs(HERE / (name + ".ttl"))
    decisions = {}
    for table in bundle.tables:
        values = []
        handles = {c.property_iri: table.name + "." + c.name for c in table.columns}
        for col in table.columns:
            if col.primary_key or col.foreign_table:
                continue
            h = table.name + "." + col.name
            rule = "Reviewed synthetic test law; no empirical distribution is asserted."
            if col.property_iri == "urn:archive:total":
                values.append(SemanticDecision(h, "formula", rule,
                    sources=[SourceRef(handles["urn:archive:days"]), SourceRef(handles["urn:archive:daily_rate"])],
                    expression=Expression("multiply", [{"column": handles["urn:archive:days"]}, {"column": handles["urn:archive:daily_rate"]}]),
                    parameters={"scale": 2}))
                continue
            if col.dtype == "string":
                method, params = "sample_categorical", {"values": ["Group A", "Group B", "Group C"], "weights": [8, 1, 1]}
            elif col.dtype == "date":
                method, params = "sample_date", {"start": "2020-01-01", "end": "2020-01-31"}
            elif col.dtype == "datetime":
                method, params = "sample_datetime", {"start": "2025-01-01T00:00:00Z", "end": "2025-01-02T00:00:00Z", "step_seconds": 3600}
            elif col.dtype == "integer":
                method, params = "sample_integer", {"min": 1, "max": 9}
            elif col.dtype == "boolean":
                method, params = "sample_boolean", {"probability_true": 0.8}
            else:
                method, params = "sample_normal", {"mean": 15, "stddev": 2, "min": 5, "max": 25, "scale": 2}
            values.append(SemanticDecision(h, "independent", rule, method, parameters=params))
        decisions[table.id] = values
    return schema, bundle, decisions


def fixture_provider(bundle, decisions):
    names = {t.name: t.id for t in bundle.tables}
    return FakeAdapter(lambda request: to_json(SemanticPlan(decisions[names[request.payload["table"]]])))


if __name__ == "__main__":
    for name in ("archive_loans", "field_observations"):
        _, bundle, _ = ontology_case(name)
        print(name)
        for table in bundle.tables:
            print(table.name, [(c.name, c.dtype, bool(c.foreign_table)) for c in table.columns])
