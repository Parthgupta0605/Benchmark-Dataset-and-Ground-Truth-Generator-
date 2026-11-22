"""Independent assertions for the three small research inspection fixtures."""
import csv
from dataclasses import asdict
from decimal import Decimal, localcontext
import json

import pytest

from contracts.population import populate
from contracts.registry import atomic_json
from contracts.unit_rules import conversion
from examples.dry_runs.reporting import inspect, join_statistics
from examples.dry_runs.scenarios import (SCENARIOS, ontology_text, prepare_bundle,
    reference_contracts, scenario_settings)
from scripts.run_pipeline import load_pipeline_inputs


@pytest.mark.parametrize("celsius,fahrenheit", [(0, 32), (100, 212), (-40, -40)])
def test_fahrenheit_conversion_and_inverse(celsius, fahrenheit):
    factor, offset = conversion("C", "F")
    assert Decimal(celsius) * factor + offset == Decimal(fahrenheit)
    factor, offset = conversion("F", "C")
    with localcontext() as context:
        context.prec = 50
        assert abs(Decimal(fahrenheit) * factor + offset - Decimal(celsius)) < Decimal("1e-45")


def reference_run(tmp_path, key):
    path = tmp_path / (key + ".ttl")
    path.write_text(ontology_text(key))
    schema, raw, _, _ = load_pipeline_inputs(path)
    bundle, changes = prepare_bundle(key, raw)
    assert len(bundle.tables) == 4 and all(len(t.columns) == 4 for t in bundle.tables)
    assert not schema.dropped_concepts and not bundle.unresolved
    folder = tmp_path / key
    results, registry, accepted = reference_contracts(key, bundle, folder / "registry.json")
    atomic_json(folder / "planning_results.json", [asdict(r) for r in results])
    counts = {name: values[0] for name, values in SCENARIOS[key]["tables"].items()}
    report = populate(bundle, results, registry, folder / "population", row_counts=counts,
        seed=42, chunk_size=3, scenario=scenario_settings(key, bundle, reference=True))
    assert report["total_rows"] == sum(counts.values())
    return bundle, folder, report


@pytest.mark.parametrize("key", list(SCENARIOS))
def test_reference_scenario_independently_and_detect_corruption(tmp_path, key):
    bundle, folder, report = reference_run(tmp_path, key)
    independent = inspect(key, folder, bundle)
    assert independent["status"] == "passed", [c for c in independent["checks"] if c["status"] == "failed"]
    # A materialized-data corruption must be caught by checks that do not call
    # the producer's validator or repeat its dependency execution.
    target, column, broken, check_name = {
        "university": ("Enrollment", "enrollment_date", "1900-01-01", "Enrollment date >= admission"),
        "industrial": ("SensorReading", "temperature_f", "0.00", "Visible F = 1.8*C + 32"),
        "healthcare": ("Department", "department_code", "WRONG", "Department name → code"),
    }[key]
    path = folder / "population" / next(t["path"] for t in report["tables"] if t["name"] == target)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        names, data = reader.fieldnames, list(reader)
    data[0][column] = broken
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, names)
        writer.writeheader()
        writer.writerows(data)
    corrupted = inspect(key, folder, bundle)
    assert next(c for c in corrupted["checks"] if c["check"] == check_name)["status"] == "failed"


def test_join_counts_include_both_row_directions_and_exclude_nulls():
    stats = join_statistics([{"k": 1}, {"k": 1}, {"k": 2}, {"k": None}],
        [{"k": 1}, {"k": 1}, {"k": 1}, {"k": 3}, {"k": None}], "k", "k")
    assert stats["join_rows"] == 6
    assert stats["left_covered"] == 2 and stats["right_covered"] == 3
    assert stats["left_fanout_range"] == [0, 3] and stats["right_fanout_range"] == [0, 2]
    assert stats["distinct_raw_overlap"] == stats["distinct_normalized_overlap"] == 1


@pytest.mark.parametrize('fault',['missing_weights','text_weights','bad_affine_factor'])
def test_report_preserves_invalid_candidate_diagnostics_without_population(tmp_path,fault):
    from examples.dry_runs.reporting import pass_report
    key='industrial' if fault=='bad_affine_factor' else 'university'
    source=tmp_path/'source.ttl'
    source.write_text(ontology_text(key))
    _,raw,_,_=load_pipeline_inputs(source)
    bundle,_=prepare_bundle(key,raw)
    folder=tmp_path/key/'model'
    results,registry,_=reference_contracts(key,bundle,folder/'registry.json')
    plans=[asdict(r) for r in results]
    definitions=[asdict(d) for d in registry.data.contracts]
    if fault=='bad_affine_factor':
        d=next(d for d in definitions if any(v['kind']=='affine' for v in d['allowed_variations']))
        next(v for v in d['allowed_variations'] if v['kind']=='affine')['factor']='nine fifths'
    else:
        d=next(d for d in definitions if (d.get('method') or {}).get('id')=='sample_categorical')
        if fault=='missing_weights':
            d['parameters'].pop('weights')
        else:
            d['parameters']['weights']['value']=['invalid']*len(d['parameters']['values']['value'])
    plan=next(r for r in plans if any(b['contract']['id']==d['id'] for b in r['proposal']['bindings']))
    plan['proposal']['definitions'].append(d)
    plan['proposal']['reused']=[r for r in plan['proposal']['reused'] if r['id']!=d['id']]
    plan['validation'].update(status='failed',executable=False,issues=[{'code':'invalid_candidate','message':fault,'severity':'error'}])
    atomic_json(folder/'planning_results.json',plans)
    atomic_json(folder/'pass_report.json',{'status':'blocked_contracts'})
    atomic_json(folder/'model.json',{'mode':'full'})
    _,inspection,quality=pass_report(key,folder,bundle)
    review=(folder/'DRY_RUN_REVIEW.md').read_text()
    assert inspection['status']=='not_performed' and 'NOT GENERATED' in review
    if fault=='bad_affine_factor':
        assert next(q for q in quality if q['rule']=='Temperature unit/representation declaration')['status']=='missing_or_inconsistent'
    else:
        assert 'not computed: invalid categorical parameters' in review
