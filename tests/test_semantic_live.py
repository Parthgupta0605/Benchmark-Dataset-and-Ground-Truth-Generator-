"""The live-run harness is checked offline before allocating GPU time."""
from copy import deepcopy
from pathlib import Path

from contracts import FakeAdapter
from contracts.models import to_json
from contracts.semantic import SemanticDecision, SemanticPlan
from examples.dry_runs.scenarios import CITIES, DEPARTMENTS
from scripts.hpc.semantic_live import pilot_gate, run_pilot, settings

ROOT = Path(__file__).resolve().parents[1]


def test_two_table_pilot_and_gate_with_offline_fixture(tmp_path):
    def response(request):
        decisions = []
        for target in request.payload["targets"]:
            name = target["target"]
            if name.endswith("department_code"):
                continue  # Explicit source mapping is compiler-owned.
            if name.endswith("department_name"):
                method, parameters = "sample_categorical", {"values": DEPARTMENTS, "weights": [1] * len(DEPARTMENTS)}
            elif name.endswith(".city"):
                method, parameters = "sample_categorical", {"values": CITIES, "weights": [1] * len(CITIES)}
            elif name.endswith("hospital_type"):
                method, parameters = "sample_categorical", {"values": ["Public", "Private"], "weights": [1, 1]}
            else:
                method, parameters = "synthetic_name", {"prefix": "Hospital"}
            decisions.append(SemanticDecision(name, "independent", "Explicit synthetic test prior, not empirical evidence.", method, parameters=parameters))
        return to_json(SemanticPlan(decisions))
    provider = FakeAdapter(response)
    config = settings(ROOT / "configs/pragya_qwen38_semantic.json")
    assert config.repair_budget == 1
    report = run_pilot(tmp_path / "pilot", config, provider)
    assert report["status"] == "complete" and report["total_rows"] == 11
    assert report["independent_checks"]["status"] == "passed"
    assert report["hard_semantic_checks"] == "passed"
    assert len(provider.requests) == 2
    assert not pilot_gate(report)  # A fixture can never authorize the live full run.
    live = deepcopy(report); live["live_model_used"] = True
    assert pilot_gate(live)
    for field, value in [("total_rows", 10), ("hard_semantic_checks", "failed"), ("executable_tables", 1), ("status", "blocked_contracts")]:
        broken = {**live, field: value}
        assert not pilot_gate(broken)


def test_gate_requires_independent_checks():
    assert not pilot_gate({"status": "complete", "live_model_used": True, "hard_semantic_checks": "passed", "total_rows": 11, "executable_tables": 2})


def test_structured_schema_distinguishes_sampling_mapping_and_string_rendering(tmp_path):
    from contracts import Planner, Registry, install_builtins
    from contracts.models import InputBundle, InputColumn, InputTable, Identity, OntologyContext
    from contracts.semantic import semantic_context, semantic_schema
    cols=[InputColumn('name','name','string',Identity('urn:T','urn:name')),
          InputColumn('city','city','string',Identity('urn:T','urn:city'))]
    bundle=InputBundle(OntologyContext('fixture','a'*64),[InputTable('T','T',['urn:T'],cols)])
    registry=Registry(); install_builtins(registry)
    payload=Planner(registry,None,tmp_path,planning_mode='semantic')._payload(bundle,bundle.tables[0])
    branches=semantic_schema(payload)['properties']['decisions']['items']['oneOf']
    assert not any(b['properties']['kind']['enum']==['formula'] for b in branches)
    sampling=next(b for b in branches if b['properties'].get('method_id',{}).get('enum')==['sample_categorical'])
    assert sampling['properties']['kind']['enum']==['independent']
    assert 'method_id' in sampling['required'] and 'parameters' in sampling['required']
    assert sampling['properties']['parameters']['required']==['values','weights']
    assert sampling['properties']['rendering']['anyOf'][0]=={'type':'null'}
    rendering=sampling['properties']['rendering']['anyOf'][1]
    assert rendering['properties']['kind']['enum']==['abbreviation'] and 'output_unit' not in rendering['properties']
    mapping=next(b for b in branches if b['properties']['kind']['enum']==['mapping'])
    assert 'sources' in mapping['required'] and mapping['properties']['parameters']['required']==['mapping']
    payload['semantic_repair']={'targets':['T.city'],'errors':[],'previous_decisions':[]}
    assert [t['target'] for t in semantic_context(payload)['targets']]==['T.city']
    for branch in semantic_schema(payload)['properties']['decisions']['items']['oneOf']:
        assert branch['properties']['target']['enum']==['T.city']


def test_saved_first_live_malformed_responses_remain_rejected(tmp_path):
    import json
    import pytest
    from contracts import Planner, Registry, install_builtins
    from contracts.models import GenerationPolicy, InputBundle, decode
    original=ROOT/'contract_runs/semantic_qwen_hpc_20261117_attempt1/runs/qwen38_semantic_20261117/pilot'
    if not original.exists(): pytest.skip('Saved first live pilot not available')
    bundle=decode(InputBundle,json.loads((original/'input.json').read_text()))
    files=sorted((original/'runs').rglob('response-*.txt'))
    provider=FakeAdapter([p.read_text() for p in files])
    registry=Registry(); install_builtins(registry)
    results=Planner(registry,provider,tmp_path,GenerationPolicy(repair_budget=1),planning_mode='semantic',
        acceptance_spec=json.loads((original/'acceptance_spec.json').read_text())).plan_bundle(bundle)
    assert not any(r.validation.executable for r in results)
    assert any(i.code=='repair_scope' for r in results for i in r.validation.issues)
