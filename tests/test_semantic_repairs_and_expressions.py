"""Regression coverage for bounded metadata repair and executable AST grammars."""
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal
import json

from jsonschema import Draft202012Validator
import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.expressions import evaluate, normalize_expression, numeric_expression_schema
from contracts.models import GenerationPolicy, Identity, InputBundle, InputColumn, InputTable, OntologyContext
from contracts.semantic import semantic_schema


def bundle():
    tables=[InputTable(t,t,['urn:'+t],[InputColumn(t+'.'+c,c,'integer',Identity('urn:'+t,'urn:'+t+':'+c))
        for c in cols]) for t,cols in [('T',['x','y']),('S',['a']),('R',['b'])]]
    return InputBundle(OntologyContext('fixture','a'*64),tables)


def decisions(bad=False):
    return [{'target':'T.x','kind':'independent','method_id':'sample_integer','parameters':{'min':1,'max':4},'rationale':'Synthetic test interval.'},
        {'target':'T.y','kind':'independent','method_id':'sample_integer','parameters':{'min':5 if bad else 1,'max':1 if bad else 4},'rationale':'Synthetic test interval.'}]


def correspondence(invalid=False):
    return {'source':'S.a' if invalid else 'T.x','target':'R.b' if invalid else 'T.y',
        'kind':'property_meaning','rationale':'Uncertain test hypothesis; no execution or join assertion.'}


@pytest.mark.parametrize('replacement',[[],[correspondence()]])
def test_explicit_metadata_repair_can_clear_or_replace_only_rejected_field(tmp_path,replacement):
    def respond(request):
        if 'repair' not in request.payload:
            return json.dumps({'decisions':decisions(),'correspondences':[correspondence(True)]})
        repair=request.payload['repair']
        assert repair['repairable_fields']==['correspondences']
        assert repair['previous_correspondences']==[correspondence(True)]
        return json.dumps({'decisions':[],'correspondences':replacement})
    registry=Registry(); install_builtins(registry)
    result=Planner(registry,FakeAdapter(respond),tmp_path,GenerationPolicy(repair_budget=1),planning_mode='semantic').plan(bundle(),'T')
    assert result.validation.executable and result.repairs==1
    assert [{k:c[k] for k in correspondence()} for c in result.proposal.planning['semantic_plan']['correspondences']]==replacement
    assert registry.find(bundle().tables[0].columns[0].identity).parameters['max'].value==4


def test_omitted_correspondences_retain_rejected_list(tmp_path):
    provider=FakeAdapter([json.dumps({'decisions':decisions(),'correspondences':[correspondence(True)]}),json.dumps({'decisions':[]})])
    registry=Registry(); install_builtins(registry)
    result=Planner(registry,provider,tmp_path,GenerationPolicy(repair_budget=1),planning_mode='semantic').plan(bundle(),'T')
    assert not result.validation.executable
    assert result.validation.issues[0].code=='correspondence_scope'


@pytest.mark.parametrize('legacy_empty',[True,False])
def test_unrelated_metadata_is_preserved_by_numeric_repair(tmp_path,legacy_empty):
    def respond(request):
        if 'repair' not in request.payload:
            return json.dumps({'decisions':decisions(True),'correspondences':[correspondence()]})
        assert request.payload['repair']['repairable_fields']==[]
        changed=correspondence(); changed['rationale']='Unauthorized replacement hypothesis.'
        return json.dumps({'decisions':[decisions()[1]],'correspondences':[] if legacy_empty else [changed]})
    registry=Registry(); install_builtins(registry)
    result=Planner(registry,FakeAdapter(respond),tmp_path,GenerationPolicy(repair_budget=1),planning_mode='semantic').plan(bundle(),'T')
    if legacy_empty:
        assert result.validation.executable
        assert result.proposal.planning['semantic_plan']['correspondences'][0]['rationale']==correspondence()['rationale']
    else:
        assert not result.validation.executable and result.validation.issues[0].code=='repair_scope'


def test_rejected_patch_does_not_mutate_retained_decisions(tmp_path):
    calls=[]
    def respond(request):
        calls.append(request)
        if len(calls)==1: return json.dumps({'decisions':decisions(True),'correspondences':[correspondence()]})
        if len(calls)==2:
            changed=decisions()[1]; changed['parameters']={'min':2,'max':3}
            c=correspondence(); c['rationale']='Unauthorized hypothesis replacement.'
            return json.dumps({'decisions':[changed],'correspondences':[c]})
        previous={d['target']:d for d in request.payload['repair']['previous_decisions']}
        assert previous['T.y']['parameters']=={'min':5,'max':1}
        return json.dumps({'decisions':[decisions()[1]]})
    registry=Registry(); install_builtins(registry)
    result=Planner(registry,FakeAdapter(respond),tmp_path,GenerationPolicy(repair_budget=2),planning_mode='semantic').plan(bundle(),'T')
    assert result.validation.executable and result.repairs==2
    assert [{k:c[k] for k in correspondence()} for c in result.proposal.planning['semantic_plan']['correspondences']]==[correspondence()]


@pytest.mark.parametrize('expr,valid',[
    ({'op':'add','args':[{'column':'T.x'},2]},True),
    ({'op':'multiply','args':[{'column':'T.x'},{'literal':'1.25e-2'}]},True),
    ({'op':'divide','args':[{'op':'subtract','args':[{'column':'T.x'},1]},{'literal':2}]},True),
    ({'op':'add','args':[{'column':'unknown'},2]},False),
    ({'op':'add','args':[{'column':'T.x'},True]},False),
    ({'op':'add','args':[{'column':'T.x'},'2']},False),
    ({'op':'add','args':[{'column':'T.x'},{'literal':'not numeric'}]},False),
    ({'op':'add','args':[{'column':'T.x'},{'literal':False}]},False),
    ({'op':'add','args':[{'column':'T.x'}]},False),
    ({'op':'divide','args':[{'column':'T.x'},1,2]},False),
    ({'op':'concat','args':[{'column':'T.x'},2]},False),
    ({'op':'multiply','args':[{'column':'T.x','literal':1},2]},False),
])
def test_recursive_schema_and_ast_execution_agree(expr,valid):
    ref,defs=numeric_expression_schema(['T.x'])
    schema={**ref,'$defs':defs}
    Draft202012Validator.check_schema(schema)
    assert Draft202012Validator(schema).is_valid(expr)==valid
    if valid:
        canonical=normalize_expression(expr)
        assert evaluate(canonical,{'T.x':8}).is_finite()
        assert normalize_expression(canonical)==canonical


@pytest.mark.parametrize('bad',[True,'2',None,float('nan'),float('inf'),{'literal':'Infinity'},{'literal':True}])
def test_normalization_does_not_coerce_invalid_literals(bad):
    with pytest.raises(ValueError): normalize_expression({'op':'add','args':[{'column':'T.x'},bad]})


def test_numeric_shorthand_is_canonicalized_and_audited(tmp_path):
    ds=decisions()
    ds[1]={'target':'T.y','kind':'formula','sources':[{'attribute_ref':'T.x'}],
        'expression':{'op':'add','args':[{'column':'T.x'},1000000]},'rationale':'Explicit deterministic test offset.'}
    registry=Registry(); install_builtins(registry)
    result=Planner(registry,FakeAdapter([json.dumps({'decisions':ds})]),tmp_path,planning_mode='semantic').plan(bundle(),'T')
    assert result.validation.executable
    op=result.proposal.dependencies[0]
    assert op.expression.args[-1]=={'literal':1000000}
    assert evaluate(op.expression,{'T.x':3})==1000003
    audit=json.loads(next(tmp_path.rglob('compilation-0.json')).read_text())
    item=next(d for d in audit['decisions'] if d['target']=='T.y')
    assert item['expression_normalization']['policy']=='finite_numeric_operands_to_literal_nodes'


def test_formula_unit_composition_is_exposed_and_uses_registered_conversion(tmp_path):
    b=bundle()
    for c in b.tables[0].columns: c.dtype='decimal'
    registry=Registry(); install_builtins(registry)
    payload=Planner(registry,None,tmp_path,planning_mode='semantic')._payload(b,b.tables[0])
    schema=semantic_schema(payload)
    Draft202012Validator.check_schema(schema)
    raw={'decisions':[
        {'target':'T.x','kind':'independent','method_id':'sample_decimal','parameters':{'min':100,'max':200,'scale':2},
            'canonical_unit':'cm','rationale':'Synthetic length law in centimeters.'},
        {'target':'T.y','kind':'formula','sources':[{'attribute_ref':'T.x'}],
            'expression':{'op':'multiply','args':[{'column':'T.x'},{'literal':1}]},
            'canonical_unit':'cm','rendering':{'kind':'unit','output_unit':'m','scale':4},
            'rationale':'Explicit synthetic quantity reuse, rendered through the registered length conversion.'}]}
    assert Draft202012Validator(schema).is_valid(raw)
    result=Planner(registry,FakeAdapter([json.dumps(raw)]),tmp_path,planning_mode='semantic').plan(b,'T')
    assert result.validation.executable
    binding=next(c for c in result.proposal.bindings if c.column_id=='T.y')
    assert binding.representation.allowed_variations[0].factor=='0.01'
    invalid=deepcopy(raw); invalid['decisions'][1]['rendering']['output_unit']='kg'
    bad_result=Planner(Registry(),FakeAdapter([json.dumps(invalid)]),tmp_path/'bad',GenerationPolicy(repair_budget=0),planning_mode='semantic')
    install_builtins(bad_result.registry)
    assert not bad_result.plan(b,'T').validation.executable


def test_response_schema_rejects_invented_constraint_keys(tmp_path):
    registry=Registry(); install_builtins(registry)
    b=bundle(); p=Planner(registry,None,tmp_path,planning_mode='semantic')
    schema=semantic_schema(p._payload(b,b.tables[0]))
    good={'decisions':decisions()}
    good['decisions'][0]['constraints']={'nullable':False,'min':1,'max':4}
    validator=Draft202012Validator(schema)
    assert validator.is_valid(good)
    for extra in ({'identity':'copy a related value'},{'nullable':'false'},{'output_type':'integer'}):
        bad=deepcopy(good); bad['decisions'][0]['constraints'].update(extra)
        assert not validator.is_valid(bad)


def test_replay_refuses_existing_output_without_overwriting_results(tmp_path,monkeypatch):
    from scripts.replay_saved_contract_trials import main
    folder=tmp_path/'existing'; folder.mkdir()
    marker=folder/'replay_summary.json'; marker.write_text('original experiment')
    monkeypatch.setattr('sys.argv',['replay','--source',str(tmp_path/'source'),'--out',str(folder)])
    with pytest.raises(FileExistsError): main()
    assert marker.read_text()=='original experiment'
