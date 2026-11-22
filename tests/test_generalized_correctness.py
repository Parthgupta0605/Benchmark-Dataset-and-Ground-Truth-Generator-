"""General audit regressions using independent schemas, not the named dry runs."""
from copy import deepcopy
from dataclasses import asdict

import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.models import (ContractRef, Evidence, Fact, Identity, InputBundle,
    InputColumn, InputTable, MethodSpec, OntologyContext, to_json)
from contracts.semantic import SemanticDecision, SemanticError, SemanticPlan, compile_semantic
from contracts.validator import validate


def bundle_with(columns):
    return InputBundle(OntologyContext('reviewed-audit-fixture','a'*64),[
        InputTable('objects','Objects',['urn:audit:Object'],columns)])


def payload_for(bundle, tmp_path, registry=None):
    registry=registry or Registry();install_builtins(registry)
    planner=Planner(registry,None,tmp_path,planning_mode='semantic')
    return planner._payload(bundle,bundle.tables[0]),registry


def test_conflicting_local_shared_canonical_laws_are_not_silently_discarded(tmp_path):
    identity=Identity('urn:audit:Object','urn:audit:measure')
    bundle=bundle_with([InputColumn('a','a','integer',identity),InputColumn('b','b','integer',identity)])
    payload,_=payload_for(bundle,tmp_path)
    decisions=[SemanticDecision('Objects.a','independent','Synthetic first law.','sample_integer',parameters={'min':1,'max':5}),
        SemanticDecision('Objects.b','independent','Different incompatible law.','sample_integer',parameters={'min':100,'max':105})]
    with pytest.raises(SemanticError,match='canonical'):
        compile_semantic(payload,SemanticPlan(decisions),'offline-audit')


def test_source_unit_alias_preserves_identity_and_exact_fact(tmp_path):
    c=InputColumn('temperature','reference','decimal',Identity('urn:audit:Object','urn:audit:thermal',{'unit':'Celsius'}),
        facts=[Fact('unit','Celsius',Evidence('schema_conversion','temperature'))])
    bundle=bundle_with([c]);payload,registry=payload_for(bundle,tmp_path)
    decision=SemanticDecision('Objects.reference','independent','Bounded synthetic reference temperature.',
        'sample_decimal',parameters={'min':0,'max':40,'scale':2})
    proposal,_=compile_semantic(payload,SemanticPlan([decision]),'offline-audit')
    report=validate(proposal,bundle,registry)
    assert report.executable,asdict(report)
    assert proposal.definitions[0].identity.context['unit']=='Celsius'
    assert proposal.definitions[0].constraints['unit'].value=='Celsius'


def test_unaccepted_method_spec_cannot_misstate_reproducibility():
    from contracts.method_builder import mechanically_validate
    spec=MethodSpec('constant_checked','1','Generic deterministic fixture',{'value':'integer'},
        {'type':'object','properties':{},'additionalProperties':False},
        reproducibility='wall_clock_dependent',implementation='def generate(context, parameters, entity_keys):\n    return [{"value": 7} for key in entity_keys]\n')
    assert not mechanically_validate(spec,{})['passed']


def test_clock_dependent_source_is_rejected_before_acceptance():
    from contracts.method_builder import mechanically_validate
    spec=MethodSpec('clock_day','1','Uses unstated wall clock',{'value':'string'},
        {'type':'object','properties':{},'additionalProperties':False},imports=['datetime'],
        implementation='import datetime\ndef generate(context, parameters, entity_keys):\n    return [{"value": str(datetime.date.today())} for key in entity_keys]\n')
    assert not mechanically_validate(spec,{})['passed']


def test_rechecking_an_accepted_method_cannot_corrupt_its_acceptance_record():
    from contracts.method_builder import accept_method
    registry=Registry()
    spec=MethodSpec('bounded_label','1','Returns an explicitly configured label',{'value':'string'},
        {'type':'object','properties':{'label':{'type':'string'}},'required':['label'],'additionalProperties':False},
        implementation='def generate(context, parameters, entity_keys):\n    return [{"value": parameters["label"]} for key in entity_keys]\n')
    assert accept_method(registry,spec,{'label':'vetted'})['passed']
    original=deepcopy(asdict(registry.method(ContractRef(spec.id,spec.version))))
    assert not accept_method(registry,spec,{})['passed']
    assert asdict(registry.method(ContractRef(spec.id,spec.version)))==original


def test_raw_omitted_null_policy_is_not_claimed_as_model_inference(tmp_path):
    c=InputColumn('x','label','string',Identity('urn:audit:Object','urn:audit:label'))
    bundle=bundle_with([c])
    raw={'decisions':[{'target':'Objects.label','kind':'independent','method_id':'synthetic_name',
        'parameters':{'prefix':'Object'},'rationale':'Fictional labels only.'}]}
    registry=Registry();install_builtins(registry)
    result=Planner(registry,FakeAdapter([__import__('json').dumps(raw)]),tmp_path,planning_mode='semantic').plan_bundle(bundle)[0]
    assert result.validation.executable
    assert result.proposal.definitions[0].generation.nulls.evidence.origin=='policy_default'


def test_same_typed_dependency_roles_are_explicit_and_not_guessed(tmp_path):
    from contracts.method_builder import accept_method
    from contracts.semantic import SourceRef
    cols=[InputColumn(name,name,'integer',Identity('urn:audit:Object','urn:'+name)) for name in ('left','right','difference')]
    bundle=bundle_with(cols);payload,registry=payload_for(bundle,tmp_path)
    spec=MethodSpec('ordered_difference','1','Reviewed ordered subtraction',{'value':'integer'},
        {'type':'object','properties':{},'additionalProperties':False}, inputs={'minuend':'integer','subtrahend':'integer'},
        implementation='def generate(context, parameters, entity_keys):\n    return [{"value": r["minuend"] - r["subtrahend"]} for r in context["inputs"]]\n')
    assert accept_method(registry,spec,{},context={'seed':17,'inputs':[{'minuend':8,'subtrahend':3},{'minuend':6,'subtrahend':2},{'minuend':8,'subtrahend':3}]})['passed']
    payload,_=payload_for(bundle,tmp_path,registry)
    ds=[SemanticDecision('Objects.'+name,'independent','Reviewed synthetic interval.','sample_integer',parameters={'min':1,'max':9}) for name in ('left','right')]
    dependency=SemanticDecision('Objects.difference','method','Ordered difference; subtraction is not commutative.',
        'ordered_difference',sources=[SourceRef('Objects.left'),SourceRef('Objects.right')],family='conditional')
    with pytest.raises(SemanticError,match='roles'):
        compile_semantic(payload,SemanticPlan(ds+[dependency]),'offline-audit')
    dependency.sources[0].role='minuend';dependency.sources[1].role='subtrahend'
    proposal,_=compile_semantic(payload,SemanticPlan(ds+[dependency]),'offline-audit')
    assert validate(proposal,bundle,registry).executable
    op=next(o for o in proposal.dependencies if o.method and o.method.id=='ordered_difference')
    assert op.input_fields=={'left':'minuend','right':'subtrahend'}
    dependency.sources[1].role='minuend'
    with pytest.raises(SemanticError,match='role'):
        compile_semantic(payload,SemanticPlan(ds+[dependency]),'offline-audit')
