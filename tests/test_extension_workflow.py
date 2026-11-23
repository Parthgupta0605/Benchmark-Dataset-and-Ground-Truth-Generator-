from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest

from contracts import FakeAdapter, Planner, Registry, install_builtins
from contracts.capabilities import review_runtime_extension
from contracts.extension_workflow import ExtensionCompletion, ExtensionCoordinator
from contracts.models import ContractRef, GenerationPolicy, to_json
from contracts.population import populate
from contracts.semantic import SemanticDecision, SemanticPlan, trusted_inventory
from examples.generalization.checked_codes import (add_inherited_view, request_for, review_fixtures,
    unrelated_bundle, validate_codes)


def setup_case(tmp_path, *, reviewer=True, direct=False, variant=None, repairable=False):
    bundle=add_inherited_view(unrelated_bundle())
    gap=request_for(); calls=[]
    spec=gap.proposal.method
    accepted=SemanticDecision('Museum.asset_code','independent','Reviewed synthetic code law',spec.id,
        parameters={'prefix':'SYN-','width':3},family='algorithmic',unique=True,
        parameter_bindings={'prefix':'prefix','width':'width'},capacity=1000)
    completion=ExtensionCompletion(gap.proposal,accepted,gap.reuse_considered)
    pristine=deepcopy(completion)
    if variant: variant(completion)
    initial=SemanticDecision('Museum.asset_code','independent' if direct else 'unsupported_capability',gap.intent.description,
        new_method=spec if direct else None,parameters=accepted.parameters if direct else {},family='algorithmic' if direct else None,
        capability=None if direct else replace(gap,proposal=None))
    def respond(request):
        calls.append(request)
        if request.payload.get('request_kind')=='generator_extension':
            return to_json(pristine if repairable and request.payload.get('extension_repair') else completion)
        return to_json(SemanticPlan([initial] if request.payload['table']=='Museum' else []))
    provider=FakeAdapter(respond)
    registry=Registry(tmp_path/'registry.json');install_builtins(registry)
    def review(registry,request,completed,directory,payload):
        return review_runtime_extension(registry,request,review_fixtures(),{'checked_code':validate_codes},
            reviewer='independent-test-reviewer',artifact_dir=directory,inventory=trusted_inventory(payload))
    callback=review if reviewer is True else reviewer if callable(reviewer) else None
    planner=Planner(registry,provider,tmp_path/'planning',GenerationPolicy(repair_budget=0),planning_mode='semantic',
        extension_coordinator=ExtensionCoordinator(provider,callback,repair_budget=1 if repairable else 0))
    return bundle,registry,planner,calls


@pytest.mark.parametrize('direct',[False,True])
def test_accepted_new_generator_is_bound_used_and_inherited_without_blocking(tmp_path,direct):
    bundle,registry,planner,calls=setup_case(tmp_path,direct=direct)
    results=planner.plan_bundle(bundle)
    assert all(r.validation.executable for r in results),[asdict(r.validation) for r in results]
    assert len(calls)==3 # initial table, extension completion, inherited view
    assert calls[1].payload['request_kind']=='generator_extension'
    assert registry.method(ContractRef('weighted_mod10_code','1')).state=='accepted'
    definition=registry.find(bundle.tables[0].columns[1].identity)
    assert definition.method==ContractRef('weighted_mod10_code','1')
    assert definition.parameters['prefix'].value=='SYN-'
    assert definition.generation.distribution.parameter_bindings['width']=='width'
    assert results[0].proposal.planning['extensions'][0]['disposition']=='accepted'
    assert results[1].proposal.bindings[2].contract==results[0].proposal.bindings[1].contract
    for chunk in (1,3):
        report=populate(bundle,results,registry,tmp_path/str(chunk),row_count=4,chunk_size=chunk,seed=17)
        assert report['status']=='complete' and report['total_rows']==8
        rows=json.loads((tmp_path/str(chunk)/'rows.json').read_text())
        lookup={r['id']:r['asset_code'] for r in rows['Museum']}
        assert all(r['asset_code']==lookup[r['parent_id']] for r in rows['MuseumView'])
    assert (tmp_path/'1/rows.json').read_bytes()==(tmp_path/'3/rows.json').read_bytes()


@pytest.mark.parametrize('reviewer',[False,lambda *a:{'disposition':'rejected','reason':'independent review rejected'}])
def test_generated_but_unaccepted_method_does_not_execute_or_populate(tmp_path,reviewer,monkeypatch):
    import contracts.method_builder as builder
    monkeypatch.setattr(builder,'_generated_sample',lambda *a:pytest.fail('Unaccepted method executed'))
    bundle,registry,planner,calls=setup_case(tmp_path,reviewer=reviewer)
    results=planner.plan_bundle(bundle)
    assert not results[0].validation.executable
    assert registry.method(ContractRef('weighted_mod10_code','1')) is None
    assert len(calls)==2
    assert len(results)==1  # Stop before asking for any downstream table.
    assert (tmp_path/'planning/pending_review.json').exists()
    assert list((tmp_path/'planning').rglob('extensions/01/proposal_0/response.txt'))
    with pytest.raises(ValueError,match='complete proposal|unready'):
        populate(bundle,results,registry,tmp_path/'population',row_count=4)


@pytest.mark.parametrize('variant',[
    lambda c:setattr(c.decision,'target','MuseumView.asset_code'),
    lambda c:setattr(c.decision,'method_id','different_implementation'),
    lambda c:setattr(c,'proposal',replace(c.proposal,scope='core_system',method=None,design_patch='pending development only')),
])
def test_extension_cannot_change_target_interface_or_autoapply_core_patch(tmp_path,variant):
    bundle,registry,planner,calls=setup_case(tmp_path,variant=variant)
    results=planner.plan_bundle(bundle)
    assert not results[0].validation.executable
    assert registry.method(ContractRef('weighted_mod10_code','1')) is None


def test_rejected_proposal_is_repaired_by_provider_then_accepted_and_used(tmp_path):
    def invalid(c): c.proposal.method.reproducibility='wrong declaration'
    bundle,registry,planner,calls=setup_case(tmp_path,variant=invalid,repairable=True)
    results=planner.plan_bundle(bundle)
    assert all(r.validation.executable for r in results),[asdict(r.validation) for r in results]
    extensions=[r for r in calls if r.payload.get('request_kind')=='generator_extension']
    assert len(extensions)==2 and extensions[1].payload['extension_repair']['errors']
    assert len(list((tmp_path/'planning').rglob('proposal_rejection.json')))==1
    assert registry.method(ContractRef('weighted_mod10_code','1')).state=='accepted'
    assert populate(bundle,results,registry,tmp_path/'population',row_count=3)['total_rows']==6
