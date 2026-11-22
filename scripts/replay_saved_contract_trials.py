"""Replay saved model transcripts without inference or rewriting model responses.

Strict replays and explicitly reviewed composition checks use separate outputs.
No hardcoded domain law is installed in the compiler or population engine.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from contracts import Planner,Registry,generator_catalog,install_builtins
from contracts.capabilities import review_runtime_extension
from contracts.extension_workflow import ExtensionCoordinator
from contracts.llm import LLMResponse
from contracts.models import GenerationPolicy,InputBundle,MethodSpec,PlanResult,decode,to_json
from contracts.planner import preview_contracts
from contracts.population import populate,table_order
from contracts.registry import atomic_json,contract_id
from contracts.semantic import COMPILER_VERSION,compile_semantic
from contracts.unit_rules import conversion,normalize_unit
from contracts.validator import validate
from scripts.run_ontology_experiment import export


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tree(path):
    return {str(p.relative_to(path)):sha(p) for p in sorted(path.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}


class SavedTranscript:
    mode='semantic'
    def __init__(self,source,out):
        self.source,self.out,self.entries,self.index=source,out,[],0
        for statepath in source.glob('*/state.json'):
            directory=statepath.parent; state=read(statepath)
            request=read(directory/'request.json')
            self.entries.append({'sequence':state['sequence'],'request':request,'text':(directory/'response.txt').read_text(),
                'response_path':directory/'response.txt','model':'codex-isolated-session-model'})
        if not self.entries:
            for path in source.glob('*.json'):
                trace=read(path)
                if 'response' not in trace: continue
                payload=json.loads(trace['request']['messages'][1]['content'])
                self.entries.append({'sequence':path.stat().st_mtime_ns,'request':{'payload':payload},
                    'text':trace['response']['message']['content'],'response_path':path,'model':trace['response']['model']})
        self.entries.sort(key=lambda e:e['sequence'])

    def complete(self,request):
        if self.index>=len(self.entries): raise ValueError('Saved transcript exhausted; fresh inference is prohibited')
        entry=self.entries[self.index]
        for key in ('table','request_kind'):
            default='semantic_plan' if key=='request_kind' else None
            if request.payload.get(key,default)!=entry['request']['payload'].get(key,default):
                raise ValueError('Saved transcript does not match requested table/kind')
        self.index+=1
        directory=self.out/f'{self.index:02d}'
        atomic_json(directory/'request.json',asdict(request))
        (directory/'response.txt').write_text(entry['text'],encoding='utf-8')
        atomic_json(directory/'replay_provenance.json',{'fresh_inference':False,'source_artifact':str(entry['response_path']),
            'source_artifact_sha256':sha(entry['response_path']),'response_text_sha256':hashlib.sha256(entry['text'].encode()).hexdigest(),
            'model_response_modified':False,'old_request':entry['request'],'new_request_sha256':hashlib.sha256(to_json(asdict(request)).encode()).hexdigest()})
        return LLMResponse(entry['text'],entry['model'],{'api_calls':0,'replayed_responses':1},{})


class SavedReview:
    def __init__(self,source):
        self.reviews={}
        for receiptpath in source.rglob('review_receipt.json'):
            directory=receiptpath.parent; receipt=read(receiptpath)
            if receipt.get('disposition')!='review_for_acceptance': continue
            spec=decode(MethodSpec,read(directory/'response.txt')['proposal']['method'])
            self.reviews[to_json(spec)]=(directory,receipt)

    def __call__(self,registry,gap,completion,directory,payload):
        found=self.reviews.get(to_json(completion.proposal.method))
        if not found: return {'disposition':'pending_review','reason':'No hash-matching saved independent method review'}
        original,receipt=found; directory=Path(directory)
        source=original/receipt['source_file']
        if sha(source)!=receipt['source_sha256']: raise ValueError('Trusted review source hash mismatch')
        copy=directory/'review.py'; copy.write_bytes(source.read_bytes())
        atomic_json(directory/'review_replay.json',{'source':str(original),'source_sha256':sha(source),
            'scope':'Re-execute the saved trusted fixtures against the exact saved method; no new model code or inferred approval'})
        stat=original/'statistical_review.json'
        if stat.exists():
            assert read(stat)['implementation_sha256']==hashlib.sha256(completion.proposal.method.implementation.encode()).hexdigest()
            (directory/'historical_statistical_review.json').write_bytes(stat.read_bytes())
        module_spec=importlib.util.spec_from_file_location('trusted_review_'+sha(copy)[:12],copy)
        module=importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
        from contracts.semantic import trusted_inventory
        return review_runtime_extension(registry,gap,module.fixtures,module.checks,
            reviewer='Replay of hash-bound developer fixtures; no new acceptance inference',artifact_dir=directory,
            inventory=trusted_inventory(payload))


def replay(source,out):
    out.mkdir(parents=True,exist_ok=False)
    bundle=decode(InputBundle,read(source/'input.json'))
    for name in ('schema.json','input.json','ontology_evidence.json','ontology_evidence_audit.json','row_counts.json'):
        (out/name).write_bytes((source/name).read_bytes())
    registry=Registry(out/'registry.json'); install_builtins(registry)
    provider=SavedTranscript(source/'model_calls',out/'model_calls')
    planner=Planner(registry,provider,out,GenerationPolicy(repair_budget=1),planning_mode='semantic',
        extension_coordinator=ExtensionCoordinator(provider,SavedReview(source)))
    results=[]
    for tid in table_order(bundle):
        result=planner.plan(bundle,tid); results.append(result); export(out,results,registry,bundle)
        print(source.name,next(t.name for t in bundle.tables if t.id==tid),result.validation.status,flush=True)
    report={'kind':'strict_untouched_saved_response_replay','compiler_version':COMPILER_VERSION,'fresh_inference_calls':0,
        'source':str(source),'saved_responses_consumed':provider.index,'saved_responses_available':len(provider.entries),
        'executable_tables':sum(r.validation.executable for r in results),'tables':len(results),'cache_hits':sum(r.cache_hit for r in results),
        'status':'complete' if all(r.validation.executable for r in results) else 'blocked_contracts'}
    if report['status']=='complete':
        report['population']=populate(bundle,results,registry,out/'population',row_counts=read(source/'row_counts.json'),seed=42,chunk_size=3)
    atomic_json(out/'report.json',report)
    return bundle,registry,results,report


def reviewed_composition(source,out,bundle,strict_registry,strict_results):
    """Review saved quantity-reuse intent as identity arithmetic + registered rendering.

    This is an explicit developer adaptation, never described as untouched output.
    It requires a single supported path, matching canonical units, nonnull source,
    pinned source precision and independently accepted dependencies.
    """
    out.mkdir(parents=True,exist_ok=False)
    registry=Registry(out/'registry.json'); registry.data=deepcopy(strict_registry.data)
    registry.runtime_checks=dict(strict_registry.runtime_checks)
    slots=[]
    for path in sorted((source/'model_calls').glob('*/response.txt')):
        raw=read(path)
        if raw.get('proposal',{}).get('scope')=='core_system':
            d=raw.get('decision',{})
            if d.get('canonical_unit') and (d.get('rendering') or {}).get('kind')=='unit': slots.append((path,d))
    if not slots: raise ValueError('No saved numeric quantity-rendering intent to review')
    path,candidate=slots[-1]
    handle=candidate['target']; table_name=handle.split('.',1)[0]
    table=next(t for t in bundle.tables if t.name==table_name)
    original_plan=None; original_path=None
    for requestpath in (source/'model_calls').glob('*/request.json'):
        request=read(requestpath)
        if request['payload'].get('table')==table_name and request['payload'].get('request_kind','semantic_plan')=='semantic_plan':
            original_path=requestpath.parent/'response.txt'; original_plan=read(original_path); break
    if original_plan is None: raise ValueError('Original model table plan unavailable')
    plan=deepcopy(original_plan)
    accepted={}
    for resolution in source.rglob('resolution.json'):
        value=read(resolution)
        if value.get('disposition') in ('accepted','reused'): accepted[value['target']]=value['decision']
    plan['decisions']=[deepcopy(accepted.get(d['target'],d)) for d in plan['decisions']]
    annotation_translations=[]
    from contracts.value_rules import CONSTRAINTS
    for decision in plan['decisions']:
        descriptive={k:v for k,v in decision.get('constraints',{}).items() if k not in CONSTRAINTS}
        if not descriptive or decision['target']==handle: continue
        # This is an explicit developer review of saved string-identity intent,
        # never a compiler rule for dropping unknown constraints.
        if set(descriptive)-{'identity','null_policy','output_type'}:
            raise ValueError('Unreviewed abstract constraint remains; do not silently discard it')
        method=next((m for m in registry.data.methods if m.spec.id==decision.get('method_id') and m.spec.version==decision.get('method_version','1')),None)
        if method is None or method.state!='accepted' or method.spec.inputs!={'source':'string'} or method.spec.outputs!={'value':'string'}:
            raise ValueError('Descriptor translation requires the independently reviewed string-identity method')
        before=deepcopy(decision['constraints'])
        decision['constraints']={k:v for k,v in before.items() if k in CONSTRAINTS}
        decision['constraints']['nullable']=False
        annotation_translations.append({'target':decision['target'],'original_constraints':before,
            'executable_constraints':deepcopy(decision['constraints']),
            'review':'Identity is enforced by the hash-bound accepted copy implementation and fixtures; output_type by its typed interface; null rejection by typed nonnull inputs and nonnull output constraints. Descriptive text retained here as reviewed metadata.'})
    if len(candidate.get('sources',[]))!=1: raise ValueError('Composition requires one explicit source path')
    source_handle=candidate['sources'][0]['attribute_ref']
    source_table_name,source_name=source_handle.split('.',1)
    source_table=next(t for t in bundle.tables if t.name==source_table_name)
    source_column=next(c for c in source_table.columns if c.name==source_name)
    source_definition=registry.find(source_column.identity)
    if source_definition is None or source_definition.generation.nulls.value['rate']!=0:
        raise ValueError('Review requires a pinned nonnull canonical source law')
    unit=normalize_unit(candidate['canonical_unit'])
    if source_definition.canonical_unit!=unit: raise ValueError('Saved source-unit assumption disagrees with canonical source contract')
    conversion(unit,candidate['rendering']['output_unit'])
    scale=source_definition.generation.pattern.value.get('scale')
    if type(scale) is not int or not 0<=scale<=8: raise ValueError('Source canonical precision must be explicit and supported')
    original_decision=next(d for d in plan['decisions'] if d['target']==handle)
    adapted=deepcopy(original_decision)
    for key in ('capability','new_method','method_id','method_version','family','parameter_bindings'): adapted.pop(key,None)
    adapted.update(kind='formula',sources=deepcopy(candidate['sources']),canonical_unit=unit,
        rendering=deepcopy(candidate['rendering']),expression={'op':'multiply','args':[{'column':source_handle},{'literal':1}]},
        parameters={'scale':scale,'rounding':'half_even'},constraints={'nullable':False},null_rate=0,
        provenance_class='model_hypothesis')
    plan['decisions']=[adapted if d['target']==handle else d for d in plan['decisions']]
    review={'kind':'developer_reviewed_composition_of_saved_model_intent','fresh_inference_calls':0,'untouched_model_run':False,
        'original_plan':str(original_path),'original_plan_sha256':sha(original_path),'saved_core_proposal':str(path),'core_proposal_sha256':sha(path),
        'original_decision':original_decision,'adapted_decision':adapted,'saved_quantity_decision':candidate,
        'reviewed_assumptions':['Accept the saved synthetic reference-quantity agreement, not an OWL entailment.',
            'Reuse the explicit FK path; keep owners/identities distinct.',
            'Source unit and precision match the pinned source contract. Identity arithmetic preserves its precision.',
            'Nonnull output plus strict materialization rejects unexpected missing input; no replacement values.',
            'Only the registered renderer applies the unit conversion and visible rounding.'],
        'source_contract':{'id':source_definition.id,'version':source_definition.version,'sha256':hashlib.sha256(to_json(source_definition).encode()).hexdigest()},
        'source_precision':scale,'new_generator_required_for_quantity_reuse':False,
        'additional_binding_annotation_reviews':annotation_translations}
    atomic_json(out/'review.json',review); atomic_json(out/'reviewed_semantic_plan.json',plan)
    planner=Planner(registry,None,out,GenerationPolicy(repair_budget=0),planning_mode='semantic')
    proposal,compiled=compile_semantic(planner._payload(bundle,table),plan,'saved-assistant-intent + explicit developer composition review')
    validation=preview_contracts(proposal,registry,validate(proposal,bundle,registry,GenerationPolicy(repair_budget=0)))
    result=PlanResult(table.id,proposal,validation,0)
    atomic_json(out/'compilation.json',compiled)
    if not validation.executable:
        atomic_json(out/'failure.json',validation); raise ValueError('Reviewed composition failed strict contract validation')
    for definition in proposal.definitions: registry.add_contract(definition)
    registry.save()
    results=[result if r.table_id==table.id else deepcopy(r) for r in strict_results]
    # These definitions were already accepted above/in the strict replay. Use
    # the existing cache-normalization path before validating them as reuses.
    for r in results:
        if r.proposal: r.proposal=planner._normalize_cached(r.proposal)
    export(out,results,registry,bundle)
    atomic_json(out/'input.json',bundle)
    for r in results:
        checked=validate(r.proposal,bundle,registry,GenerationPolicy(repair_budget=0)) if r.proposal else r.validation
        if not checked.executable:
            atomic_json(out/('revalidation_'+r.table_id+'.json'),checked)
            raise ValueError('Another table remains nonexecutable; do not publish population')
    population=populate(bundle,results,registry,out/'population',row_counts=read(source/'row_counts.json'),seed=42,chunk_size=3)
    atomic_json(out/'report.json',{'status':'complete','kind':review['kind'],'fresh_inference_calls':0,
        'not_an_untouched_model_run':True,'population':population})
    return population


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--review-composition',action='store_true')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    before=tree(args.source)
    reports={}; states={}
    try:
        for arm in ('qwen_hpc','isolated_assistant'):
            state=replay(args.source/'live'/arm,args.out/'strict_replay'/arm)
            states[arm]=state; reports[arm]=state[-1]
        if args.review_composition:
            b,r,results,_=states['isolated_assistant']
            reports['reviewed_composition']=reviewed_composition(args.source/'live/isolated_assistant',args.out/'reviewed_composition',b,r,results)
    finally:
        after=tree(args.source)
        atomic_json(args.out/'replay_summary.json',{'compiler_version':COMPILER_VERSION,'fresh_inference_calls':0,
            'baseline_unchanged':before==after,'baseline_sha256':hashlib.sha256(to_json(before).encode()).hexdigest(),'results':reports})
        if before!=after: raise ValueError('Historical baseline changed')
    print(json.dumps({k:v.get('status',v.get('total_rows')) for k,v in reports.items()}),flush=True)


if __name__=='__main__': main()
