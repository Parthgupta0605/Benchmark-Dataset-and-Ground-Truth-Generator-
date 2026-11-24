"""Fresh generic ontology experiment; identical deterministic code for both arms."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import Planner, Registry, generator_catalog, install_builtins
from contracts.models import GenerationPolicy
from contracts.population import populate, table_order
from contracts.providers.complete_evidence import CompleteEvidenceAdapter
from contracts.providers.file_queue import FileQueueAdapter
from contracts.providers.ollama import OllamaAdapter
from contracts.extension_workflow import ExtensionCoordinator, FileReviewGate
from contracts.registry import atomic_json
from scripts.run_pipeline import load_pipeline_inputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ontology',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--row-counts',type=Path,required=True)
    p.add_argument('--provider',choices=['file_queue','ollama'],required=True)
    p.add_argument('--profile',type=Path)
    p.add_argument('--base-url')
    p.add_argument('--evidence-transport',choices=['lossless','off'])
    p.add_argument('--repair-budget',type=int,default=0,help='explicitly authorize automatic model repairs; default stops at the first failure')
    p.add_argument('--ssh-node',help='allocated PRAGYA node; Ollama remains on its loopback')
    p.add_argument('--ssh-host', default='pragya.iitd.ac.in', help='SSH login host, user@host, or configured alias')
    p.add_argument('--ssh-socket', type=Path, help='existing SSH control socket for the login host')
    p.add_argument('--ollama-port', type=int, default=11438, help='Ollama loopback port on --ssh-node')
    p.add_argument('--response-timeout',type=float,default=3600)
    p.add_argument('--planning-mode',choices=['semantic','shared'],default='semantic')
    p.add_argument('--shared-plan',type=Path,help='Optional reviewed shared-resource plan')
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    source=out/'source'/args.ontology.name
    source.parent.mkdir(); source.write_bytes(args.ontology.read_bytes())
    report={'status':'running','provider':args.provider,'seed':42,'chunk_size':3,'repair_budget':args.repair_budget,
        'started_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'ontology_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'population_model_calls':0,'manual_response_edits':0,'historical_answer_context':False,
        'prompt_projection':'evidence_refs_v1','acceptance_spec':None,
        'source_files_sha256':{str(f.relative_to(Path(__file__).resolve().parents[1])):hashlib.sha256(f.read_bytes()).hexdigest()
            for directory in ('contracts','ontology','core','scripts')
            for f in (Path(__file__).resolve().parents[1]/directory).rglob('*.py')}}
    atomic_json(out/'pass_report.json',report)
    started=time.monotonic(); results=[]; registry=None; bundle=None
    try:
        schema,bundle,audit,load=load_pipeline_inputs(source)
        schema.save(out/'schema.json')
        for name,value in [('input',bundle),('schema_audit',audit),('ontology_load_report',load),
            ('ontology_evidence',bundle.ontology_evidence),('ontology_evidence_audit',bundle.ontology_evidence['coverage'])]:
            atomic_json(out/(name+'.json'),value)
        counts=json.loads(args.row_counts.read_text())
        atomic_json(out/'row_counts.json',counts)
        registry=Registry(out/'registry.json'); install_builtins(registry)
        evidence_transport=args.evidence_transport or 'lossless'
        if args.provider=='file_queue':
            raw=FileQueueAdapter(out/'model_calls',timeout=args.response_timeout)
            metadata={'name':raw.model,'exact_backend':'not exposed','fork_turns':'none',
                'isolation':'fresh conversation per request; shared filesystem access restricted by instructions',
                'sampling_and_tokens':'not exposed; no invented measurements'}
        else:
            profile=json.loads(args.profile.read_text())
            evidence_transport=args.evidence_transport or profile.pop('evidence_transport','lossless')
            profile.pop('evidence_transport',None)
            if args.base_url: profile['base_url']=args.base_url
            if args.ssh_node:
                from contracts.providers.pragya_rpc import PragyaRPCAdapter
                raw=PragyaRPCAdapter(node=args.ssh_node, ssh_host=args.ssh_host, control_socket=args.ssh_socket,
                    ollama_port=args.ollama_port, **profile, trace_dir=out/'model_calls', seed=42)
            else:
                raw=OllamaAdapter(**profile,trace_dir=out/'model_calls',seed=42)
            metadata={'profile':profile,'server':raw.api('/api/version'),'models':raw.api('/api/tags'),
                'show':raw.api('/api/show',{'model':profile['model']})}
        atomic_json(out/'model.json',metadata)
        provider=CompleteEvidenceAdapter(raw,out/'prompt_projection') if evidence_transport=='lossless' else raw
        report['prompt_projection']='complete_evidence_v1' if evidence_transport=='lossless' else 'off'
        coordinator=ExtensionCoordinator(provider,FileReviewGate(timeout=args.response_timeout),repair_budget=args.repair_budget)
        planner=Planner(registry,provider,out,GenerationPolicy(repair_budget=args.repair_budget),planning_mode=args.planning_mode,extension_coordinator=coordinator,
            shared_plan=json.loads(args.shared_plan.read_text()) if args.shared_plan else None,population_hints={'row_counts':counts})
        if args.planning_mode=='shared' or args.shared_plan:
            from contracts.shared_runtime import shared_table_order
            order=shared_table_order(bundle,planner.plan_shared(bundle))
        else:
            order=table_order(bundle)
        for tid in order:
            print('Planning '+next(t.name for t in bundle.tables if t.id==tid),flush=True)
            result=planner.plan(bundle,tid); results.append(result)
            export(out,results,registry,bundle)
            print(tid+' -> '+result.validation.status,flush=True)
        if planner.shared_plan is not None:
            planner.compile_dataset(bundle,results)
        report['planning']={'tables':len(results),'executable':sum(r.validation.executable for r in results),
            'repair_rounds':sum(r.repairs for r in results),'cache_hits':sum(r.cache_hit for r in results)}
        if not all(r.validation.executable for r in results):
            report['status']='blocked_contracts'
        else:
            report['population']=populate(bundle,results,registry,out/'population',row_counts=counts,seed=42,chunk_size=3)
            report['status']='complete'
    except Exception as exc:
        report.update(status='failed',error={'type':type(exc).__name__,'message':str(exc)})
        if hasattr(exc,'report'): atomic_json(out/'failure_detail.json',exc.report)
    finally:
        if registry is not None and bundle is not None: export(out,results,registry,bundle)
        report['elapsed_seconds']=time.monotonic()-started
        atomic_json(out/'pass_report.json',report)
        print(json.dumps(report.get('planning',{}))+' STATUS '+report['status'],flush=True)
    return 0 if report['status']=='complete' else 1


def export(out,results,registry,bundle):
    atomic_json(out/'planning_results.json',[asdict(r) for r in results])
    refs={(b.contract.id,b.contract.version) for r in results if r.proposal for b in r.proposal.bindings}
    atomic_json(out/'generated_contract.json',{'canonical_contracts':[asdict(d) for d in registry.data.contracts if (d.id,d.version) in refs],
        'tables':[{'name':next(t.name for t in bundle.tables if t.id==r.table_id),**asdict(r)} for r in results]})
    atomic_json(out/'generator_catalog.json',generator_catalog(registry))


if __name__=='__main__': raise SystemExit(main())
