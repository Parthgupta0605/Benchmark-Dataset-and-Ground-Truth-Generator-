from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import time

import pytest

from contracts.llm import LLMResponse
from contracts.providers.wire_codec import unpack_payload
from contracts.semantic import SemanticDecision, SemanticPlan
from scripts.hpc import run_pragya


@pytest.mark.parametrize("mode", ["semantic", "shared"])
def test_external_reply_resumes_normal_pipeline_in_worker(tmp_path, monkeypatch, mode):
    ontology = tmp_path / "record.ttl"
    ontology.write_text('''@prefix : <urn:pragya-test:> .
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        :Record a owl:Class .
        :name a owl:DatatypeProperty; rdfs:domain :Record; rdfs:range xsd:string .''', encoding="utf-8")
    run = tmp_path / "job"
    submitted = []
    run_pipeline = subprocess.run

    def fake_scheduler(command, **kwargs):
        if command[0] == "test-qsub":
            submitted.append(command)
            return subprocess.CompletedProcess(command, 0, "123.pragya\n", "")
        return run_pipeline(command, **kwargs)

    monkeypatch.setattr(run_pragya.subprocess, "run", fake_scheduler)
    options = SimpleNamespace(out=run, inference="external", project="test", queue="test", qsub="test-qsub",
        walltime="00:05:00", resources=None, site_packages=None, ollama=None, models=None, response_timeout=60,
        pipeline=["--", "--ontology", str(ontology), "--mode", mode, "--rows", "3"])
    assert run_pragya.submit(options) == 0
    assert "select=1:ncpus=2:mem=16gb" in submitted[0]
    assert run_pragya.read_json(run / "submission.json")["job_id"] == "123.pragya"
    assert (run / "inputs" / "ontology" / ontology.name).read_bytes() == ontology.read_bytes()
    assert (run / "source/scripts/run_pipeline.py").is_file()

    monkeypatch.setenv("PBS_JOBID", "123.pragya")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_pipeline, [sys.executable, str(run / "source" / run_pragya.RUNNER), "worker", str(run)])
        deadline = time.monotonic() + 60
        while True:
            pending = run_pragya.exchange(run, None).get("pending")
            if pending:
                break
            assert not future.done() and time.monotonic() < deadline
            time.sleep(0.05)
        assert not (run / "pipeline" / "population").exists()
        digest = pending["state"]["request_sha256"]
        assert digest == run_pragya.request_hash(pending["request"])
        logical = unpack_payload(pending["request"]["payload"])
        if mode == "shared":
            assert pending["state"]["request_kind"] == "shared_plan"
            columns = {target["target"]: {"kind": "independent", "rationale": "Test fixture",
                       "method_id": "synthetic_name", "parameters": {"prefix": "Offline"}}
                       for target in logical["column_requirements"]}
            raw = json.dumps({"resources": [], "columns": columns, "relationships": [], "unresolved": []})
        else:
            decisions = [SemanticDecision(target["target"], "independent", "Test fixture", "synthetic_name",
                        parameters={"prefix": "Offline"}) for target in logical["targets"]
                        if target["canonical_law"] == "needs_decision"]
            raw = json.dumps(asdict(SemanticPlan(decisions)))
        response = {"slot": pending["slot"], "reply": {"request_sha256": "wrong", "text": raw}}
        with pytest.raises(ValueError, match="pending request"):
            run_pragya.exchange(run, response)
        response["reply"] = {"request_sha256": digest, "text": raw, "receipt": {
            "request_sha256": digest, "response_sha256": sha256(raw.encode()).hexdigest(),
            "agent_id": "isolated-test", "fork_turns": "none"}}
        run_pragya.exchange(run, response)
        run_pragya.exchange(run, response)
        assert future.result(timeout=60).returncode == 0, (run / "pipeline.log").read_text()
    execution = run_pragya.exchange(run, None)
    assert (execution["inference"], execution["planning"], execution["population"]) == ("external", "pragya", "pragya")
    assert execution["status"] == "complete"
    pipeline = run_pragya.read_json(run / "pipeline" / "pipeline_report.json")
    assert pipeline["population"]["total_rows"] == 3
    assert (run / "queue" / pending["slot"] / "response.txt").read_bytes() == raw.encode()
    assert (run / "pipeline" / "generated_contract.json").is_file()


def test_pragya_worker_uses_allocated_model_without_relay(tmp_path, monkeypatch):
    settings = {"pipeline": ["--model", "qwen-test"], "inference": "pragya", "site_packages": None,
                "ollama": "/opt/ollama/bin/ollama", "models": "/opt/models"}
    run_pragya.write_json(tmp_path / "job.json", settings)
    monkeypatch.setenv("PBS_JOBID", "123.pragya")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(RuntimeError, match="did not expose a GPU"):
        run_pragya.worker(SimpleNamespace(run=tmp_path))

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    launches = []
    server = SimpleNamespace(poll=lambda: 0)

    def serve(command, **kwargs):
        launches.append((command, kwargs["env"]))
        return server

    def run(command, **kwargs):
        launches.append((command, kwargs["env"]))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_pragya.subprocess, "Popen", serve)
    monkeypatch.setattr(run_pragya, "wait_for_ollama", lambda process, base_url: None)
    monkeypatch.setattr(run_pragya.subprocess, "run", run)
    assert run_pragya.worker(SimpleNamespace(run=tmp_path)) == 0
    (ollama, server_env), (pipeline, pipeline_env) = launches
    assert ollama == [settings["ollama"], "serve"]
    assert Path(pipeline[2]).name == "run_pipeline.py"
    assert "--provider" not in pipeline
    assert pipeline[-2:] == ["--base-url", "http://" + server_env["OLLAMA_HOST"]]
    assert server_env["CUDA_VISIBLE_DEVICES"] == "0"
    assert "127.0.0.1" in pipeline_env["NO_PROXY"]


def test_model_relay_preserves_external_provider_metadata(tmp_path, monkeypatch):
    from contracts.providers.file_queue import FileQueueAdapter

    request = {"system": "Only JSON", "payload": {"table": "T"}, "response_schema": {}}
    response = LLMResponse("{}", "outside", {"api_calls": 1}, {"temperature": 0})
    digest = run_pragya.request_hash(request)
    slot = "01_abcdef000000"
    delivered, calls = [], []

    def fake_ssh(command, *, input, **kwargs):
        message = json.loads(input)
        if message:
            delivered.append(message)
        pending = {"slot": slot, "state": {"request_sha256": digest}, "request": request}
        return subprocess.CompletedProcess(command, 0, json.dumps({"pending": pending}).encode(), b"")

    def complete(actual):
        calls.append(asdict(actual))
        return response

    monkeypatch.setattr(run_pragya.subprocess, "run", fake_ssh)
    monkeypatch.setattr(run_pragya.importlib, "import_module",
                        lambda name: SimpleNamespace(factory=lambda: SimpleNamespace(complete=complete)))
    options = SimpleNamespace(host="pragya", socket=None, python="python3", run="/shared/job", out=tmp_path,
                              provider="fixture:factory", model_profile=None, timeout=1, poll=1, once=True)
    assert run_pragya.relay(options) == 0
    assert run_pragya.relay(options) == 0
    assert calls == [request]
    assert delivered[0] == delivered[1] and delivered[0]["slot"] == slot
    result, provenance = FileQueueAdapter(tmp_path)._relay_response(delivered[0]["reply"], digest)
    assert result.usage == {"api_calls": 1, "external_model_responses": 1}
    assert result.settings == response.settings
    assert provenance == {"response_origin": "external_relay", "model": "outside"}
