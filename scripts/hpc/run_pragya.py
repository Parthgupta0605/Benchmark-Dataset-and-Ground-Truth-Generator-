"""Submit the benchmark dataset generator to PBS or relay its contract requests over SSH."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path("scripts/hpc/run_pragya.py")
PATH_OPTIONS = ("ontology", "imports", "profile", "policy", "row_counts", "population_hints",
                "shared_plan", "scenario", "acceptance_spec", "methods_from")
SOURCE_DIRS = ("contracts", "core", "ontology", "scripts", "examples")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value, *, replace=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        if replace:
            temporary.replace(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def request_hash(request):
    data = json.dumps(request, ensure_ascii=False, allow_nan=False, sort_keys=True)
    return sha256(data.encode()).hexdigest()


def submit(args):
    if args.inference == "pragya" and (not args.ollama or not args.models):
        raise ValueError("Pragya inference requires --ollama and --models")
    if args.response_timeout <= 0:
        raise ValueError("--response-timeout must be positive")
    if args.site_packages:
        sys.path.append(str(args.site_packages.resolve()))
    sys.path.insert(0, str(ROOT))
    from contracts.providers.profile import apply_profile
    from scripts.run_pipeline import pipeline_parser
    from ontology.loader import RDF_SUFFIXES

    run = args.out.resolve()
    if any(run == ROOT / directory or ROOT / directory in run.parents for directory in SOURCE_DIRS):
        raise ValueError("Place the PBS run directory outside the pipeline source directories")
    flags = args.pipeline[1:] if args.pipeline[:1] == ["--"] else args.pipeline
    parser = pipeline_parser()
    parser.allow_abbrev = False
    supplied = {flag.split("=", 1)[0] for flag in flags}
    forbidden = supplied & {"--out", "--provider", "--base-url"}
    if forbidden:
        parser.error("Set execution and output through the PBS launcher, without " + ", ".join(sorted(forbidden)))
    pipeline = parser.parse_args([*flags, "--out", str(run / "pipeline")])
    if args.inference == "pragya" and not (pipeline.profile or "--model" in supplied):
        parser.error("Use --profile or --model to select the model on Pragya")
    if args.inference == "external" and not pipeline.profile and "--mode" not in supplied:
        flags += ["--mode", "shared"]
        pipeline.mode = "shared"
    pipeline = apply_profile(pipeline, flags)
    run.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = run / "source"
    for directory in SOURCE_DIRS:
        shutil.copytree(ROOT / directory, source / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env*", "*.key", "*.pem"))
    for key in PATH_OPTIONS:
        origin = getattr(pipeline, key)
        if origin is None:
            continue
        target = run / "inputs" / key / origin.resolve().name
        target.parent.mkdir(parents=True)
        if key == "imports" and origin.is_dir():
            target.mkdir()
            for item in origin.rglob("*"):
                if (item.suffix.lower() in RDF_SUFFIXES and ".git" not in item.parts and item.is_file()
                        and run not in item.resolve().parents):
                    copy = target / item.relative_to(origin)
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, copy)
        else:
            shutil.copy2(origin, target)
        flags = [*flags, "--" + key.replace("_", "-"), str(target)]

    settings = {"pipeline": flags, "inference": args.inference, "mode": pipeline.mode,
                "response_timeout": args.response_timeout,
                "ollama": str(args.ollama.resolve()) if args.ollama else None,
                "models": str(args.models.resolve()) if args.models else None,
                "site_packages": str(args.site_packages.resolve()) if args.site_packages else None}
    write_json(run / "job.json", settings)
    launcher = run / "run.pbs"
    worker = [sys.executable, "-u", str(source / RUNNER), "worker", str(run)]
    launcher.write_bytes(("#!/bin/bash\nset -eu\numask 077\nexec " + shlex.join(worker) + "\n").encode())
    resources = args.resources or ("select=1:ncpus=4:ngpus=1:mem=96gb" if args.inference == "pragya"
                                  else "select=1:ncpus=2:mem=16gb")
    command = [args.qsub, "-N", "benchmark", "-P", args.project, "-q", args.queue, "-r", "n", "-j", "oe",
               "-o", str(run / "scheduler.log"), "-l", resources, "-l", "walltime=" + args.walltime, str(launcher)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError("PBS submission failed: " + result.stderr.strip())
    job = result.stdout.strip()
    write_json(run / "submission.json", {"job_id": job, "inference": args.inference, "resources": resources,
                                         "walltime": args.walltime, "run": str(run)})
    print(f"Submitted {job}\nRun directory {run}")
    return 0


def start_ollama(settings, env, log):
    if not env.get("CUDA_VISIBLE_DEVICES") or env["CUDA_VISIBLE_DEVICES"] == "-1":
        raise RuntimeError("PBS did not expose a GPU to the Pragya model job")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{listener.getsockname()[1]}"
    base_url = "http://" + address
    server_env = {**env, "OLLAMA_HOST": address, "OLLAMA_MODELS": settings["models"],
                  "OLLAMA_NO_CLOUD": "1", "OLLAMA_FLASH_ATTENTION": "1",
                  "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1"}
    libraries = Path(settings["ollama"]).parent.parent / "lib" / "ollama"
    if libraries.is_dir():
        server_env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(libraries), env.get("LD_LIBRARY_PATH"))))
    process = subprocess.Popen([settings["ollama"], "serve"], env=server_env, stdout=log, stderr=subprocess.STDOUT)
    return process, base_url


def wait_for_ollama(process, base_url):
    deadline = time.monotonic() + 90
    opener = build_opener(ProxyHandler({}))
    while process.poll() is None and time.monotonic() < deadline:
        try:
            with opener.open(base_url + "/api/version", timeout=2) as response:
                if process.poll() is None and json.load(response).get("version"):
                    return
        except (URLError, TimeoutError, ValueError):
            time.sleep(1)
    raise RuntimeError("Ollama failed to start on the compute node. See server.log")


def worker(args):
    if not os.environ.get("PBS_JOBID"):
        raise RuntimeError("The pipeline worker requires a PBS allocation")
    run = args.run
    settings = read_json(run / "job.json")
    state = {"job_id": os.environ["PBS_JOBID"], "host": socket.gethostname(),
             "inference": settings["inference"], "planning": "pragya", "population": "pragya", "status": "running"}
    write_json(run / "execution.json", state)
    env = os.environ.copy()
    if settings["site_packages"]:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (settings["site_packages"], env.get("PYTHONPATH"))))
    flags = [*settings["pipeline"], "--out", str(run / "pipeline")]
    server = None
    code = 1
    try:
        if settings["inference"] == "pragya":
            no_proxy = ",".join(filter(None, ("127.0.0.1", "localhost", env.get("NO_PROXY"))))
            env.update(NO_PROXY=no_proxy, no_proxy=no_proxy)
            with (run / "server.log").open("wb") as log:
                server, base_url = start_ollama(settings, env, log)
            wait_for_ollama(server, base_url)
            flags += ["--base-url", base_url]
        else:
            env.update(LAKEGEN_MODEL_QUEUE=str(run / "queue"),
                       LAKEGEN_MODEL_RESPONSE_TIMEOUT=str(settings["response_timeout"]),
                       LAKEGEN_MODEL_MODE="semantic" if settings["mode"] == "shared" else settings["mode"])
            flags += ["--provider", "contracts.providers.file_queue:make_relay_provider"]
        with (run / "pipeline.log").open("wb") as log:
            command = [sys.executable, "-u", str(ROOT / "scripts/run_pipeline.py"), *flags]
            code = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    except Exception as exc:
        state["error"] = str(exc)
        raise
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        state.update(status="complete" if code == 0 else "failed", exit_code=code)
        write_json(run / "execution.json", state)
    return code


def exchange(run, message):
    job = read_json(run / "job.json")
    if job["inference"] != "external":
        raise ValueError("This job does not use an external model")
    queue = run / "queue"
    if message is not None:
        slot = message["slot"]
        if not re.fullmatch(r"[0-9]+_[a-f0-9]{12}", slot):
            raise ValueError("Unknown model request slot")
        directory = queue / slot
        response = directory / "relay_reply.json"
        if not response.is_file():
            state = read_json(directory / "state.json")
            if state["status"] != "pending" or state["request_sha256"] != message["reply"]["request_sha256"]:
                if not response.is_file():
                    raise ValueError("Reply does not match a pending request")
            else:
                try:
                    write_json(response, message["reply"], replace=False)
                except FileExistsError:
                    pass
        if read_json(response) != message["reply"]:
            raise ValueError("A different reply was already delivered")
        return {"delivered": slot}
    execution = run / "execution.json"
    state = read_json(execution) if execution.is_file() else {"status": "queued"}
    state["mode"] = job["mode"]
    current = queue / "current.json"
    if state["status"] == "running" and current.is_file():
        slot = read_json(current)["slot"]
        directory = queue / slot
        entry = read_json(directory / "state.json")
        if entry["status"] == "pending" and not (directory / "relay_reply.json").exists():
            state["pending"] = {"slot": slot, "state": entry, "request": read_json(directory / "request.json")}
    return state


def relay(args):
    if not args.run.startswith("/"):
        raise ValueError("--run must be the absolute run directory printed by submit")
    if args.timeout <= 0 or args.poll <= 0:
        raise ValueError("Relay timeout and poll interval must be positive")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
    if args.socket:
        ssh += ["-S", args.socket]
    remote = shlex.join([args.python, f"{args.run}/source/{RUNNER.as_posix()}", "exchange", args.run])

    def call(message=None):
        result = subprocess.run([*ssh, "--", args.host, remote], input=json.dumps(message).encode(),
                                capture_output=True, timeout=60)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace").strip() or "Pragya relay failed")
        return json.loads(result.stdout)

    adapter = None
    options = None
    if args.provider or args.model_profile:
        sys.path.insert(0, str(ROOT))
    if args.provider:
        module, name = args.provider.split(":", 1)
        adapter = getattr(importlib.import_module(module), name)()
    elif args.model_profile:
        from contracts.models import decode
        from contracts.providers.ollama import OllamaAdapter
        from contracts.providers.profile import ModelProfile

        options = asdict(decode(ModelProfile, read_json(args.model_profile)))
        options.pop("evidence_transport")  # The worker controls how its request is encoded.
    deadline = time.monotonic() + args.timeout
    while True:
        state = call()
        if options is not None and adapter is None:
            options["mode"] = "semantic" if state["mode"] == "shared" else state["mode"]
            adapter = OllamaAdapter(**options, seed=args.seed, trace_dir=args.out / "provider_calls")
        if pending := state.get("pending"):
            slot = pending["slot"]
            if not re.fullmatch(r"[0-9]+_[a-f0-9]{12}", slot):
                raise ValueError("Invalid model request slot")
            digest = pending["state"]["request_sha256"]
            if request_hash(pending["request"]) != digest:
                raise ValueError("Pragya request does not match its recorded hash")
            local = args.out / slot
            saved = local / "relay_reply.json"
            if not (local / "request.json").is_file():
                write_json(local / "request.json", pending["request"])
                write_json(local / "state.json", pending["state"])
                print(f"Model request {local}", flush=True)
            elif request_hash(read_json(local / "request.json")) != digest:
                raise ValueError("Local model request differs from the Pragya request")
            if not saved.is_file():
                if adapter is not None:
                    from contracts.llm import LLMRequest
                    try:
                        response = asdict(adapter.complete(LLMRequest(**pending["request"])))
                        write_json(saved, {"request_sha256": digest, "response": response})
                    except Exception as exc:
                        write_json(saved, {"request_sha256": digest, "error": type(exc).__name__})
                        call({"slot": slot, "reply": read_json(saved)})
                        raise
                elif (local / "response.txt").is_file() and (local / "agent_receipt.json").is_file():
                    text = (local / "response.txt").read_bytes().decode("utf-8")
                    receipt = read_json(local / "agent_receipt.json")
                    write_json(saved, {"request_sha256": digest, "text": text, "receipt": receipt})
            if saved.is_file():
                call({"slot": slot, "reply": read_json(saved)})
        if "exit_code" in state:
            print(f"Pragya job {state['status']}", flush=True)
            return state["exit_code"]
        if args.once:
            return 0
        if time.monotonic() >= deadline:
            raise TimeoutError("Relay wait expired. Check the PBS job and resume the same relay directory if needed")
        time.sleep(args.poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    job = commands.add_parser("submit", help="submit from the Pragya login node")
    job.add_argument("--out", type=Path, required=True, help="new shared Pragya run directory")
    job.add_argument("--inference", choices=("pragya", "external"), required=True)
    job.add_argument("--project", required=True, help="PBS project/account")
    job.add_argument("--queue", default="standard")
    job.add_argument("--qsub", default="qsub")
    job.add_argument("--resources", help="PBS select expression")
    job.add_argument("--walltime", default="01:00:00")
    job.add_argument("--site-packages", type=Path, help="additional installed Python dependencies on Pragya")
    job.add_argument("--ollama", type=Path, help="Ollama executable on Pragya")
    job.add_argument("--models", type=Path, help="Ollama model directory on Pragya")
    job.add_argument("--response-timeout", type=float, default=1800, help="seconds per external response")
    job.add_argument("pipeline", nargs=argparse.REMAINDER, help="normal pipeline arguments after --")
    bridge = commands.add_parser("relay", help="connect from the external model machine")
    bridge.add_argument("--host", required=True, help="SSH host or alias")
    bridge.add_argument("--socket", help="existing OpenSSH control socket")
    bridge.add_argument("--python", default="python3", help="Python command on the Pragya login node")
    bridge.add_argument("--run", required=True, help="absolute shared Pragya run directory")
    bridge.add_argument("--out", type=Path, required=True, help="local model request and response directory")
    model = bridge.add_mutually_exclusive_group()
    model.add_argument("--provider", help="trusted local module:factory, otherwise wait for response files")
    model.add_argument("--model-profile", type=Path, help="Ollama profile for the external model endpoint")
    bridge.add_argument("--seed", type=int, default=42, help="inference seed for --model-profile")
    bridge.add_argument("--once", action="store_true", help="perform one exchange and exit")
    bridge.add_argument("--poll", type=float, default=10)
    bridge.add_argument("--timeout", type=float, default=14400)
    for name in ("worker", "exchange"):
        command = commands.add_parser(name)
        command.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "exchange":
        print(json.dumps(exchange(args.run, json.load(sys.stdin)), ensure_ascii=True))
        return 0
    return {"submit": submit, "worker": worker, "relay": relay}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
