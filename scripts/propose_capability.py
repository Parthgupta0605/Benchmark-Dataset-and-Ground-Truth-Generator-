"""Prepare a capability proposal request; optionally call an explicitly selected provider.

Never execute, accept or apply the resulting code/patch. Review remains a separate
trusted development action. Omit --provider for an entirely offline request artifact.
"""
import argparse
from dataclasses import asdict, replace
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts.capabilities import ExtensionProposal, extension_request, persist_request, validate_request
from contracts.models import decode
from contracts.registry import Registry, atomic_json, install_builtins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", help="trusted module:factory; explicitly enables one inference call")
    args = parser.parse_args()
    raw = json.loads(args.request.read_text(encoding="utf-8"))
    gap = validate_request(raw.get("request", raw))
    registry = Registry(args.registry) if args.registry else Registry()
    if not args.registry:
        install_builtins(registry)
    source_context = {k: raw[k] for k in ("trusted_evidence", "trusted_source_diagnostics") if k in raw}
    request = extension_request(gap, registry, source_context=source_context)
    atomic_json(args.out / "source_context.json", source_context)
    atomic_json(args.out / "llm_request.json", asdict(request))
    if args.provider:
        module, factory = args.provider.split(":", 1)
        response = getattr(importlib.import_module(module), factory)().complete(request)
        args.out.mkdir(parents=True, exist_ok=True)
        if len(response.text.encode()) > 2_000_000:
            raise ValueError("Extension response exceeds prototype byte limit")
        (args.out / "response.txt").write_text(response.text, encoding="utf-8")
        atomic_json(args.out / "provider.json", {"model": response.model, "usage": response.usage})
        proposal = decode(ExtensionProposal, json.loads(response.text))
        gap = replace(gap, proposal=proposal)
    artifact = persist_request(args.out, gap)
    print(artifact["id"] + ": " + artifact["disposition"] + "; no code adopted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
