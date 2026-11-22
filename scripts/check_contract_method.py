"""Mechanically check a reviewed method proposal before allowing registry reuse."""
import argparse
import json
import sys
import importlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.method_builder import accept_method
from contracts.models import MethodSpec, decode
from contracts.registry import Registry, atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--context", type=Path, help="JSON seed and typed inputs aligned to acceptance keys [101,202,101]")
    parser.add_argument("--checks", help="trusted local module:dict of condition validators")
    args = parser.parse_args()
    spec = decode(MethodSpec, json.loads(args.spec.read_text(encoding="utf-8")))
    parameters = json.loads(args.parameters.read_text(encoding="utf-8"))
    context = json.loads(args.context.read_text(encoding="utf-8")) if args.context else None
    checks = None
    if args.checks:
        module, name = args.checks.split(":", 1)
        checks = getattr(importlib.import_module(module), name)
    report = accept_method(Registry(args.registry), spec, parameters, checks=checks, context=context)
    atomic_json(args.report, report)
    print("accepted" if report["passed"] else "pending: " + report["error"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
