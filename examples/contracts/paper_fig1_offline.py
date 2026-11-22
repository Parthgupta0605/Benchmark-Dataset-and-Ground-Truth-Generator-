"""Replay Figure 1 proposals authored in chat on 15 October 2026.

Semantic choices live in assistant_decisions.json. This script only expands
those explicit decisions into typed proposals, executes the existing planner,
and checks reviewed method implementations. It does not infer new contracts.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from contracts.input_adapter import adapt_schema
from contracts.catalog import generator_catalog
from contracts.llm import build_request
from contracts.method_builder import accept_method, sample_binding
from contracts.models import (AttributeContract, Binding, ContractRef, Dependency,
    DistributionSpec, Evidence, GenerationProfile, MethodSpec, Parameter, Proposal, Resource, decode)
from contracts.profiles import distribution_sample_report
from contracts.planner import Planner, artifact_name
from contracts.registry import Registry, atomic_json, contract_id, install_builtins
from ontology.audit import audit
from ontology.parser import parse_ontology
from ontology.schema_builder import build_schemata
from examples.contracts.saved_response_provider import SavedResponseProvider, input_fingerprint


def check_iban(records, parameters, context):
    for record in records:
        value = record["value"]
        if len(value) != 22 or not value.startswith("GB") or value[4:8] != "TEST":
            return False
        moved = value[4:] + value[:4]
        digits = "".join(str("ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(c) + 10) if c.isalpha() else c for c in moved)
        if int(digits) % 97 != 1:
            return False
    return True


def check_address(records, parameters, context):
    for record in records:
        locality = int(record["city"].rsplit(" ", 1)[1])
        region = int(record["state"].rsplit(" ", 1)[1])
        if region != locality // 100 or record["zipcode"] != f"{region + 10:02d}{locality:03d}":
            return False
    return True


CHECKS = {
    "choice_membership": lambda rows, params, ctx: all(r["value"] in params["choices"] for r in rows),
    "alphabet_and_length": lambda rows, params, ctx: all(len(r["value"]) == params["length"] and set(r["value"]) <= set(params["alphabet"]) for r in rows),
    "security_profile_alignment": lambda rows, params, ctx: all(r["legal_name"].startswith(r["ticker"] + " ") for r in rows),
    "gb_iban_shape_and_mod97": check_iban,
    "synthetic_address_alignment": check_address,
}


def expand_decisions(table, bundle, decisions, registry):
    """Mechanical serialization of explicit assistant choices, not inference."""
    choices = decisions["tables"][table.name]
    columns = {c.name: c for c in table.columns}
    all_columns = {c.id: c for t in bundle.tables for c in t.columns}
    new, reused, bindings = [], {}, []
    ev = Evidence("llm_proposed", "offline-assistant:paper-fig1", "Authored in this chat; synthetic choices, not ontology facts")
    for name, choice in choices["columns"].items():
        column = columns[name]
        definition = registry.reusable(column.identity)
        if definition:
            ref = ContractRef(definition.id, definition.version)
            reused[ref.id, ref.version] = ref
        else:
            primary = all_columns[column.foreign_column] if column.foreign_column else column
            constraints = {}
            if primary.primary_key:
                pk_ev = Evidence("schema_conversion", primary.id, "Primary key synthesized by schema conversion")
                constraints = {"unique": Parameter(True, pk_ev), "nullable": Parameter(False, pk_ev)}
            if "enum" in choice:
                constraints["enum"] = Parameter(choice["enum"], ev)
            spec = choice["generation"]
            profile = GenerationProfile(DistributionSpec(Parameter(spec["family"], ev), spec["parameter_bindings"], spec.get("conditioning", [])),
                *[Parameter(spec[key], ev) for key in ("pattern", "nulls", "duplicates", "cardinality", "dependencies", "domain_rationale")])
            definition = AttributeContract(contract_id(column.identity), registry.expected_version(column.identity), column.identity, column.dtype,
                choice["category"], Evidence("schema_conversion", primary.id) if primary.primary_key else ev,
                ContractRef(choice["method"], "1"), choice.get("output_field", "value"),
                {k: Parameter(v, ev) for k, v in choice.get("parameters", {}).items()}, constraints,
                joint_group=choice.get("joint_group"), generation=profile)
            new.append(definition)
            ref = ContractRef(definition.id, definition.version)
        bindings.append(Binding(column.id, ref, "reference" if column.foreign_table else "base",
            column.entity_path, "referenced_entity" if column.entity_path else "row_entity",
            entity_owner_iri=column.semantic_owner_iri or column.identity.owner_iri))
    groups = []
    for group in choices.get("joint_groups", []):
        mapping = {columns[name].id: output for name, output in group["outputs"].items()}
        groups.append(Dependency(group["id"], "joint", [], list(mapping), ev, "entity",
            method=ContractRef(group["method"], "1"), output_fields=mapping))
    method_ids = {d.method.id for d in new if d.method}
    methods = [decode(MethodSpec, value) for value in decisions["methods"] if value["id"] in method_ids]
    resources = [Resource("parameter-vocabulary-" + name.lower().replace(" ", "-"), "parameter_vocabulary", ev,
        items=choice["enum"], resolved=True, assurance="synthetic selected vocabulary; not a verified exhaustive code list", capacity=len(choice["enum"]))
        for name, choice in choices["columns"].items() if "enum" in choice]
    return Proposal(table.id, new, list(reused.values()), bindings, groups, methods, resources,
        choices["assumptions"], row_meaning=Parameter(choices["row_meaning"], ev))


def write_summary(out, bundle, results, registry, samples):
    atomic_json(out / "generator_catalog.json", generator_catalog(registry))
    used_refs = {(b.contract.id, b.contract.version) for r in results for b in r.proposal.bindings}
    contracts = {c.id: asdict(c) for c in registry.data.contracts if (c.id, c.version) in used_refs}
    by_name = {t.id: t for t in bundle.tables}
    used_methods = {(value["method"]["id"], value["method"]["version"]) for value in contracts.values() if value["method"]}
    table_views = []
    for r in results:
        table = by_name[r.table_id]
        columns = {c.id: c for c in table.columns}
        bindings = []
        for binding in r.proposal.bindings:
            record = asdict(binding)
            record["column_name"] = columns[binding.column_id].name
            resolved = registry.get(binding.contract)
            record["generation"] = asdict(resolved.generation)
            record["parameters"] = {k: asdict(v) for k, v in resolved.parameters.items()}
            record["constraints"] = {k: asdict(v) for k, v in resolved.constraints.items()}
            column = columns[binding.column_id]
            if column.foreign_table:
                target = by_name[column.foreign_table]
                target_column = next(c for c in target.columns if c.id == column.foreign_column)
                record["reference_target"] = {"table": target.name, "column": target_column.name}
            bindings.append(record)
        view = {"table": table.name, "status": r.validation.status, "bindings": bindings,
            "dependencies": [asdict(d) for d in r.proposal.dependencies],
            "assumptions": r.proposal.assumptions, "unresolved": r.proposal.unresolved}
        table_views.append(view)
        own_contract_ids = {b.contract.id for b in r.proposal.bindings}
        filename = table.name.lower().replace(" ", "_") + ".contract.json"
        atomic_json(out / filename, {"format_version": "0.2", "run_kind": "offline-assistant-authored", **view,
            "canonical_contracts": [value for key, value in contracts.items() if key in own_contract_ids]})
    result = {"format_version": "0.2", "run_kind": "offline-assistant-authored", "live_model_calls": 0,
        "ontology": asdict(bundle.ontology), "canonical_contracts": list(contracts.values()),
        "methods": [asdict(m) for m in registry.data.methods if (m.spec.id, m.spec.version) in used_methods],
        "resources": [asdict(resource) for r in results for resource in r.proposal.resources],
        "tables": table_views}
    atomic_json(out / "generated_contract.json", result)
    atomic_json(out / "report.json", {"run_kind": "offline-assistant-authored", "live_model_calls": 0,
        "results": [asdict(r) for r in results], "sample_checks": samples,
        "semantic_assurance": "unverified; synthetic methods and choices",
        "scenario_ground_truth": "not_certified"})
    lines = ["# Figure 1 contract run", "", "Offline assistant-authored proposals, replayed through the existing planner. No live API calls.", "",
             "Schema: 3 tables, 19 columns, 2 foreign-key references. All original OWL statements remain source metadata.",
             f"Contract format: 0.2; {len(contracts)} active canonical definitions for 19 column bindings. Historical registry versions are retained.", ""]
    for r in results:
        table = by_name[r.table_id]
        lines += [f"## {table.name}", "", f"Status: `{r.validation.status}`.", "", "| Column | Role | Canonical generator | Declared law |", "|---|---|---|---|"]
        cols = {c.id: c for c in table.columns}
        for binding in r.proposal.bindings:
            d = registry.get(binding.contract)
            detail = d.method.id + "." + d.output_field
            if binding.role == "reference":
                target = next(t for t in bundle.tables if t.id == cols[binding.column_id].foreign_table)
                detail = "lookup " + target.name + ".ID (same canonical ID contract)"
            lines.append(f"| {cols[binding.column_id].name} | {binding.role} | {detail} | {d.generation.distribution.family.value} |")
        lines += ["", "Assumptions:", ""] + ["- " + a for a in r.proposal.assumptions] + [""]
    lines += ["## Files to inspect", "", "- `generated_contract.json`: all canonical definitions, named bindings, method code/hashes, and resource manifests.",
        "- `listed_security.contract.json`, `organization.contract.json`, `postal_address.contract.json`: individual table views.",
        "- `samples.json`: tiny checked samples; `schema.json` and `input.json`: upstream and normalized inputs.",
        "- `distribution_checks.json`: 5,000-sample diagnostics for each categorical/normal/lognormal binding; agreement with declared laws does not establish domain realism.",
        "- `generator_catalog.json`: accepted reusable generators, prototype types and extension policy; new implementations still need checking.",
        "- `authored_requests/`, `responses/`, `runs/`, `method_checks/`: planner prompts, saved responses, validation and execution evidence.", "",
        "## Reproduce", "", "From the repository root:", "", "```bash", "python examples/contracts/paper_fig1_offline.py --out contract_runs/paper_fig1", "```", "",
        "This reruns schema extraction and replays the explicit assistant decisions. It does not perform fresh LLM inference. Existing registry definitions are reused.", "",
        "## What this run establishes", "", "- Contract JSON and all bindings pass the real local validator.",
        "- Proposed method implementations pass bounded execution/type/determinism checks.",
        "- Tiny sample rows satisfy the two declared PK/FK references and joint synthetic address/name rules.",
        "- This is not live-provider evaluation or bulk population.", "",
        "## Limits exposed by this ontology", "",
        "- Both Sector columns now reference the same canonical contract/version, including vocabulary and weighted probabilities. Bindings preserve their different entity owners. Shared entities and requested overlap still belong to the later scenario stage.",
        "- Earnings uses an explicitly assumed truncated lognormal prior, and Profit an illustrative truncated normal prior. Family/parameters are domain proposals, not fitted or verified financial laws; the ontology supplies no formula, accounting period or currency unit.",
        "- Addresses are fictional internally consistent tuples. IBAN values have a synthetic TEST bank component; shape/checksum validity does not establish a real bank account.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def tiny_samples(bundle, registry, results):
    keys = {"Listed Security": [1, 2, 3], "Organization": [10, 20], "Postal Address": [100, 200]}
    relation_maps = {"http://example.org/toy-fibo#listedBy": {1: 10, 2: 20, 3: 10},
                     "http://example.org/toy-fibo#locatedIn": {10: 100, 20: 200}}
    by_id = {t.id: t for t in bundle.tables}
    rows = {}
    for result in results:
        table = by_id[result.table_id]
        cols = {c.id: c for c in table.columns}
        values = {cols[b.column_id].name: sample_binding(registry, b, keys[table.name], relation_maps, 2026)
                  for b in result.proposal.bindings}
        rows[table.name] = [{name: values[name][i] for name in values} for i in range(len(keys[table.name]))]
    assert {r["listedBy"] for r in rows["Listed Security"]} <= {r["ID"] for r in rows["Organization"]}
    assert {r["locatedIn"] for r in rows["Organization"]} <= {r["ID"] for r in rows["Postal Address"]}
    assert check_iban([{"value": r["IBAN"]} for r in rows["Organization"]], {}, {})
    assert check_address([{ "city": r["City"], "state": r["State"], "zipcode": r["Zipcode"]}
                          for r in rows["Postal Address"]], {}, {})
    return {"purpose": "tiny mechanical check, not bulk population", "seed": 2026, "rows": rows,
            "fk_containment": True, "iban_shape_and_checksum": True, "synthetic_address_coherence": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("contract_runs/paper_fig1"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ontology = Path("ontologies/toy_paper_fig1.ttl")
    parsed = parse_ontology(ontology)
    schema = build_schemata(parsed)
    schema.save(out / "schema.json")
    atomic_json(out / "schema_audit.json", audit(schema, len(parsed.concepts)))
    bundle = adapt_schema(schema, ontology)
    atomic_json(out / "input.json", bundle)
    decisions = json.loads((Path(__file__).parent / "paper_fig1_assistant_decisions.json").read_text(encoding="utf-8"))
    atomic_json(out / "assistant_decisions.json", decisions)
    registry = Registry(out / "registry.json")
    install_builtins(registry)
    planner = Planner(registry, SavedResponseProvider(out / "responses"), out)
    results, stages = [], []
    for table in bundle.tables:
        payload = planner._payload(bundle, table)
        atomic_json(out / "authored_requests" / (artifact_name(table.id) + ".json"), asdict(build_request(payload)))
        proposal = expand_decisions(table, bundle, decisions, registry)
        atomic_json(out / "responses" / (artifact_name(table.id) + ".json"),
            {"input_fingerprint": input_fingerprint(payload), "authorship": "current chat; offline assistant-authored",
             "response": asdict(proposal)})
        initial = planner.plan(bundle, table.id)
        stages.append({"table": table.name, "before_method_checks": asdict(initial.validation)})
        if initial.validation.status == "failed":
            atomic_json(out / "failed_stage.json", initial)
            raise RuntimeError("Invalid assistant-authored proposal: " + str(initial.validation.issues))
        for method in proposal.methods:
            ref = ContractRef(method.id, method.version)
            previous = registry.method(ref)
            if previous and previous.state == "accepted":
                continue
            definition = next(d for d in proposal.definitions if d.method == ref)
            report = accept_method(registry, method, {k: p.value for k, p in definition.parameters.items()}, checks=CHECKS)
            atomic_json(out / "method_checks" / (artifact_name(method.id) + ".json"), report)
            if not report["passed"]:
                raise RuntimeError("Method check failed: " + method.id + ": " + report["error"])
        final = planner.plan(bundle, table.id) if not initial.validation.executable else initial
        if not final.validation.executable:
            raise RuntimeError("Unresolved contract after method checks: " + str(final.validation.issues))
        results.append(final)
        stages[-1]["after_method_checks"] = asdict(final.validation)
        print(table.name + ": " + initial.validation.status + " -> " + final.validation.status)
    samples = tiny_samples(bundle, registry, results)
    atomic_json(out / "samples.json", samples)
    atomic_json(out / "stages.json", stages)
    write_summary(out, bundle, results, registry, samples)
    distribution_reports = {}
    by_id = {t.id: t for t in bundle.tables}
    for result in results:
        table = by_id[result.table_id]
        cols = {c.id: c for c in table.columns}
        for binding in result.proposal.bindings:
            definition = registry.get(binding.contract)
            if definition.generation.distribution.family.value in ("categorical", "normal", "truncated_normal", "lognormal", "truncated_lognormal"):
                values = sample_binding(registry, binding, list(range(5000)), {}, 2026)
                report = distribution_sample_report(definition, values)
                distribution_reports[table.name + "." + cols[binding.column_id].name] = report
                if report["passed"] is False:
                    raise RuntimeError("Distribution sample does not match declared profile: " + str(report))
    atomic_json(out / "distribution_checks.json", distribution_reports)
    print(f"Contract: {out / 'generated_contract.json'}")
    print(f"Readable results: {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
