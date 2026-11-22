"""Reviewed offline example of generic shared resources and relationship execution."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from contracts import (ColumnRelationship, FakeAdapter, Planner, Registry,
    ResourceAssignment, SharedPlan, SharedRendering, Vocabulary, install_builtins)
from contracts.models import Evidence, Identity, InputBundle, InputColumn, InputTable, OntologyContext, to_json
from contracts.population import populate
from contracts.registry import atomic_json


def inputs(fields):
    tables = []
    for name in ("Alpha", "Beta"):
        columns = [InputColumn(name + ".id", "id", "integer", Identity("urn:" + name, "urn:" + name + ":id"), primary_key=True)]
        columns += [InputColumn(name + "." + f, f, "string", Identity("urn:" + name, "urn:" + f)) for f in fields]
        tables.append(InputTable(name, name, ["urn:" + name], columns))
    return InputBundle(OntologyContext("reviewed-offline-fixture", "shared-resource-example-v1"), tables)


def fixtures():
    evidence = Evidence("llm_proposed", "assistant-authored-offline-fixture", "Illustrative synthetic resource; no live model or factual population claim")
    locations = Vocabulary("locations", "1", {"code": "string", "locality": "string", "region": "string"}, evidence,
        records=[{"code": str(i).zfill(5), "locality": "Locality " + str(i // 2), "region": "Region " + str(i // 4)} for i in range(8)],
        dependencies={"locality": ["code"], "region": ["locality"]})
    uses = [ResourceAssignment(t + "." + f, "locations", "1", f,
        "Sample one compatible tuple per entity, reusing the same resource", group="location", anchor=(f == "code"))
        for t in ("Alpha", "Beta") for f in locations.fields]
    overlap = SharedPlan([locations], uses,
        [ColumnRelationship("partial-overlap", "value_overlap", "Alpha.code", "Beta.code", "Controlled common support across independent populations",
            source_distinct=4, target_distinct=6, target_overlap=0.25)], assumptions=["Resource tuples and overlap are synthetic."])
    keys = Vocabulary("business-keys", "1", {"key": "string"}, evidence, records=[{"key": "K" + str(i)} for i in range(4)])
    labels = Vocabulary("composed-labels", "1", {"label": "string"}, evidence, kind="composition",
        components={"first": ["Mira", "Nora", "Lena"], "last": ["Stone", "Vale", "Reed"]}, template="{first} {last}", suffix_capacity=50)
    uses = [ResourceAssignment(t + ".key", "business-keys", "1", "key", "Independent rows referencing a shared key vocabulary", group="keys", anchor=True) for t in ("Alpha", "Beta")]
    uses.append(ResourceAssignment("Alpha.label", "composed-labels", "1", "label", "Assign a label by business key once", group="labels", anchor=True))
    reuse = SharedPlan([keys, labels], uses, [
        ColumnRelationship("key-domain", "value_overlap", "Alpha.key", "Beta.key", "Ensure both populations cover the key domain",
            source_distinct=4, target_distinct=4, target_overlap=1),
        ColumnRelationship("same-key-label", "keyed_reuse", "Alpha.label", "Beta.label", "Retrieve the canonical label for equal keys and change presentation only",
            source_key="Alpha.key", target_key="Beta.key", rendering=SharedRendering("case", case="upper"))],
        assumptions=["Synthetic key domain and label composition; case rendering preserves the assigned canonical label."])
    return [("controlled_overlap", inputs(["code", "locality", "region"]), overlap),
        ("keyed_reuse", inputs(["key", "label"]), reuse)]


def run(out):
    summary = {"provenance": "reviewed assistant-authored offline fixture; no live inference", "cases": []}
    for name, bundle, shared in fixtures():
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder / "input.json", bundle)
        registry = Registry(folder / "registry.json")
        install_builtins(registry)
        provider = FakeAdapter([to_json(shared)])
        planner = Planner(registry, provider, folder, planning_mode="shared")
        results = planner.plan_bundle(bundle)
        if not all(r.validation.executable for r in results):
            raise ValueError("Example planning failed: " + str([asdict(r.validation) for r in results]))
        atomic_json(folder / "planning_results.json", [asdict(r) for r in results])
        atomic_json(folder / "generated_contract.json", {"canonical_contracts": [asdict(d) for d in registry.data.contracts],
            "shared_resources": [asdict(r) for r in registry.data.vocabularies], "shared_plan": asdict(shared),
            "tables": [asdict(r) for r in results]})
        report = populate(bundle, results, registry, folder / "population", row_counts={"Alpha": 12, "Beta": 18}, seed=93, chunk_size=3)
        summary["cases"].append({"name": name, "rows": report["total_rows"], "live_model_calls": 0,
            "scripted_provider_calls": len(provider.requests), "shared_checks": report["shared_checks"],
            "ground_truth": report["ground_truth"]})
    atomic_json(out / "summary.json", summary)
    print(to_json(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
