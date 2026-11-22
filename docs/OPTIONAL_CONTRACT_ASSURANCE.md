# Optional contract assurance sidecar

Implemented 21 November 2026. This is an experimental, removable layer for the
shared column/group engine. It does not change the contract format, planner's
semantic decisions, registry schema, or generator selection.

## Enable or disable

Both `scripts/run_pipeline.py` and `scripts/plan_contracts.py` accept:

| Flag | Behaviour |
| --- | --- |
| `--assurance off` | Default. Original planner/population path; no assurance package import or sidecar artifacts. |
| `--assurance audit` | Record coverage, drift, execution evidence and review requests; do not add an assurance publication gate. Existing core failures still fail the run. |
| `--assurance enforce` | Block execution/publication on unsupported or violated assurance obligations and retain human-review requests. |

For example:

```bash
python scripts/run_pipeline.py --ontology example.ttl --mode shared --shared-plan shared_plan.json --out contract_runs/example_assured --assurance enforce --assurance-sample-rows 8
```

`--assurance-sample-rows` is a fixed row budget per participating table per group
audit, plus one rendering audit per table. Default 8, range 0..1024. Zero disables
output sampling while retaining construction checks, plan freezing, support
witnesses and execution monitoring. This does not disable existing validators.

## Programmatic use and removal

```python
from contracts import Planner
from contracts.assurance import AssuranceSession

session = AssuranceSession("run/assurance", mode="enforce", sample_rows=8)
planner = session.wrap_planner(Planner(registry, provider, "run", planning_mode="shared"))
results = planner.plan_bundle(bundle)
report = session.populate(bundle, results, registry, "run/population",
                          row_counts=counts, seed=42, chunk_size=256)
```

The CLI's table-by-table planning path also uses the adapter and certifies its
final `compile_dataset` call. Compile and populate with the same session.
Do not change accepted inputs after certification; replan/recertify a revised
contract explicitly.

To disable, use `--assurance off` or the original `Planner` and `populate` APIs.
For a programmatic feature switch, `AssuranceSession(..., mode="off")` returns
the original planner and delegates population without the observer.

All assurance logic lives in `contracts/assurance/`. The core planner is unchanged.
The only core seams are an optional `assurance=None` population argument and
optional operation lifecycle callbacks in the grouped executor. With no observer
these branches do nothing and do not import the package. The package can therefore
be removed while leaving those dormant seams and default/off CLI paths intact.
Enabled invocations naturally require the package to exist.
Its regression module skips when the optional package is absent.

## Construction checks

The sidecar independently inspects the accepted metadata and bounded resources:

- One writer per column, complete writer coverage, explicit input edges and
  producer-before-consumer operation order.
- Group outputs and key inputs, batch-only canonical retention, compatible
  resource fields/weights/null/uniqueness policies, and attribute/group law agreement.
- Local related fields share one record-selection operation.
- Keyed relationships use one canonical generator, matching declared keys and
  fields; source/target values are outputs rather than copy dependencies.
- Declared occurrence mappings/case choices, identity alternatives and scopes
  survive compilation.
- Controlled-overlap operations connect separate generators to support preparation.
- Resource typing and functional dependencies hold on the bounded resource seeds.
- Ordinary dependency inputs, outputs and paths remain represented in operations.
- Generator interfaces match exact accepted repository specs or explicitly
  supplied trusted method rules.

Every check has an ID, guarantee, disposition and relevant operation IDs. A scalar
policy or strict key-set coverage that still depends on existing runtime checks
is labelled `runtime_required`, not falsely certified by plan inspection.
Statistical frequencies and domain realism are not construction guarantees.

## Frozen executable specification

The certificate binds the normalized input bundle, proposals/bindings, bound
registry contracts, resources, used methods and complete operation plan. New vs
reused contract bookkeeping is normalized without discarding executable metadata.
Generation policy and runtime source hashes are also recorded.

Population may still rebuild its plan through the existing core API, but the
sidecar compares its hash and executable snapshot before generation. Changes to
the accepted contract, resources, method implementation/metadata, policy or
runtime source invalidate certification. The final check repeats the executable
metadata comparison before publication.

Hashes detect drift within this trusted local workflow. They are not signatures,
formal proofs of Python, or protection against someone rewriting the sidecar and
all its evidence.

## Runtime evidence without a population scan

The grouped executor reports operation starts/completions and emitted row totals
while performing its existing loops. The sidecar checks precedence, duplicate or
missing operations and observed emission totals. Aggregate totals still rely on
existing aggregate validation and are not independently counted by the sidecar.

Overlap checks inspect the finite constructed support sets, their positive
weights, intersection/union, and sufficient row counts for the ordinal coverage
schedule. This is a construction witness, not a measured population distinct set.

Canonical tuple/key audits and final identity/mapping/case rendering audits use
deterministic indexed row lookups. They do not call `RowStore.scan`, construct
population-sized caches, or retain generated canonical values across the dataset.
Group sampled-key evidence distinguishes actual cross-occurrence comparisons
from cases where no matching sampled keys were exercised. Empty tables and zero
audit budgets are reported explicitly.

Additional assurance work scales with schema/operation/resource size and the
fixed audit budget, not the population cell count. There is small per-batch
counter overhead in existing generation loops. Sampling can detect bugs but is
not an exhaustive output guarantee. Construction guarantees depend on the
accepted primitives and pinned runtime behaving as reviewed.

**Existing scalar, materialized shared, join-observation, acceptance and sealing
checks remain unchanged.** Some of those already scan outputs. Enabling this
sidecar does not make the entire current pipeline independent of population size
or remove those established checks.

## Human review and extension

The model continues to propose joins, dependency semantics, seeds, perturbations
and generators. The sidecar never invents a relationship or substitutes a weaker
generator to make a check pass.

Exceptions and unsupported guarantees produce structured requests with phase,
reason, affected requirement/operation IDs where available, and explicit possible
resolutions. Requests have `awaiting_human_review` status. Human actions can clarify
or revise a contract, supply a reviewed capability, correct implementation, or
revise infeasible parameters. An exception is not automatically evidence that
the contract's semantics are wrong.

In enforce mode a temporary provider observer surfaces explicit model `unresolved`
declarations and invalid/infeasible shared requirements before a planner repair
can change their meaning or targets. Routine malformed-JSON repair keeps its
existing behaviour. The observer neither edits responses nor adds model calls;
the original provider is restored after the call. Audit mode retains these
review requests even if the core's bounded repair later produces an executable
plan. Review packets preserve the model proposal; rejected construction plans
also retain `frozen_spec.json` for concrete inspection.

Editing a review receipt to "approved" does not bypass any check. Resolve the
underlying issue and rerun planning/certification. Existing capability-extension
review can accept reusable generator implementations and trusted runtime validators;
core changes retain the conventional development workflow.

Unknown generators need an additional local construction rule before this layer
can certify their use. `MethodRule` binds a method ID/version, exact spec SHA256,
reviewer, guarantee scope and a trusted parameter-check callable. Rules are passed
programmatically to `AssuranceSession(method_rules=...)`; they are never loaded
from model-produced JSON. Acceptance of a method and acceptance of its abstract
guarantee are separate. A parameter check is a reviewed assertion of a scoped
guarantee, not a formal proof of arbitrary implementation code.

## Artifacts

- `assurance/frozen_spec.json`: executable metadata, no generated rows.
- `assurance/certificate.json`: plan/input/policy/source identities and assumptions.
- `assurance/report.json`: coverage, execution receipts, sample evidence and limits.
- `assurance/review_requests/*.json`: unresolved exceptions for human review.
- `population/private/contract_assurance.json`: publication-time receipt.
- `contract_assurance` in the population manifest/report: compact sidecar summary.

The existing `assurance` manifest field belongs to scenario acceptance and is
preserved separately. If a pipeline rerun fails while a previous successful run
exists, that successful output is preserved and sidecar review artifacts are
copied to `<output>.last_failure/assurance/` alongside the existing failure report.

Tests are in `tests/test_assurance.py`. They use offline fixtures, not live model
discovery or a scalability experiment.

Recorded validation: 28 assurance cases and 125 related regression cases passed.
The final assurance run included the existing CLI regression as well: 29 checks
passed in 30.37s. Fixed-budget audits were checked on 30- and 100-row fixtures;
this establishes the implemented audit-budget behaviour, not million-row
throughput or total-pipeline memory performance.
