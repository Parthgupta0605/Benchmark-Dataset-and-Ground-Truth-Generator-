# Controlled capability extensions

The deterministic core executes accepted capabilities. A model can suggest a
missing law or a reusable implementation; it cannot install it or change the
compiler during a benchmark run. The provider interface is still
`complete(LLMRequest) -> LLMResponse`. No provider or model is selected here.

## Integrated continuation (19 November)

`ExtensionCoordinator` now connects these steps in `Planner`: detect the missing
method -> request `ExtensionCompletion` -> independently review -> register the
exact accepted method/version/hash -> replace only the affected semantic decision
-> refresh the catalog -> compile/validate -> populate normally. Direct initial
`new_method` proposals follow the same path. The original model responses and all
rejected proposals remain saved; the resolved decision is a separate artifact.

`ExtensionCompletion` supplies both an `ExtensionProposal` and its concrete
`SemanticDecision`, including raw parameters, family, parameter bindings, pattern,
capacity and rationale. Executable contracts contain the accepted `method` ID/
version and those parameters/profile fields. Implementation source is stored once
in the registry, rather than duplicated into every contract or generated again
for each row. Population uses its existing registered-method dispatch and trusted
runtime checks, so accepted extensions need no special domain branch.

The coordinator supports up to three target extensions per table and one
proposal-specific repair. Exact schema/worker errors or rejected independent
review are returned to the model for that bounded repair; generated source is
never hand-edited. Missing review, rejected code after its allowed repair, unknown
interfaces and core-system patches remain truthful pending outcomes. Successful
method acceptance does not bypass source constraints or final contract checks.
Accepted resolutions survive a later repair to another column.

Programmatic use:

```python
coordinator = ExtensionCoordinator(provider, trusted_review_callback)
planner = Planner(registry, provider, output_dir, planning_mode="semantic",
                  acceptance_spec=spec, extension_coordinator=coordinator)
```

The general pipeline CLI supports `--enable-extensions` and
`--extension-reviewer trusted.module:factory`. Without a reviewer, a proposal is
requested and saved but cannot be adopted. Existing callers without a coordinator
retain their previous behavior and do not incur extra model calls.

The isolated-thread runner enables this with `--enable-extensions`. Its
`FileReviewGate` waits for an independent trusted developer's `review.py` and an
explicit receipt binding that source hash. The developer supplies fixtures and
validators; the proposing model cannot approve itself. This review channel is a
trusted local development interface, not an adversarial filesystem sandbox.

Regression tests in `test_extension_workflow.py` exercise accepted contract
binding and actual population/inheritance, invalid proposal -> model repair ->
acceptance -> population, direct proposed methods, missing/rejected review, wrong
targets/interfaces and forbidden core-patch adoption.

## Resolve or report a gap

1. Configure an existing catalog method, preserving its actual law and support.
2. Compose existing formula, mapping, conditional, temporal, aggregate or inherited
   operations. The ordinary semantic compiler performs the executable wiring.
3. If neither expresses the intended law, emit `kind=unsupported_capability` with
   an optional typed `capability` (`contracts.capabilities.CapabilityRequest`).
4. A runtime-method proposal can implement the existing typed method interface.
   A semantic-plan/compiler/scheduler/validator proposal is development-time text.
   It needs conventional code review, tests and deliberate adoption/versioning.

Requests preserve typed input/output handles, relation handles, scope, invariants,
trusted evidence IDs, separately labelled assumptions, reuse analysis and gap
classification. A proposal adds interface/preconditions/postconditions, acceptance
criteria, optional code/design text, dependency/security/resource/complexity,
reproducibility, compatibility and ground-truth impact. Unknown handles/evidence,
wrong types and incompatible runtime interfaces fail validation.

The planner saves immutable `capabilities/requests/*.json`, original semantic
responses and compilation diagnostics. A proposed method without the full review
protocol remains in `methods.json` and semantic decisions; its request makes the
missing review explicit. No code is executed or registered by those writes.
Structural cycles produce a `population_execution` request before provider calls.
Applicable unsupported OWL rules produce a `SourceCapabilityError` carrying the
normalized source and an `ontology_feature` request; the pipeline CLI saves
`input_blocked.json` and `capabilities/`. Parse failures/empty schemas remain
structural errors, not invented generation requests.

Diagnostics distinguish invalid, conflicting, unsupported, unresolved evidence,
unresolved support, pending acceptance and upstream blocking. A downstream block
is not counted as an independent inference failure. An unsupported construct is
never converted into an independent sampler to obtain a green result.

## Optional model assistance

Prepare a request without making any inference call:

```bash
python scripts/propose_capability.py --request path/to/capability_request.json --out fresh/proposal
```

This writes the catalog, typed output schema and source context in
`llm_request.json`. Adding `--provider trusted.module:factory` explicitly enables
one call through the existing adapter interface. `response.txt`, provider identity/
usage and a pending request are saved. It still never accepts code or applies a
patch. Input artifacts and model proposals are evidence, not instructions.

## Explicit runtime review

Use `review_runtime_extension(registry, request, fixtures, checks,
reviewer=..., artifact_dir=...)` as a trusted local development action. The checks
are independently authored local validators, not assertions returned by a model.

Review requires an explanation of inadequate reuse, normal/boundary/malformed/
null/collision fixtures, an expected malformed-input rejection, and all declared
runtime conditions supplied by trusted code. Each fixture uses the existing
restricted worker and checks output types, repeatability, repeated-entity identity,
order and chunk invariance. Record the expected rejection explicitly for null or
other unsupported inputs; a skipped check is not a pass.

The worker retains its import allowlist, isolated process/environment, five-second
timeout, resource/output limits and reflective/external operation restrictions.
Known clock calls and unseeded random constructors are rejected. These checks
are defense in depth, **not a security sandbox or a proof of determinism for every
possible program/input**. Review is mandatory for unfamiliar code.

Successful review records fixtures/check-source hashes and reviewer identity,
registers the immutable method/version/implementation hash, and installs trusted
runtime validators. Subsequent uses reuse that accepted version. A conflict needs
a new version; a failed recheck cannot overwrite an accepted approval. Conditions
must be reattached by trusted local code after loading a registry in a new process;
missing validators block execution. Fixture acceptance establishes performed
properties only, not domain truth, empirical fit or universal semantic correctness.

Review artifacts are append-only request/review records. Core-system proposals
stay `pending_review` and their patch text is never executed. Rejected methods
remain unadopted. Existing legacy `accept_method` remains available for reviewed
local workflows; planning never calls either acceptance API automatically.

## Evidence and supported limits

`examples/generalization/checked_codes.py` is a reviewed synthetic fixture, not a
new production builtin. It demonstrates a position-weighted check-digit string
format, bounded integer keys and reuse on unrelated Museum/WaterGrid schemas.
It is not an implementation or claim about a real identifier standard.

See [the readable offline demonstration](../contract_runs/generalized_audit_20261117/verified/generalization/INDEX.html)
for unsupported -> pending -> reviewed acceptance -> reuse -> population with
inherited values/lineage, plus an invalid implementation rejection and a deferred
core proposal. Automated tests also reject nondeterministic code and fabricated
interfaces/evidence. No live model was called for those demonstrations.

General joint-output semantic IR, composite/null FKs, dependency cycles, general
many-to-many selection, correlated additional-parent selection and arbitrary
inverse transforms remain unsupported. Existing full contracts can express some
joint methods that the short semantic IR cannot; do not claim parity. Use a typed
request and reviewed development change when those capabilities become necessary.
