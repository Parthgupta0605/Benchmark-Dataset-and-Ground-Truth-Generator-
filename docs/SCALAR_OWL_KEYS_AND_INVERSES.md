# Scalar OWL keys and inverse one-to-one references

20 November 2026. This extends the existing converter and deterministic execution;
it does not edit the owner's ontology or add domain-specific branches. Compiler
**7**, semantic IR **1**, contract **0.2**, validator **10**. Evidence remains
additive format **1**; existing bundles, contracts and registries remain readable.

## Supported key subset and policy

`ontology/relational_rules.py:scalar_keys` recognizes a named class with a
well-formed singleton `owl:hasKey` list referencing one declared, globally
functional datatype property with that exact named class as its single domain.
The projected field must have one of the six executable physical datatypes.
Key-bearing classes are materialized independently rather than flattened into
other classes just because they have few attributes.

The source key axiom is retained. Generation chooses distinct nonnull scalar
witnesses for distinct materialized class entities. That is an explicit stronger
generation policy, **not** an assertion that OWL keys themselves impose SQL
NOT NULL/UNIQUE or OWL's unique-name assumption. Existing synthesized technical
IDs remain the physical PKs; no automatic natural-key promotion or cross-column
value copying is introduced.

`input_adapter.adapt_schema` records `owl_key_projection`, `unique` and `nullable`
facts with conversion provenance. Existing compiler, validators and method
feasibility rules enforce them. Population independently checks nonnull and
canonical/visible value-space uniqueness. Decimal `1.0` and `1.00` cannot slip
through as different key values merely because their strings differ. No bad
sampler is silently retried or replaced during population.

Composite, object-property, multivalued/nonfunctional, mixed datatype/object,
ambiguous-domain and unsupported-type keys remain explicit capability gaps.
Inherited/cross-class key projection and entity merging are not generalized here.

## Supported reference subset and orientation

`scalar_references` recognizes compatible named object roles with single named
domain/range endpoints. A compatible inverse pair has exactly one inverse partner
each, with domains/ranges reversed. One-to-one semantics follow from both
directions being functional, or one direction being both functional and
inverse-functional. A standalone functional + inverse-functional object property
is also supported. Source assertions stay asserted; supported local implications
are described in projection metadata rather than invented RDF assertions.

One physical FK represents the relation. Prefer the direction with a directly
stated existence requirement; tie-break by original property IRI. Labels and
example names never decide direction. The inverse remains available in the raw
OWL evidence and structured policy, rather than becoming a second cyclic FK.
Previously supported one-functional-direction inverse pairs retain their mapping.

The recognized local object restrictions are scalar unqualified cardinalities
0/1 where compatible with the policy, and existential/universal targets identical
to the declared range. Exact/minimum 1 supplies participation evidence. Cardinality
zero that forbids the chosen relation, values above one, qualified/narrowed/scoped
restrictions, fixed-individual targets and complex inverse networks remain blocked.
Self-reference and general dependency cycles are still unsupported.

Each supported FK carries a `reference_cardinality` source fact. This is an
occurrence constraint; it is **not** uniqueness of the shared parent-ID sampler.
Known structure stays deterministic and the LLM still chooses unknown domain laws.

## Population and validation

- A one-to-one driver selects one distinct parent per child. Explicit repeated-
  child settings conflict with the source rule and are rejected.
- If the constrained FK is an additional parent, a seeded injective permutation
  chooses references in bounded memory. Chunk size/order does not alter results.
- Parent counts may exceed child counts when parent participation is optional.
  Both mandatory ends require equal realized counts and complete coverage.
- Count checks use realized membership totals, preserving existing count-rule
  behavior when an unused default row target differs from the generated count.
- Independent materialization checks reject reused parents and unmet coverage.
  Scenario overrides and full-contract callers cannot bypass source obligations.
- Ground truth retains relation evidence and reports declared one-to-one
  cardinality separately from measured cardinality, literal matching and lineage.
  Unique business-key generation alone creates no new cross-table join labels.

## Retail FINAL result

The original file has **140 assertions**, preserved with zero loss and unchanged
SHA256 `97fae99f6d9a54d92c7dae6b5d5b8203e2746505253fd5a3f09b6d18b142f2b1`.
It now produces four tables and three FKs:

```text
Supplier <- Product <- ProductSpecification
                    <- InventoryRecord
```

ProductSpecification.describesProduct is the physical one-to-one reference to
Product. `hasSpecification` remains its inverse evidence/metadata. The three
scalar data keys are recognized and retain separate generation-policy provenance.
No artificial reciprocal-FK cycle remains.

The saved **offline mechanical** smoke run generated 32 rows: 4 suppliers,
8 products, 8 specifications and 12 inventory records. Keys and one-to-one
references passed independent CSV checks. These laws are explicitly authored
fixtures, not fresh Qwen/assistant output or empirical realism evidence.

## Tests and artifacts

Final suite: **843 passed in 171.26 seconds**, no failures/errors/skips. This
includes the 817 prior tests and 26 new projection/guardrail cases. A former
unsupported inverse-functional test now uses a still-unsupported symmetric
property, because the original simple inverse-functional pattern is intentionally
supported and has new positive/negative tests.

`tests/test_scalar_owl_projections.py` covers unrelated class/role names, scalar
keys, malformed/composite/object/nonfunctional keys, optional/full coverage,
driver and additional references, multiple seeds/chunks, serialization/header
changes, source-conflicting memberships, contradictory generators, numeric
value-space collisions, realized counts and the byte-identical retail ontology.
No new dependency, SHACL, model tuning, inference/API call or HPC job was used.

Open `contract_runs/scalar_owl_generalization_20261120/INDEX.html` for schema,
contracts, source evidence, key/cardinality checks and CSV previews from nine small
mechanical populations. Exact test evidence is in `tests/regression_verified.xml`
and `tests/saved_cases.xml` there. `verification.json` records source hashes.

The original retail experiment's blocked preflight remains preserved as historical
diagnosis. Its two actual model arms have not run. PRAGYA reconnection and the
separate conservative prompt-budget issue remain pending; no model outcomes are
substituted with the offline smoke run. Full OWL reasoning, wider key/topology
semantics and benchmark-wide certification remain outside this extension.
