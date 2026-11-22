# Contract and planner changes from this discussion

Updated: 22 November 2026. This document describes implemented changes and their
current limits, so that an example ontology can be designed to exercise them.
It does not include the separate proposed research/evaluation strategy.

## Current global semantic interface: version 4

The global model response now includes typed `decisions`, `correspondences`,
`representations` and `column_reviews`, alongside resources, assignments and
relationships. Decision types reuse the table semantic interface in
`contracts/semantic_models.py`: independent, conditional, mapping, temporal,
formula, aggregate, inherited and unsupported-capability intentions. Occurrence
views include case, mapping and registered physical-unit conversion.

Every nonstructural column requires an explicit reviewed disposition. A derived
decision removes its provisional resource assignment before vocabulary preparation
and group construction. A resource sampler and a formula cannot both own a column.
Review coverage is validated independently of resource coverage. Reviewed global
decisions are compiled through the existing semantic compiler and dataset DAG;
complete v4 plans need no additional per-table inference. Failed accepted global
decisions produce a review request rather than being silently rewritten by a
table-level model response. Review completeness remains a model claim, not proof
that every possible domain relation was discovered.

PK/FK references remain schema-owned. The model can propose canonical equality
for shared entities, controlled equality support for independent populations,
case/mapping/unit views and executable value dependencies. `relationship_inventory.json`
exposes these axes; formulas and aggregates are not automatically treated as
invertible joins or certified positives. Existing ground-truth certification limits
remain in force. Numeric shared quantities declare a canonical resource field unit;
each occurrence can render a different compatible unit.

Aggregates accept a validated forward FK `group_path` from the source row to the
output entity. Optional `aggregate_filter` compares a source-row field with an
output-row field under an explicit operator. Path columns, filter fields and the
target key are scheduled as dependencies. Decimal accumulators and grouped
verification remain disk-backed; a multi-hop path does not create an invented FK.
Ambiguous period scope must be declared unresolved by the model.

`field_intents` distinguishes categorical, composition, identifier, free_text,
numeric, temporal and boolean fields. Categorical seeds remain categorical values.
Generic `compose_tokens` and `formatted_identifier` methods consume model-provided
parameters. An explicit composition intent may derive component lists from a
consistent token layout; identifier intent may derive a common prefix, numeric
width and suffix. Ambiguous layouts require clarification. Closed-domain expansion
requires a suitable declared generator; numeric/temporal parameters are never
invented from labels. Legacy unrestricted hash expansion remains compatible with
older contracts, and is not the default for v4 typed vocabulary fields.

The production shared prompt now describes structural patterns without retail,
account-name or postal-code prescriptions. Explicit user overlap targets remain
scenario inputs and must not be credited as model-discovered targets. Unknown
meaning, unsupported global capabilities and ambiguous alignment produce a human
review record, independently of the optional assurance module.

Compatibility: explicitly supplied v1–v3 plans and scripted offline fixtures remain
readable. New live model responses use v4. Attribute format remains 0.2; semantic
compiler 14, prompt 21, validator 17, group compiler 5, vocabulary preparation 3.
New offline fixtures exercise the combined path and table-name/order changes;
they are not evidence of a new successful live retail inference or scale benchmark.

The latest model interface is described in
[Semantic vocabulary planning](SEMANTIC_VOCABULARY_PLANNING.md): Qwen describes
closed/open domains, estimated sizes, examples, generators and dependencies;
the planner chooses reuse/expansion and constructs execution bindings. The
executable resource forms below remain the runtime representation and compatibility API.

Version-3/4 assignments declare one limiting anchor per local coherent group.
Controlled overlap is expressed once on the anchor, while dependent tuple fields
follow the same selected records. Competing equality, dependency and overlap
requirements must be jointly feasible or reported for resolution.

## 1. What changed

The pipeline now separates four decisions:

1. **Reusable resource:** which vocabulary, compatible records, or composition
   algorithm can serve several columns?
2. **Assignment:** how does each entity population sample that resource?
3. **Relationship:** are columns independent, partially overlapping, or
   occurrences of the same key-owned canonical attribute?
4. **Execution:** which columns must be generated together, and which operations
   depend on other operations across the whole dataset?

The model proposes semantic resources, dependencies and relationships. The
planner validates and compiles these declarations into executable operations.
The generator executes the resulting laws; it does not discover relationships
from column names or observed Jaccard similarity.

| Interface/component | Current version or behaviour |
| --- | --- |
| Attribute contract format | `0.2`, unchanged |
| Schema-level `SharedPlan` | `3` by default; versions `1` and `2` remain accepted |
| Semantic compiler | `13` |
| Prompt | `14` |
| Validator | `15` |
| Generation-group compiler | `3` |
| Shared-mode execution engine | `column_group_dag` |

These changes apply to **shared mode**. Existing compact/full/semantic modes
retain their compatibility paths. The earlier shared implementation generated
tables first and kept a source-value lookup; the current shared engine replaces
that with dataset-wide generation groups. Old saved runs are not rewritten.

## 2. Existing contracts and the new dataset-level layer

An attribute contract still describes one canonical attribute law. Its existing
fields include:

| Fields | Meaning |
| --- | --- |
| `id`, `version`, `identity` | Immutable identity/version; identity contains `owner_iri`, `property_iri`, and `context`. |
| `dtype`, `category`, `evidence` | Physical type, semantic category and origin of the definition. |
| `method`, `output_field` | Versioned generator and selected output. |
| `parameters`, `constraints` | Values with evidence; each entry is `{value, evidence}`. |
| `generation` | Distribution, parameter bindings, conditioning, pattern, nulls, duplicates, cardinality, dependencies and domain rationale. |
| `joint_group`, `reproducibility` | Joint-generation metadata and reproducibility convention. |
| `canonical_unit`, `allowed_variations`, `variation_scope` | Underlying physical unit and permitted presentations. |

These are baseline fields, **not all newly added in this discussion**.
`canonical_unit` means a physical measurement unit, such as kilograms. It is not
the shared vocabulary or entity identity; categorical labels normally have no
physical unit. Postal codes should generally be strings to preserve leading zeros.

Bindings still connect actual columns to contracts and retain entity paths,
ownership, roles and occurrence representations. Existing explicit dependencies
cover formula, lookup, conditional, joint, temporal, aggregate and representation
operations. Structural inheritance remains compiler-owned.

The new shared layer adds reusable vocabularies to the registry and retains
`planning.shared_plan` and `planning.generation_groups` in table proposals.
Cross-table behaviour must therefore be read from the **whole accepted plan**:
contracts, bindings, shared declarations, resources and compiled groups. A single
attribute contract JSON is not the entire relational specification.

Reusing a contract means reusing a law. Reusing a vocabulary means reusing a
domain of values. Neither alone means that two entities receive equal values.

## 3. Schema-level `SharedPlan`

The top-level fields are:

```json
{
  "version": "2",
  "resources": [],
  "assignments": [],
  "relationships": [],
  "assumptions": [],
  "unresolved": []
}
```

Targets and relationship endpoints use the exact `Table.column` handles supplied
in the normalized schema. Ontology labels do not necessarily become those exact
table/column names, so inspect the input bundle before supplying a plan manually.

### 3.1 Reusable vocabulary resources

`Vocabulary` has the following fields:

| Field | Meaning/default |
| --- | --- |
| `id`, `version` | Immutable resource reference. |
| `fields` | Map of output field names to physical types. |
| `evidence` | `{origin, source, rationale}`. |
| `kind` | Explicit `records`, `composition`, or `generator` in new model requests; legacy decoding defaults to records. |
| `records` | Typed compatible tuples; default `[]`. |
| `components` | Named seed lists for composition; default `{}`. |
| `template` | Plain component template; default `null`. |
| `suffix_capacity` | Optional synthetic label expansion; default `1`. |
| `dependencies` | Output field to determinant-field list; default `{}`. |
| `generator` | Optional accepted-method recipe: capacity, seed, materialization choice and dependency-ordered steps. |

Generator-backed resources let the planner construct vocabulary without model
enumerations. Virtual banks generate only requested indices; bounded banks can
be built once and reused. See the [generator-backed resource guide](GENERATOR_BACKED_VOCABULARIES.md)
for the executable recipe fields and dependency rules. New model schemas require
the kind-specific content; field names and rationale alone are not executable.

**Record resources** preserve related fields by sampling one whole record.
For example, a car resource can declare:

```json
{
  "id": "vehicle_catalog",
  "version": "1",
  "fields": {"model_code": "string", "make": "string"},
  "evidence": {
    "origin": "llm_proposed",
    "source": "illustrative-synthetic-plan",
    "rationale": "Synthetic examples, not a factual vehicle catalog"
  },
  "kind": "records",
  "records": [
    {"model_code": "A1", "make": "Maker A"},
    {"model_code": "A2", "make": "Maker A"},
    {"model_code": "B1", "make": "Maker B"}
  ],
  "dependencies": {"make": ["model_code"]}
}
```

The dependency direction means `model_code -> make`. The resource is checked for
violations. A display model name need not be globally unique; choose a determinant
that actually identifies the model in the intended scenario.

Geography uses the same mechanism: explicit compatible records can associate
postal code, locality ID, locality label and country. Do not assume that every
city has one postal code or that a city name uniquely identifies a city.
Only declare functional dependencies that the scenario can support.

**Composition resources** generate open-ended-looking labels from small seed
components without materializing every combination:

```json
{
  "id": "person_labels",
  "version": "1",
  "fields": {"name": "string"},
  "evidence": {
    "origin": "llm_proposed",
    "source": "illustrative-synthetic-plan",
    "rationale": "Synthetic person labels, not actual people"
  },
  "kind": "composition",
  "components": {
    "given": ["Mira", "Nora", "Lena"],
    "family": ["Stone", "Vale", "Reed"]
  },
  "template": "{given} {family}",
  "suffix_capacity": 1000
}
```

Current composition supports one string output. Each component appears exactly
once as a plain placeholder. The example has at most `3 * 3 * 1000 = 9000`
combinations including synthetic suffix expansion; formatted collisions can
reduce distinct capacity. This is not an infinite or empirically realistic name
generator, and names are not automatically unique.

Resources are registered once by ID/version and referenced thereafter. The
default policy allows up to 20 resources and 1000 resource items. There is no
automatic external vocabulary download. Model-generated seed tuples remain
synthetic hypotheses unless supported by supplied evidence; a source-backed
resource needs an exact supplied enumeration or a trusted registered resource.

### 3.2 Resource assignments

`ResourceAssignment` fields are:

| Field | Meaning/default |
| --- | --- |
| `target` | Exact `Table.column` handle. |
| `resource_id`, `resource_version`, `field` | Selected resource output. |
| `rationale` | Why the assignment fits. |
| `group` | Local tuple-selection group; default `default`. |
| `weights` | Record weights; empty means uniform. |
| `null_rate` | Default `0`. |
| `unique` | Default `false`. |

Assignments in the same **table and group** select the same resource record.
For example, assigning both `Vehicles.model_code` and `Vehicles.make` to
`vehicle_catalog@1` with `group="vehicle"` preserves the model/make relation.
Those assignments must agree on resource/version and weights.

Different tables or local selection groups can sample the same vocabulary
independently and with different weights. PKs, FKs and inherited values cannot
be overridden with resource assignments, although existing PK/FK columns can
serve as alignment keys for other outputs.

Compiled resource-backed attribute laws use versioned `sample_resource_<type>`
methods and resource ID/version/field/group/weights parameters. The registry and
generator catalog now expose these resource interfaces. The compiled generation
group supplies the joint sampling namespace used during grouped execution.

### 3.3 Explicit column relationships

`ColumnRelationship` contains:

| Fields | Meaning/default |
| --- | --- |
| `id`, `kind`, `source`, `target`, `rationale` | Relationship identity, endpoints and interpretation. |
| `evidence` | Defaults to model-proposed relationship evidence. |
| `source_key`, `target_key` | Alignment keys for `keyed_reuse`; default `null`. |
| `key_coverage` | `overlap`, `target_subset`, or `same_keys`; default depends on plan version. |
| `metric` | For overlap: `jaccard` by default, `source_containment`, or `target_containment`. |
| `target_overlap`, `tolerance` | Overlap target and allowed absolute deviation; both default `0`. |
| `source_distinct`, `target_distinct` | Required positive support sizes for controlled overlap. |
| `rendering` | Optional presentation of the target canonical value. |

Only two shared relationship kinds currently exist: `value_overlap` and
`keyed_reuse`. `key_coverage` belongs only to the latter.

**Independent populations with controlled overlap.** Hospital and restaurant
postal-code columns can use the same resource but remain independent populations:

```json
{
  "id": "area_overlap",
  "kind": "value_overlap",
  "source": "Hospitals.postal_code",
  "target": "Restaurants.postal_code",
  "rationale": "Different populations with a controlled common service area",
  "source_distinct": 4,
  "target_distinct": 6,
  "metric": "jaccard",
  "target_overlap": 0.25,
  "tolerance": 0
}
```

If the distinct support sizes are `S=4`, `T=6`, and intersection `I=2`, then
Jaccard is `I/(S+T-I) = 2/8 = 0.25`. Source containment is `I/S`; target
containment is `I/T`. This does not mean 25% of rows join. An ordinary area join
still compares postal-code values and can produce many-to-many row matches.

The planner chooses a feasible integer intersection, prepares shared/exclusive
supports, and ensures every selected support value appears. Remaining assignments
sample within that support using the configured weights. Related fields follow
the same record. This is **coverage-constrained sampling**, not IID sampling with
unchanged unconditional record frequencies.

Current requirements: the endpoints use the same finite record resource or bounded
materialized generator resource and
field; that field has one distinct value per resource record; affected selection
groups have zero null rates; rows and positive-weight support are sufficient.
There is one overlap rule per selection group, not a general multiway overlap
solver. Infeasible targets fail rather than silently changing row counts.
Overlap is checked on nonnull **canonical distinct values**; visible joins are
measured separately after rendering.

**Same key-owned attribute with different presentations.** Account-name
occurrences can instead declare:

```json
{
  "id": "account_name_alignment",
  "kind": "keyed_reuse",
  "source": "Accounts.name",
  "target": "Transactions.account_name",
  "source_key": "Accounts.account_number",
  "target_key": "Transactions.account_number",
  "key_coverage": "target_subset",
  "rationale": "The same account-owned name in another occurrence",
  "rendering": {"kind": "case", "case": "lower", "scope": "column"}
}
```

The group needs at least one compatible resource assignment for its value law.
Equal logical account keys receive equal canonical names. Repeated keys keep
their name; different account keys can still happen to have the same name.
The target name must be an assignable occurrence, not a structurally inherited
column that the shared plan attempts to override.

`SharedPlan` version `2` defaults to `key_coverage="overlap"`: matching keys
agree, but either population may also contain unmatched keys. Explicit
`target_subset` requires every target key in the source; `same_keys` requires
equal key sets. Version `1` retains its historical implicit `target_subset`.
Scalar alignment keys are supported; composite keys are not yet supported here.

### 3.4 Per-occurrence semantic presentations

`SharedRendering` supports `kind` = `identity`, `mapping`, or `case`;
`mapping` defaults to `{}`, `case` to `upper`, `include_identity` to `false`, and
`scope` to `column`. Case choices are `upper`, `lower`, and `title`.
Row scope permits deterministic per-row presentation choices where configured.

Finite mappings must cover the generated canonical values. Mapping a few first
names is not a complete mapping for arbitrary composed full names. Case rendering
uses the registered `render_case@1` method. Existing accepted transformation
methods remain available through the broader contract interface.

Every rendering consumes the **group's canonical field**. If A is uppercase,
B lowercase, and C mapped, C does not transform B's already transformed string.
These are declared transformations, not arbitrary fuzzy semantic equivalence.
Sharing a vocabulary alone does not create a declared positive join, and equal
names alone do not prove that rows represent the same entity.

### 3.5 Strong and weaker correlations

Functional dependencies such as `model_code -> make` are explicit and checked.
For weaker finite categorical associations, a resource may contain several
allowed pairs with joint record weights; same-record sampling preserves that
joint law without claiming one field uniquely determines the other.

The implementation does not provide a generic numeric correlation target such
as Pearson `0.6`, nor guarantee exact realized frequencies for weighted samples.
Continuous/conditional behaviour still needs an available accepted method or
must remain unresolved. The model must not label a weaker association as a
functional dependency merely to fit the resource mechanism.

## 4. Prompt and responsibility changes

The shared prompt now requests one whole-schema plan before remaining table laws.
It supplies schema/evidence, known resource interfaces, policy and available
row-count hints. Its instructions require the model to:

- Identify reusable concepts, compatible tuples and determinant dependencies.
- Return each resource once and assign fields using supplied attribute handles.
- Preserve explicit constraints, structural PK/FK ownership and inherited paths.
- Distinguish controlled value overlap from key-aligned canonical equivalence.
- Propose overlap metrics/counts/targets/tolerances and justify assumptions.
- Declare alignment keys and any per-occurrence rendering explicitly.
- Use version-2 key-population semantics unless stricter coverage is intended.
- Mark model-created resources and relationships as `llm_proposed`.
- Avoid inventing factual geography or inferring identity from equal labels,
  local IDs, common resources, or coincidental overlap.
- Leave essential unsupported meaning in `unresolved`; omit unrelated numeric
  and temporal laws that need ordinary semantic planning.

The model has freedom to propose resources, seeds, weights, dependencies,
relationships and presentations within the typed protocol and supplied policy.
It does not get freedom to overwrite explicit schema facts or execute arbitrary
unaccepted methods. The planner checks feasibility and compatibility; it does
not replace missing semantic decisions with domain-specific name heuristics.

After the shared stage, only uncovered attribute laws require table-level model
requests. A table entirely covered by the shared plan needs no additional table
inference. A supplied reviewed plan is identified as supplied input rather than
reported as live model discovery.

## 5. Planner and generation flow

1. **Accept/obtain the shared plan.** Validate handles, types, evidence,
   resources, assignments, relationships and policy; register immutable resources.
2. **Normalize generation groups.** Fields in each local tuple-selection group
   form one record operation. `keyed_reuse` edges merge equivalent occurrences,
   including chains, stars and symmetric declarations. Compatible seed laws can
   merge; incompatible resources, fields, weights, keys or renderings fail.
3. **Compile remaining attribute laws.** Reuse compatible contracts and retain
   ordinary methods, formulas, inheritance and aggregates.
4. **Compile the dataset-wide operation DAG.** Nodes include resource/equivalence
   groups, independent columns, FK/inherited operations, formulas, accepted
   joint/method operations, aggregates and overlap-support preparation. Edges
   connect actual input producers to their consumers. Multiple writers fail.
5. **Resolve counts and membership coordinates.** Row-count dependencies have
   their own resolution rules. Value generation follows the operation DAG.
6. **Execute ready operations in topological order.** Operations can revisit
   unfinished tables. A group writes its member columns in bounded batches across
   their tables. It does not wait for one entire source table to finish.
7. **Render and verify outputs.** Run materialized consistency/join checks and
   publish the completed population with its snapshots and manifest.

For three aligned name occurrences, the operation is conceptually:

```text
Accounts.account_number   Transactions.account_number   Statements.account_number
              \                        |                        /
               +---- canonical name generation group --------+
                                  |
                    +-------------+--------------+
                    |             |              |
              Accounts.name  Transactions.name  Statements.name
                 identity       lowercase         uppercase
```

`source` and `target` in `keyed_reuse` are protocol endpoint names, not a
requirement to generate/copy source values before target values. Equivalent
output columns are not inputs to their own group; their logical keys are.

Per batch the runtime deduplicates available logical keys, generates one record
per key and distributes its fields. Later occurrences regenerate the same
record from seed, group namespace, resource version and logical key. There is no
population-sized canonical source lookup or `shared_key_values` table.
Temporary group state is bounded by batch size and group width.

Execution is currently serial across operations: joint generation is coordinated
generation, not parallel threads or a promise to hold every member row at once.
Disk-backed output staging, key indexes, validation state and the private
`canonical.sqlite3` output artifact still exist. This change removes the extra
copy-only lookup store, not all storage.

Different entity roles in one table may belong to one semantic group while
using different keys, such as payer and payee. Only fields of the same local
tuple selection must use the same local key coordinate.

### Cycles and ordering

- Equivalent-value cycles collapse into one atomic generator; they are not
  circular reads.
- Controlled-overlap populations remain separate generators connected to support
  preparation; overlap does not mean equivalent entities.
- A real circular dependency between different generators is rejected. Grouping
  does not make every possible dependency graph acyclic.
- Mutually referencing tables can execute when their column graph is acyclic:
  independent PKs can be generated before the FKs. All PK indexes are built before
  final FK checks.
- Circular parent-relative row-count laws remain unsupported and fail.
- Formulas and aggregates wait for their actual input columns and keys, even
  when those columns belong to tables whose other columns are unfinished.

`table_order` and `membership_order` are compatibility/assembly views.
`execution_units` and `dependency_edges` describe actual value-generation order.
Outputs listed inside one unit are jointly produced, not a serial column chain.

## 6. Artifacts and checks added/extended

| Artifact | What to inspect |
| --- | --- |
| `shared_plan.json` | Accepted resources, assignments and relationships. |
| `shared_plan_provenance.json` and request/response files | Supplied/model/cache origin and provider metadata. |
| `resource_catalog.json`, `generator_catalog.json`, `registry.json` | Available resource interfaces, accepted versions and contents. |
| Table proposals/contracts | Resource-backed laws, bindings, shared plan and normalized group metadata. |
| `generation_groups.json` | Group members, canonical fields, logical keys, resources, relationships and batch-only retention. |
| `generation_plan.json`, `generation_plan_validation.json` | Finalized dataset DAG and compilation disposition. |
| `population/plan.json` | Execution units, dependency edges, groups and grouped column ordering. |
| `population/manifest.json` | Engine, completed units, resource versions, peak temporary entities and `canonical_lookup_copies=0`. |
| `population/private/shared_checks.json` | Materialized tuple/dependency consistency, keyed canonical equality, optional key coverage and realized overlap checks. |
| Ground-truth and join-observation artifacts | Declared analytical joins and visible-predicate measurements. |

Explicit relationships emit analytical join declarations. Structural PK/FK and
inheritance declarations retain their existing handling. Common vocabularies or
coincidental equal values do not automatically produce a positive declaration.

Keyed relationships also report intended, recovered, missed and extra row
matches. Nonunique labels can produce extra visible matches, even when canonical
key alignment is correct. Supported visible measurements include equality and
declared mappings/case normalization; arbitrary custom fuzzy inverses are not
automatically measurable. These checks do not establish factual realism.

## 7. Suggested example to exercise these changes

Build one small scenario with the following independent parts. The names here
are illustrative; use the handles actually produced by your ontology conversion.

| Part | Declarations | Expected behaviour |
| --- | --- | --- |
| Hospital/restaurant areas | Shared eight-record location resource; each table assigns postal code, locality and country in one local group. Declare postal-code support sizes 4/6 and Jaccard 0.25. | Two shared postal codes, eight in the union; coherent location tuples; area equality join exists without asserting equal entities. |
| Account names in three tables | One compositional name resource; three explicitly aligned account-key occurrences; identity/lower/upper presentations. | One equivalent-value generator; equal keys have equal canonical names; each visible column follows its own rendering. |
| Vehicle attributes | Shared model/make records with `make: [model_code]`. | No model/make combinations outside the resource; declared functional dependency holds. |
| Weaker categorical association | Several allowed category pairs with nonuniform joint record weights, sampled as one tuple. | Allowed pairs remain valid; frequencies fluctuate rather than being guaranteed exactly. |
| Cross-table derived value | One formula/aggregate whose inputs come from another table, with other columns still pending. | Schedule follows input columns rather than completing tables in a fixed order. |

For the first part, 12 hospital rows and 18 restaurant rows are sufficient for
supports 4 and 6. Give the shared postal-code field eight unique string values.
Other tuple fields may repeat. Geographic dependencies must be properties of
your explicit synthetic fixture, not assumptions about every real postal system.

For the three-table account part, use real alignment semantics: a common account
number or FK, not coincidentally equal local row IDs. Include repeated keys and
different row orders. If you want partial populations, use version 2's default
coverage; if all transactions must reference the account table, retain the
structural FK and optionally request `target_subset` explicitly.

Give resource assignments different local group names when they must sample
independently. An inherited name already handled through an explicit entity path
should remain structural; use independently owned occurrence columns to test the
new shared relationship mechanism itself.

Useful negative variants are an inconsistent resource dependency, conflicting
equivalence seed weights, a partial finite rendering map, an infeasible overlap
percentage, missing keys under strict coverage, and a true generator cycle.
These should fail rather than produce apparently successful populations.

## 8. Entry points and implementation references

Run a new shared-mode experiment from the repository root:

```bash
python scripts/run_pipeline.py --ontology example.ttl --mode shared --row-counts row_counts.json --seed 42 --chunk-size 64 --out contract_runs/new_shared_example
```

Add `--shared-plan shared_plan.json` to supply a reviewed schema-level plan.
Without that file, configure the normal model/provider settings for your setup.
Uncovered laws can still require inference even when a shared plan is supplied.

For a normalized input bundle, planning-only execution supports:

```bash
python scripts/plan_contracts.py --bundle input.json --shared-plan shared_plan.json --out contract_runs/new_shared_plan
```

The supplied plan infers shared mode; if it covers all missing laws, no provider
is needed. The ontology experiment runner also accepts `--planning-mode shared`.
Use fresh output/registry directories: accepted definitions are immutable and old
source-copy namespaces are not silently migrated.

| Source | Responsibility |
| --- | --- |
| [shared_models.py](../contracts/shared_models.py) | Shared plan/resource/assignment/relationship dataclasses. |
| [shared_planning.py](../contracts/shared_planning.py) | Whole-schema prompt, shared validation and lowering. |
| [vocabularies.py](../contracts/vocabularies.py) | Resource validation, capacities and deterministic generation. |
| [generation_groups.py](../contracts/generation_groups.py) | Group normalization and whole-dataset operation DAG. |
| [planner.py](../contracts/planner.py) | Shared-first planning, remaining laws and final dataset compilation. |
| [population_plan.py](../contracts/population_plan.py) | Population plan construction and shared-engine dispatch. |
| [grouped_population.py](../contracts/grouped_population.py) | Dataset DAG execution and bounded group batches. |
| [shared_runtime.py](../contracts/shared_runtime.py) | Shared support logic and materialized shared checks. |
| [join_observations.py](../contracts/join_observations.py) | Visible join measurements and key-alignment observations. |
| [test_generation_groups.py](../tests/test_generation_groups.py) | Group chains/cycles, cross-table ordering, roles and storage regressions. |
| [test_shared_resources.py](../tests/test_shared_resources.py) | Resource, overlap, rendering and key-coverage regressions. |

Further implementation detail: [column/group planner](COLUMN_GROUP_PLANNER.md)
and [shared-resource protocol](SHARED_RESOURCES_AND_RELATIONSHIPS.md).

## 9. Implementation evidence and remaining limits

Recorded during implementation: 165 related regression checks passed; after the
version-2 coverage refinement, 33 final group/resource checks passed. These are
focused programmatic fixtures, not a current full-suite claim or a live model
trial. No small/scalable ontology experiment was run for the latest DAG changes.

The saved examples in
`contract_runs/shared_resources_example_20261121/` demonstrate the earlier shared
implementation and retain their original provenance. They were not regenerated
under the final DAG engine. The offline example source is available at
[shared_resources_offline.py](../examples/contracts/shared_resources_offline.py)
for a fresh run; it is an assistant-authored fixture, not live inference.

Current limits include scalar alignment keys, finite-resource overlap with one
overlap rule per selection group, bounded seed composition, explicitly supported
renderings, no general numeric correlation solver, and rejection of true
generator/count cycles. The system does not enumerate every conceivable join
between every column pair, infer every real-world dependency, or provide
arbitrary semantic equivalence automatically.
