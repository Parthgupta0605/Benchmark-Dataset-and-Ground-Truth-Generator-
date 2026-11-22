# Semantic vocabulary contracts and planner preparation

The model describes fields, suitable generators, dependencies and relationships.
The planner prepares reusable vocabularies, groups equivalent columns, and orders
the dataset's generation operations. The model does not author internal method
output mappings, execution steps, materialization choices or slot capacities.

SharedPlan version 4 is the current live model interface. Attribute contracts remain
0.2. Compiler 14, prompt 21, validator 17; generation-group compiler 5.
Previously executable records/composition/generator plans remain readable.

Version 4 requires `field_intents` on every semantic resource field and explicit
`column_reviews` for every nonstructural column. Global `decisions` reuse the
semantic compiler's typed formulas, conditional laws and aggregates. A decision
replaces a provisional assignment before resources/groups are compiled.
`representations` declares per-occurrence case, mapping and unit views; numeric
resources declare canonical `units`. Resource coverage cannot stand in for this
semantic review. See the current v4 section in
[contract/planner changes](CONTRACT_PLANNER_CHAT_CHANGES.md) for the full interface.

## Vocabulary declaration

```json
{
  "id": "display_labels",
  "version": "1",
  "kind": "semantic",
  "fields": {"label": "string"},
  "field_intents": {"label": "composition"},
  "evidence": {
    "origin": "llm_proposed",
    "source": "model proposal",
    "rationale": "Reusable artificial display labels"
  },
  "domain": "open",
  "estimated_size": 1000000,
  "examples_complete": false,
  "examples": [{"label": "Mira Stone"}, {"label": "Nora Vale"}],
  "generators": {},
  "dependencies": {}
}
```

This is a format illustration, not a live model output or an executed example.

| Field | Meaning |
| --- | --- |
| `domain` | `closed`: preserve the valid category domain; `open`: a suitable generation strategy may expand it. |
| `field_intents` | Intended value kind per field; prevents categorical/structured fields silently receiving unrestricted text expansion. |
| `units` | Canonical physical unit per numeric shared field, when applicable. |
| `estimated_size` | Model estimate of domain cardinality, not a row count or uniqueness requirement. |
| `examples` | Small compatible tuples of representative field values. |
| `examples_complete` | Whether the list exhausts this vocabulary, rather than showing examples. |
| `generators` | Field to suggested method ID/version and parameters; executable bindings belong to the planner. |
| `dependencies` | Dependent field to determinant field list. Omission or `[]` means no declared dependency. |
| `assignments[].group` | Table-local coherent tuple; all members use one resource/version/weight law. |

For version-3/4 plans, each table-local group declares exactly one `anchor`:
the group's limiting/determining field. The model must justify determinants in
context; display labels do not establish universal functional dependencies.
The entire compatible resource tuple is sampled as one record, so declared
dependent values remain coherent.

A local group is not an entire table. If a keyed-reuse endpoint uses a different
resource from the other fields in that table, put it in a separate local group.
`keyed_reuse` joins only its declared attribute endpoints; unrelated row fields
remain in their own resource groups. All keyed-reuse endpoints still use the
same canonical resource/field/weight law. Keep the source-side entity key and
dependent attribute together when they are part of the same resource; split
away unrelated target-tuple fields, not the equivalence endpoints from one another.

Each proposed semantic resource needs a nonempty evidence rationale. Each
version-3/4 group assignment also needs a nonempty rationale.

A generator suggestion looks like
`"code": {"method_id": "sample_integer", "parameters": {"min": 1, "max": 1000}}`.
The planner finds a matching method output by field name or unambiguous type. It
binds a single unambiguous conditional input from the declared determinants.
Multiple input roles can be named explicitly through `inputs`. Accepted joint
methods can be suggested on their named output fields; the planner runs one joint
step for compatible suggestions. The advertised catalog excludes resource samplers
and methods requiring an unsupported external-resource resolver.

## Preparation decisions

1. Read required support from source uniqueness, assignment policies and overlap
   targets. Use population hints to estimate useful vocabulary slots. Equivalent
   groups and their local tuple fields share one resource preparation.
2. Reuse sufficient supplied values. A closed domain with a partial example list
   may use that known subset when it satisfies the requested support; the decision
   explicitly records `supplied_subset`, never claims full domain coverage.
3. Expand when examples are insufficient using the declared field intent and
   accepted methods. V4 composition can derive components from a consistent token
   layout; identifier intent can derive an unambiguous prefix/numeric-width/suffix
   pattern. Categorical seeds remain categorical values; numeric and temporal
   expansion needs explicit parameters. No column-name classifier chooses a domain.
   Legacy untyped open strings retain their artificial-suffix fallback.
4. Generate large vocabularies virtually by index in bounded batches. Exact finite
   overlap, weighted banks and joint methods with internal functional dependencies
   use bounded materialized banks under the resource budget.

A complete supplied list that cannot satisfy uniqueness or overlap fails with a
capacity diagnostic. A closed domain is expanded only through an explicitly
suggested domain-preserving generator. Unknown methods and ambiguous bindings
require resolution. Generated values are synthetic, not verified names or geography.

## Dependencies and generation order

The existing dataset-wide scheduler remains the execution path:

1. Collect model-declared equivalences and dependencies plus structural PK/FK
   dependencies from the schema.
2. Merge equivalent occurrences and compatible tuple fields into atomic groups.
   Omitted/default assignment groups are scoped to their resource automatically;
   separate vocabularies in one table need no model-authored group IDs. Explicit
   groups can distinguish separate roles sampling the same resource.
3. Build the operation graph over groups and remaining columns across all tables.
4. Topologically sort the graph. Apply member-specific renderings to canonical
   group values, keeping alignment independent of local row order.

The planner may fill omitted equivalence keys using a single unambiguous existing
FK join. It does not establish equivalence merely from similar labels or overlap.
Explicit keys are preserved. Ambiguous joins require clarification. Equivalence
edges disappear inside groups; genuine remaining dependency cycles require a
joint strategy. Within a virtual vocabulary, dependent fields use deterministic
keys derived from their determinant values. Bounded joint banks are checked for
declared functional dependencies before reuse.

The model must distinguish two uses of a common vocabulary:

- **Same attribute, same entity:** for example, an account number or account
  holder name represented on both an account and its statement. Assign the
  columns to a compatible resource field and declare `keyed_reuse`, aligned by
  the account number or the statement's FK to the account. The same entity key
  must receive the same canonical value; optional renderings affect only visible
  presentation.
- **Same value domain, independent entities:** for example, hospital and
  restaurant postal codes. They may sample the same location resource while
  remaining independent. Declare `value_overlap` only when controlled overlap
  is intended. Mark postal code as the anchor in both local groups, and declare
  exactly one overlap on that anchor with explicit source/target distinct
  counts, a positive target when a join is required, metric (such as Jaccard),
  and tolerance. Do not set `key_coverage` on `value_overlap`. The planner
  chooses common and exclusive anchor support before tuple generation; matching
  anchors therefore retain the same dependent city/country record. This permits
  an equality join on area values but does not assert that a hospital and
  restaurant are the same entity.
  Both overlap endpoints must refer to the same resource ID/version/field, in
  separate local groups. For geography, use one shared location resource with
  postal-code-dependent locality/country fields, rather than a customer-only and
  supplier-only vocabulary.

Assigning two columns to the same resource is not a substitute for either
relationship. In particular, if a plan rationale claims same-entity semantic
equivalence, it must also declare the corresponding `keyed_reuse`; otherwise
the columns are populated independently.

Keyed alignment, determinant laws and explicitly required overlap must be jointly
feasible. A conflict is reported for resolution; no requirement is silently dropped.
Keep a group's anchor/dependents together and do not add
separate overlaps for fields functionally determined by that anchor.

The earlier [live retail trial](../contract_runs/retail_shared_v3_qwen_semantic_20261121_v2/RUN_CONCLUSION.md)
exposed a pairwise-binding defect. That run remains unchanged. The planner now
uses [whole-group entity alignment](GROUP_ENTITY_ALIGNMENT.md), preserving FK
paths and a common structural coordinate for the full equivalence group.

## Preserved artifacts

- `shared_intent.json`: the supplied/model declaration, without planner rewrites.
- `vocabulary_preparation.json`: strategy, estimated size, requested support,
  prepared slot count, coverage status and compiled generator steps.
- `shared_plan.json`: executable shared plan, including prepared resources.
- `generation_groups.json` / `generation_plan.json`: equivalent groups and the
  sorted dataset-wide operation graph.
- `materialized_vocabularies.json`: bounded generated banks when used.

Cached declarations retain their semantic intent and are re-prepared before
validation. Generator interfaces and preparation version are part of the cache
fingerprint. Existing immutable resource versions cannot silently change content.

No ontology example or live model trial was run during initial implementation. Its validation used
offline unit/regression fixtures; those checks do not establish model adherence,
empirical realism or scalable throughput.

Validation evidence: 263 targeted regressions passed; the focused rerun after
grouping/catalog updates passed 133 tests; all 19 new preparation cases passed
after the final deterministic field-order change. These were offline checks only.
