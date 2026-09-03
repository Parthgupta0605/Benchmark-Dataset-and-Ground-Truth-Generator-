# LAKEGEN Implementation Plan

Reimplementation of *LAKEGEN: A LLM-based Tabular Corpus Generator for Evaluating
Dataset Discovery in Data Lakes* (Dai et al., AMLC 2023 / arXiv:2507.04687v2).

**Working principle: correctness before scale.** Every phase is validated on a
hand-written toy ontology with known-correct expected output before it is pointed
at FIBO / DrugBank / MIMIC. No LLM calls until the deterministic layers are green.

---

## Status board

| Phase | Description | Status |
|---|---|---|
| 0 | Scaffolding, core data model | done |
| 1 | Ontology → table schemata (§3.1) | done (deterministic layers) |
| 1b | Import resolution, audit, real-ontology validation | done |
| 2 | Dependency graph + generation order (Alg. 1) | not started |
| 3 | LLM table-value generation (§3.2) | not started |
| 4 | Base ground truth (§3.1) | not started |
| 5 | LLM semantic perturbation (§4.1) | not started |
| 6 | Mechanical perturbations + lineage (§4.2, Table 7) | not started |
| 7 | Corpus assembly | not started |
| 8 | Evaluation harness (§5) | not started |
| 9 | Reproduce paper tables | not started |

Update this table as work lands. Keep the "Open decisions" section at the bottom
current — those are the things that will silently change our numbers.

---

## Phase 0 — Scaffolding and core data model

Fix the representation first; everything else hangs off it.

### On-disk corpus layout

```
corpora/<name>/
  tables/<table_name>.csv
  schema.json          per table: columns, semantic type IRI, dtype, PK/FK flags
  lineage.json         derived table -> base table + perturbation chain + column map
  ground_truth.json    list of Match records
  metadata.json        Table 2 statistics
```

### Match record

The object the whole pipeline exists to produce:

```
{table_a, col_a, table_b, col_b, join_type, origin, difficulty}

join_type  in {exact, pkfk, semantic}
origin     in {ontology, derived}    # "original match" vs "derived match", Fig. 2
difficulty in {easy, difficult}      # identical vs differing headers, Table 5
```

### Dependencies

`rdflib`, `networkx`, `pandas`, an LLM client, `valentine` (ships COMA / JL / SF),
Starmie from source.

### LLM call wrapper

Build on day one with disk caching keyed by `sha256(model + prompt + params)`.
Corpora get regenerated dozens of times; the healthcare corpus alone is ~170k cells.

---

## Phase 1 — Ontology → table schemata (§3.1)

1. Parse OWL: `owl:Class` (concepts), `owl:DatatypeProperty` with
   `rdfs:domain`/`rdfs:range` (data properties), `owl:ObjectProperty` with
   domain/range (relationships).
2. Concept → table. Data property → column. **The property IRI is the column's
   semantic data type** — this is the join key in Phase 4.
3. Synthesize an `ID` primary key per table (the paper's `Organization.id`).
4. Object property `lists` from `Organization` → `ListedSecurity` becomes column
   `listedBy` on `ListedSecurity` pointing at `Organization.ID`.
5. Merge rule: concepts with fewer than `min_data_properties` (default 2) get
   folded into a parent, each property becoming a column.

### Validation ladder

| Rung | Ontology | Concepts | Purpose |
|---|---|---|---|
| 1 | `ontologies/toy_paper_fig1.ttl` | 3 | Exact reproduction of Figure 1 |
| 2 | `ontologies/toy_cyclic.ttl` | 3 | Cycle handling for Phase 2 |
| 3 | `ontologies/toy_sparse.ttl` | 5 | Concept-merge rule |
| 4 | FIBO module subset | ~20 | Real-world scale |

### Finalised rules for ontology → schema

| # | Rule | Status |
|---|---|---|
| R1 | Concepts → tables, minus exclusions (deprecated, zero data properties, blank nodes) | done |
| R2 | Data properties → columns; union domains expand, intersection domains do not | done |
| R3 | Object properties → FK; functional on domain, non-functional on range via inverse | done |
| R4 | Sparse concepts inline only along a functional property into exactly one host | done |
| R5 | Cycles detected and reported at schema time; resolved in Phase 2 | detection done |
| R6 | Subclass → PK/FK: child PK doubles as FK to nearest ancestor table | done |
| R7 | `owl:imports` resolved from a local catalog before parsing | done |
| R8 | Semantic type = the property IRI; synthetic PKs get a per-concept unique type | done |
| R9 | Enforced vs asserted joins | deferred to Phase 4 |
| R10 | Determinism: same ontology + config → identical schema | tested |
| R11 | Curation allowlist for real ontologies | not started |
| R12 | Multi-valued data properties flatten to one column (recorded, not silent) | open |

`subclass_strategy` defaults to `class_table`. `leaf_only` and `duplicate` are kept for
comparison. Effect on FIBO FinancialInstruments:

| strategy | tables | refs | subclass refs | avg cols | orphans | cycles | join pairs |
|---|---|---|---|---|---|---|---|
| class_table | 46 | 25 | 16 | 2.54 | 19 | 0 | 16 |
| leaf_only | 125 | 1 | 0 | 2.50 | 123 | 0 | 1080 |
| duplicate | 176 | 26 | 0 | 2.62 | 151 | 1 | 2201 |

`class_table` wins on every axis that matters: a quarter of the tables, orphan rate
down from 86% to 41%, and the candidate join count collapses from 2201 to 16 because
the inheritance-duplication noise is gone. The 16 subclass references are *enforced*
joins — generation order flows parent → child, so overlap holds by construction.

### Sanity check tiers

1. **Structural** (asserted) — one PK per table; FKs resolve to a real parent PK;
   references and FK columns in bijection; unique column names; no self-references;
   every concept placed once or explicitly dropped.
2. **Provenance** (asserted) — every column traces to a declared property IRI; every
   table traces to a concept IRI; nothing invented.
3. **Join soundness** (deferred with R9) — every emitted join is enforced; no join
   between a concept and its own ancestor; no join on a synthetic ID type.
4. **Shape** (reported, never asserted) — table count, avg/max columns, degenerate
   tables, orphan rate, drop rate, coverage, cycles. Compare to Table 2 as a confound.
5. **Differential** (asserted) — determinism; config changes move metrics predictably.

### Findings from real FIBO (rung 4)

Run: `python scripts/inspect_ontology.py <module>.rdf --format xml --imports ontologies/fibo --audit`

Three bugs were found only by running real FIBO; toy ontologies had missed all of them.

1. **`owl:imports` were not followed.** A FIBO module is ~400 triples with ~20
   imports; the data properties live in the imported files. Result was 26 concepts →
   **0 tables**. Fixed by `lakegen/ontology/loader.py`, which builds an IRI→path
   catalog by scanning a local checkout and merges imports offline (FIBO's directory
   layout mirrors its IRIs). 295 files catalogued in 0.3s.
2. **Merge direction was inverted.** `_merge_host` folded a sparse concept into the
   *range* of its own property, so `Person --hasAddress--> Postal Address` merged
   **Person into the address table** — an address table with a `has gender` column,
   plus bogus references like `commodity instrument.credit agreement ID -> currency`.
   Now a concept only merges into a host that holds a **functional** property
   pointing at it, and ambiguity (≥2 candidate hosts) blocks the merge entirely.
3. **`owl:intersectionOf` domains over-attached.** A domain of `A ⊓ B` was attaching
   the property to both A and B. Intersection domains are no longer expanded; union
   still is.

Regression cases for 2 and 3 are in `ontologies/toy_merge_direction.ttl`.

### Open problem: raw FIBO is not usable as a corpus without curation

Structural invariants hold, but the shape is wrong against Table 2 of the paper
(20 base tables, 4.62 avg columns):

| min_props | promote | inherit | tables | refs | avg cols | orphans | join pairs |
|---|---|---|---|---|---|---|---|
| 2 | yes | yes | 176 | 30 | 2.64 | 150 | 2201 |
| 2 | yes | no | 46 | 9 | 2.52 | 36 | 16 |
| 2 | no | yes | 60 | 3 | 3.43 | 56 | 638 |
| 3 | no | yes | 13 | 0 | 4.77 | 13 | 81 |

Two things to decide before Phase 4:

- **Inheritance inflates candidate joins ~137×** (2201 → 16 when disabled). Booleans
  like `is negotiable` are inherited into every subclass of `financial instrument`,
  so dozens of tables share a semantic type and become "joinable". These are
  technically correct and practically worthless as ground truth.
- **Column count and connectivity trade off against each other.** Settings that give
  paper-like column counts (4.77) leave every table an orphan with zero references,
  so there is nothing to join.

The paper hand-picked 20 base tables and never says how. Our conclusion: rung 4 needs
an explicit **curation step** — a hand-written allowlist of concepts per domain —
rather than a config sweep. The audit metrics are the tool for choosing that list.

### Known blocker

Full FIBO is thousands of classes across dozens of modules with heavy
`owl:Restriction` use and property chains. Pick one module (`FBC/FinancialInstruments`
or the SEC subset) and hand-curate to ~20 concepts. Budget real time here.

### Ontology sourcing

- **Finance** — FIBO, `github.com/edmcouncil/fibo`, RDF/XML, open.
- **Pharma** — DrugBank needs a license for bulk XML. Open substitutes: DRON or
  ChEBI from the OBO Foundry.
- **Healthcare** — MIMIC-III **demo** v1.4 on PhysioNet is openly downloadable;
  the full set needs credentialing. The paper skips ontology-driven generation
  here entirely and only perturbs. Implement as a separate entry point
  `base_tables_from_csv`.

---

## Phase 2 — Dependency graph and generation order (Algorithm 1)

Node per table; edge `A → B` when a column of `A` draws values from a column of `B`.
Generate all in-degree-0 nodes, then repeatedly emit any node whose predecessors
are all generated.

### The paper's gap

Algorithm 1 assumes a DAG. Real ontologies have cyclic object properties
(Organization ↔ Account ↔ Organization) and the `while |Q| < n` loop spins forever.
Add:

- Cycle detection via `networkx.simple_cycles`.
- Condense each SCC and generate its tables in one joint LLM call, **or** break the
  weakest edge and fill that FK by post-hoc sampling from the generated parent column.
- A hard iteration cap so failure is loud rather than silent.

---

## Phase 3 — LLM table-value generation (§3.2)

Prompt structure from Figure 3: table name → column list → dependent-column
declarations → one worked few-shot example from a *different* table → the parent
column entries that must be covered → "generate the rows."

### Deliberate deviations from the paper

- **JSON, not `Example 1: a; b; c`.** The semicolon format breaks on any value
  containing a semicolon or comma (addresses, legal names). Request a JSON array of
  objects; validate the key set matches the schema exactly.
- **Batch, don't go row-by-row.** The paper generates row-by-row to preserve
  intra-row dependencies (zipcode↔city). Batches of 25–50 rows preserve this and cut
  cost ~30×. A 604-row table becomes ~15 calls instead of 604.
- **Seed-then-expand for large tables.** Generate 100–200 genuinely distinct LLM
  rows, then expand to target row count by FK-consistent resampling. Otherwise
  healthcare (1137 avg rows × 150 tables) is prohibitive.
- **FK containment is an invariant, not a hope.** After generating child `S`, assert
  `set(S[fk]) ⊆ set(R[pk])`. LLMs routinely invent a sixth company when given five.
  On violation, repair by resampling the offending cells; do not retry blindly.
- **PK uniqueness check** and duplicate-row check per table.

### Validation layer

Column count, key set, dtype coercion per `rdfs:range` (xsd:date, xsd:decimal,
xsd:string), null rate, cardinality sanity — a `Currency` column with 400 distinct
values is a generation failure.

---

## Phase 4 — Base ground truth (§3.1)

Two independent sources, both computed from the **schema**, never from the data:

1. **Ontology-derived** — object property domain/range → PK/FK match.
2. **Semantic-type-derived** — any two columns in different tables sharing a data
   property IRI → exact-joinable (the "Account Number" example in §1).

Then compute actual value overlap per match and store it as metadata. This makes
the corpus auditable: a declared exact join with 0% Jaccard means generation broke.

---

## Phase 5 — LLM semantic perturbation (§4.1)

The paper's main novelty over Valentine-style noise. For a joinable pair
`(cR, cS)`, rewrite one side's values into semantically equivalent, non-identical
forms: `US` → `United States`, `123 Main Street` → `123 Main St.`,
`CAD` → `Canadian Dollar`.

- Perturb the **distinct value set**, not per-cell — one call maps ~50 unique values,
  then apply the dict. Cheap and internally consistent.
- Pass table name + column name + sibling column names as context (the paper's point
  about `CAD` in a `Currency` column).
- **Type-aware guard rails.** Never apply to account numbers, URLs, IDs, or precise
  addresses. Blocklist keyed by semantic type — this is exactly the failure the paper
  calls out about naive noise.
- **Verify the mapping.** Second LLM pass or embedding cosine: "are these the same
  real-world entity?" Discard failures. Silent semantic drift corrupts ground truth,
  which is the one thing a benchmark cannot afford.
- Result flips `join_type` from `exact` to `semantic` and stores the mapping `h`.

---

## Phase 6 — Mechanical perturbations with lineage (§4.2, Table 7)

Uniform interface:

```python
class Perturbation:
    def apply(self, table: Table) -> tuple[list[Table], ColumnLineage]: ...
```

`ColumnLineage` maps each output column back to its source column.

**Match propagation is the whole trick.** If `T1.a ⋈ T2.b` and `T1` splits into
`T1.1`, `T1.2`, whichever child inherits `a` inherits the match. Write this as one
generic `propagate(matches, lineage)` rather than per-perturbation code — this is the
"derived match" arrow in Figure 2.

| Level | Functions |
|---|---|
| Column values | numeric jitter, duplicate injection, typos, synonyms (WordNet), abbreviations, word removal, format noise (dates/addresses/names), null injection |
| Schema | cryptify headers (`Person ID` → `PID`), header typos |
| Table shape | column removal, row sampling, vertical split at 10/20/…% column overlap, vertical split with one side PK-unique, horizontal split at 0/10/20% row overlap |

Vertical split creates a *new* exact join between the two halves on shared columns.
Horizontal split creates a unionable pair. Both are ground truth to emit, not just
table mutations.

Difficulty labelling falls out here: after cryptification, a semantic match whose two
headers now differ is `difficult`; identical headers stay `easy` (Table 5's split).

---

## Phase 7 — Corpus assembly

Driver applying a perturbation budget per base table: 20 base → 100 tables means ~4
derived per base for finance/pharma; 32 → 150 for healthcare. Sample perturbation
chains (length 1–3) with a fixed seed. Emit `metadata.json` with Table 2 statistics.

Targets to hit (Finance): 100 tables / 604.1 avg rows / 4.62 avg cols / 301 exact
joins / 540 semantic joins.

---

## Phase 8 — Evaluation harness (§5)

- **COMA, Jaccard-Levenshtein, Similarity Flooding** — all in the `valentine`
  package. COMA needs a JVM (it shells out to a jar); check this early.
- **Starmie** — `megagonlabs/starmie` on GitHub. Needs a pretrained checkpoint and a
  column-serialization step; expect the most painful integration. Also the worst
  performer in every table, so it can be deferred to last.
- Convert `ground_truth.json` to Valentine's golden-standard format:
  list of `((table_a, col_a), (table_b, col_b))`.
- Metrics: F1/precision/recall at score threshold 0.5, plus top-k precision for
  k = 1, 3, 5. Top-k precision is defined **per matching task** (per table pair) then
  averaged — get this right or Table 4 numbers are not comparable.

---

## Phase 9 — Reproduce the paper's tables

In this order, each a superset of the last:

1. **Table 2** (corpus stats) — sanity check on generation.
2. **Table 6, bottom half** (Gosales / TPC-H / TPC-DS) — *do this before our own
   corpus.* Public, small, known ground truth. If COMA does not score ~1.00 F1 on
   Gosales, the harness is broken, not the corpus.
3. **Table 6, top half** (base tables only, no perturbations).
4. **Tables 3 and 4** (full corpora).
5. **Table 5** (difficult/easy breakdown of non-exact semantic pairs).

---

## Decided

### Schema shape is an experimental variable, not something to optimise

We measure matcher accuracy, not runtime, so normalising for efficiency is
irrelevant and there is no "one true schema" to chase. But shape is not free:

- It *is* the ground truth. Which columns exist decides which pairs are joinable.
- It sets difficulty. A corpus of 2-column tables is a different benchmark from
  one with 4.62 columns, so our Table 3-6 numbers are only comparable to the
  paper's if the shape is roughly comparable.
- Similarity Flooding matches on the schema *graph* — the reference topology is
  literally its input, so changing FK placement changes its score directly.

Conclusion: stop hunting for the ideal schema. Fix a defensible shape, record it,
and treat deviations from the paper's Table 2 statistics as a known confound
rather than a bug.

### `merge_strategy` stays `single`, because of generation, not aesthetics

`merge_strategy="all"` (inlining a value object into every host) produces nicer
table shapes and creates a shared-semantic-type join between the hosts. It is still
wrong, for a reason that only shows up in Phase 3:

```
merge=all   FK edges: {('Person','Postal Address')}
            asserted join: ['Invoice','Payment'] <- amount
            overlap enforced by an FK edge?  False
```

Duplication deletes the Monetary Amount table and with it both FK edges. The
Invoice-Payment join is then asserted in the ground truth but absent from the
dependency graph, so Algorithm 1 never orders the two tables relative to each other
and nothing passes values between them. The LLM generates two unrelated sets of
amounts and the "exact join" has empty intersection.

Under `single`, both tables reference Monetary Amount, Algorithm 1 generates it
first, and its values flow into both prompts. Overlap holds by construction.

`all` remains available behind `--merge all` for comparison; it is not the default.

### Enforced vs asserted joins

Generalising the above — the ground truth has two kinds of entry, and only one is
trustworthy without extra work:

- **Enforced**: backed by an FK edge, so Algorithm 1 passes parent values into the
  child prompt. Overlap guaranteed by construction.
- **Asserted**: two columns share a semantic type but no FK edge connects them.
  Overlap only if the LLM happens to coincide. Currently unverified.

All 2201 candidate join pairs on FIBO are asserted, none enforced. Phase 4 must
either add an enforcing edge for each asserted join (which densifies the dependency
graph and makes Phase 2's cycle handling more important) or verify overlap after
generation and drop the pairs that come up empty. Emitting asserted joins as ground
truth without either step puts false positives in the benchmark.

## Open decisions

Settle explicitly; each one changes our numbers.

1. **Is the semantic join set a superset of the exact set?** Finance shows 301 exact,
   540 semantic, 180 non-exact. 540 − 180 = 360 ≠ 301, so the sets are not cleanly
   nested. Pick a convention, document it, accept that absolute numbers will not match.
2. **How semantic types are assigned to MIMIC columns**, where there is no ontology.
   Needs manual annotation of the ~32 base tables.
3. **Perturbation composition order.** Cryptify-then-split ≠ split-then-cryptify.
   Fix an order.
4. **Whether an exact join survives value perturbation on both sides.** Perturbing
   both independently may leave the pair neither exact nor reliably semantic.
5. **Natural keys vs synthetic IDs.** Figure 3's prompt points foreign keys at data
   columns — "comes from the 'Account Number' of table 'Financial Service Account'",
   "'Legal Name' of table 'Listed Security'" — and §3.2 calls Legal Name the primary
   key. But §3.1 and Figure 1 point `listedBy` at `Organization.id`. The paper is
   inconsistent; our code follows Figure 1 and synthesises integer IDs. This matters:
   joins on synthetic integers are trivially recoverable by value overlap, so COMA and
   Jaccard-Levenshtein would score higher on our corpus than on one keyed by legal
   names and account numbers. Decide before Phase 3, since it changes what the
   generation prompt must carry.
6. **Negative pairs.** The paper reports precision but never defines the candidate
   space. Assume all cross-table column pairs are candidates and everything not in
   ground truth is negative — note this makes precision very sensitive to corpus size.

---

## Build order

```
0 → 1 → 2 → 3        base tables (Figure 1), ~60% of the value
→ 8                  harness against public corpora, gives a measurement loop
→ 4 → 5 → 6 → 7      derived corpus (Figure 2)
→ 9                  reproduction
```

The MIMIC path (`base_tables_from_csv` → perturbations → eval) skips Phases 1–3 and
is the fastest route to an end-to-end pipeline if an early milestone is wanted.
