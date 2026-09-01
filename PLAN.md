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
| 1 | Ontology → table schemata (§3.1) | in progress |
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
5. **Negative pairs.** The paper reports precision but never defines the candidate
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
