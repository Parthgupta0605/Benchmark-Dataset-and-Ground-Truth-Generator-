# lakegen

Reimplementation of *LAKEGEN: A LLM-based Tabular Corpus Generator for Evaluating
Dataset Discovery in Data Lakes* (Dai et al., arXiv:2507.04687v2).

[`PLAN.md`](PLAN.md) is the living plan: phase status board, the finalised R1–R12
conversion rules, the sanity-check tiers, and the open decisions.

**Current state.** Phase 1 (ontology → table schemata, §3.1) is complete and
validated against real FIBO. 403 tests. No LLM calls yet.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # expect 403 passed
```

If `pytest` resolves to conda's copy rather than the venv's (the traceback names a
path under `miniconda3/`), use `python -m pytest -q`, or `pip install pytest` into
the active venv.

## Run

```bash
python scripts/inspect_ontology.py ontologies/toy_paper_fig1.ttl
python scripts/inspect_ontology.py ontologies/toy_restriction.ttl --audit
python scripts/explain.py ontologies/toy_merge_direction.ttl --concept Person
python scripts/explain.py ontologies/toy_paper_fig1.ttl --column "Organization.Sector"
```

Paths are relative to your working directory; run from the repo root.

## File map

### Package

| Path | Lines | Purpose |
|---|---|---|
| `lakegen/core/model.py` | 142 | The schema data model: `Column`, `ForeignKey`, `TableSchema`, `Reference`, `SchemaSet`. JSON round-trip via `save`/`load`. Everything else is built on these. |
| `lakegen/core/naming.py` | 30 | IRI local names, camelCase → Title Case, collision-safe `dedupe`. Decides what column and table headers look like, which matters because COMA and JL match on headers. |
| `lakegen/ontology/parser.py` | 254 | OWL → `Ontology` (concepts, data properties, object properties). Handles union domains, `owl:Restriction` attachment, functional detection, inverse resolution, deprecation, subclass walks. Pure RDF, no schema opinions. |
| `lakegen/ontology/schema_builder.py` | 239 | Implements §3.1: rules R1–R6. Concepts → tables, data properties → columns, object properties → FKs, sparse-concept merging, class-table inheritance. All behaviour driven by `BuildConfig`. |
| `lakegen/ontology/loader.py` | 118 | Resolves `owl:imports` offline by scanning a local checkout for declared ontology IRIs. Without this, real FIBO yields zero tables. |
| `lakegen/ontology/audit.py` | 197 | Sanity-check tiers 1, 2 and 4: structural invariants, provenance checks, quality metrics, cycle detection. Returns violations plus a metrics dict. |
| `lakegen/ontology/explain.py` | 157 | Traces *why* each concept became a table, was merged, or was dropped, and where any column came from. Calls the builder's own decision functions, so it cannot drift. |

### Scripts

| Path | Purpose |
|---|---|
| `scripts/inspect_ontology.py` | Main CLI. Parse an ontology, build the schema, print tables and references. `--audit` adds metrics and invariant results; `--imports ROOT` follows `owl:imports`. |
| `scripts/explain.py` | Debugging CLI. `--concept` shows one concept's decision and its object-property neighbourhood; `--column TABLE.COL` shows provenance; `--outcome dropped` surveys decisions in bulk. |

### Ontologies — the validation ladder

Every one is hand-written with a known-correct expected schema. Nothing gets pointed
at a real ontology before these are green.

| File | What it pins down |
|---|---|
| `toy_paper_fig1.ttl` | Exact reproduction of Figure 1: 3 tables, 2 references, `Sector` shared across two tables via a union domain. The only external ground truth we have. |
| `toy_sparse.ttl` | R4 — concepts with too few data properties fold into a functional host. |
| `toy_merge_direction.ttl` | Regressions distilled from real FIBO: merge direction must not invert (Person into Address), ambiguous hosts must not merge, intersection domains must not over-attach. |
| `toy_restriction.ttl` | `owl:Restriction` property attachment and subclass hierarchy — the dominant real FIBO idiom. Drives the three `subclass_strategy` tests. |
| `toy_cyclic.ttl` | Mutual FK dependency. Algorithm 1 as printed in the paper does not terminate on this. Waiting for Phase 2. |
| `toy_deprecated.ttl` | R1 — `owl:deprecated` concepts must not become tables. |

### Tests

| Path | Purpose |
|---|---|
| `tests/test_parser.py` | Parser behaviour: domains, ranges, functional flags, inverses, restrictions, inheritance. |
| `tests/test_schema_builder.py` | Reproduction tests against Figure 1, plus the merge and subclass strategies. The only tests with external ground truth. |
| `tests/test_invariants.py` | Property tests: every ontology × 36 config combinations must satisfy the structural and provenance invariants. Plus determinism and cycle detection. |
| `conftest.py` | Puts the repo root on `sys.path` so bare `pytest` works without installing the package. |

## Ontology sources

### Finance — FIBO (in active use)

FIBO is part of the current workflow: the builder is validated against it, and the
numbers in `PLAN.md` come from it. It is **gitignored**, so each clone of this repo
needs its own copy:

```bash
git clone --depth 1 https://github.com/edmcouncil/fibo.git ontologies/fibo
```

```bash
python scripts/inspect_ontology.py \
    ontologies/fibo/FBC/FinancialInstruments/FinancialInstruments.rdf \
    --format xml --imports ontologies/fibo --audit --quiet
```

Expect ~46 tables, ~25 references of which 16 are subclass links, and
`candidate_exact_join_pairs` around 16.

Do not point the builder at the repo root — start with one module. FIBO also imports
OMG Commons from a separate repository; without it ~20 imports stay unresolved, which
is harmless for now.

### Pharma and healthcare — not needed yet

Fetch these at Phase 5. Both have lead times worth starting early if you want to
match the paper exactly.

**Pharma.** DrugBank's bulk XML needs a licence (free for academics, approval takes
days — apply at <https://go.drugbank.com/releases/latest>). Open substitutes usable
immediately: DRON or ChEBI from the OBO Foundry.

**Healthcare.** The paper uses no ontology here; it takes MIMIC-III tables directly as
base tables and only perturbs them. The
[MIMIC-III demo v1.4](https://physionet.org/content/mimiciii-demo/1.4/) is openly
downloadable; the full database needs PhysioNet credentialing plus a CITI course,
which takes weeks.

### Viewing an ontology

Reading FIBO as raw RDF/XML is unpleasant, and `scripts/explain.py` only shows what
the builder *did*, not what the ontology contains. To see the source:

- **[WebVOWL](https://service.tib.eu/webvowl/)** — no install, drag a file in and get
  an interactive class/property graph. Ideal for the toy ontologies and single FIBO
  modules; it chokes on anything large.
- **[Protégé](https://protege.stanford.edu/)** — the standard desktop OWL editor
  (free, needs Java 11+). Use it when picking the R11 curation allowlist: the
  *Entities* tab shows the class hierarchy that WebVOWL cannot handle at FIBO scale.

Neither is a dependency of this repo.
