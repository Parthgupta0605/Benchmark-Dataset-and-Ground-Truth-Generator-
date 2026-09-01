# lakegen

Reimplementation of *LAKEGEN: A LLM-based Tabular Corpus Generator for Evaluating
Dataset Discovery in Data Lakes* (Dai et al., arXiv:2507.04687v2).

See [`PLAN.md`](PLAN.md) for the phase-by-phase plan and status board, and
[`SETUP.md`](SETUP.md) for installation and where the real ontologies come from.

## Current state

Phase 1 (ontology → table schemata, §3.1) is implemented and tested. The builder
reproduces Figure 1 of the paper exactly from a hand-written FIBO subset.

## Install

```bash
pip install -r requirements.txt
pytest -q
```

## Try it

```bash
python scripts/inspect_ontology.py ontologies/toy_paper_fig1.ttl
python scripts/inspect_ontology.py ontologies/toy_sparse.ttl --min-data-properties 1
```

Run from the repo root; paths are relative to your working directory. Once you have
fetched FIBO (see `SETUP.md`), swap in a real module path:

```bash
python scripts/inspect_ontology.py \
    ontologies/fibo/FBC/FinancialInstruments/FinancialInstruments.rdf \
    --format xml --verbose --save schema.json
```

## Layout

```
lakegen/core/         data model (Column, TableSchema, Reference, Match) and naming
lakegen/ontology/     OWL parsing and the section 3.1 schema mapping
lakegen/generate/     phase 2-3: dependency graph, LLM table-value generation
lakegen/perturb/      phase 5-6: semantic and mechanical perturbations
lakegen/evaluate/     phase 8: matcher harness
ontologies/           hand-written toy ontologies used as the validation ladder
corpora/              generated output (gitignored)
conftest.py           puts the repo root on sys.path so bare `pytest` works uninstalled
```

## Validation ladder

Nothing gets pointed at a real ontology before it is green on these.

| File | What it checks |
|---|---|
| `toy_paper_fig1.ttl` | Exact reproduction of Figure 1: 3 tables, 2 references, shared `Sector` semantic type |
| `toy_sparse.ttl` | §3.1 merge rule — concepts with too few data properties fold into a host table |
| `toy_cyclic.ttl` | Mutual FK dependency; Algorithm 1 as printed does not terminate on this |
| `toy_restriction.ttl` | `owl:Restriction` property attachment and subclass inheritance — the real FIBO idiom |

## Design notes for Phase 1

**Foreign-key placement is cardinality-driven.** The paper's Figure 1 puts
`listedBy` on `Listed Security` (the range of `lists`) but `locatedIn` on
`Organization` (the domain of `locatedIn`). The rule that reconciles both: a
functional object property puts the FK on the **domain** table named after the
property; a non-functional one puts it on the **range** table named after the
declared inverse. Inverse pairs collapse to a single reference, so declaring both
`lists` and `listedBy` yields one FK, not two.

**The semantic data type is the data property IRI.** Two columns in different
tables carrying the same IRI are the paper's "Account Number" case and become
exact-joinable ground truth in Phase 4. This is why `Sector` is declared once with a
union domain rather than twice.

**Property attachment handles three idioms**: `rdfs:domain`, union domains via
`owl:unionOf`, and `owl:Restriction` on `rdfs:subClassOf`. Inheritance from
superclasses is on by default (`--no-inherit` to disable).
