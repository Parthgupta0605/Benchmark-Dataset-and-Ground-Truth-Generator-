# Setup

## 1. Get the code onto your machine

Unzip `lakegen.zip`. It already contains a git repository with one commit, so:

```bash
unzip lakegen.zip
cd lakegen
git log --oneline
```

If git complains about *dubious ownership* after unzipping, run:

```bash
git config --global --add safe.directory "$(pwd)"
```

To push it somewhere:

```bash
gh repo create lakegen --private --source=. --push     # GitHub CLI
# or
git remote add origin git@github.com:<you>/lakegen.git && git push -u origin main
```

If the zip lost the history, re-initialise — nothing is lost, it is one commit:

```bash
git init && git add -A && git commit -m "Phase 0-1: scaffold, data model, OWL parser, schema builder"
```

## 2. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # expect 28 passed
```

If you plan to import `lakegen` from scripts or notebooks outside the repo root,
install it in editable mode instead. Either works; this one is cleaner:

```bash
pip install -e .
```

### If `pytest` picks the wrong interpreter

A common WSL/conda situation: the shell prompt shows both `(.venv)` and `(base)`,
and bare `pytest` resolves to conda's copy rather than the venv's. The traceback
gives it away — it will name a path under `miniconda3/` instead of `.venv/`.

Check and fix:

```bash
which pytest && which python     # both should be under .venv/bin
pip install pytest               # installs it into the active venv
```

Or sidestep it entirely by always going through the venv's interpreter:

```bash
python -m pytest -q
```

If you do not want conda's base environment auto-activating in every shell:

```bash
conda config --set auto_activate_base false
```


## 3. "Installing OWL"

There is nothing called OWL to install. OWL (Web Ontology Language) is a W3C
*specification* — a vocabulary of terms like `owl:Class` and `owl:ObjectProperty`
that get written into RDF files. An ontology is just a text file in one of several
RDF serialisations:

| Extension | Serialisation | Notes |
|---|---|---|
| `.ttl` | Turtle | Most readable. What our toy ontologies use. |
| `.rdf`, `.owl` | RDF/XML | What FIBO ships as. Verbose but standard. |
| `.nt` | N-Triples | One triple per line, good for `grep` and `wc -l`. |
| `.jsonld` | JSON-LD | Occasionally seen. |

So "setting up OWL" means two separate things:

### 3a. A library to read those files — already handled

`rdflib` is in `requirements.txt` and is doing all the work in
`lakegen/ontology/parser.py`. Verify:

```bash
python -c "import rdflib; print(rdflib.__version__)"
```

It auto-detects the format from the file extension, which works for everything in
`ontologies/`:

```bash
python scripts/inspect_ontology.py ontologies/toy_paper_fig1.ttl
```

Detection occasionally fails on FIBO's `.rdf` and `.owl` files. Pass the
serialisation explicitly when that happens — substitute your own path for
`YOUR_FILE` here, it is not a real file:

```bash
python scripts/inspect_ontology.py YOUR_FILE.owl --format xml
```

All paths are resolved relative to your current directory, so run these from the
repo root — the directory containing `pyproject.toml`.

`rdflib` parses but does not *reason* — it will not infer that a `Bond` is an
`Instrument` unless the triple is stated. We do our own inheritance walk in
`Ontology.ancestors()` instead, which is enough for schema generation. If you later
need real inference, `owlready2` bundles the HermiT reasoner:

```bash
pip install owlready2
```

Do not add it yet. It changes the property-attachment behaviour and would invalidate
the Phase 1 tests.

### 3b. A viewer, so you can see what is inside FIBO

Strongly recommended before Phase 1 rung 4. Reading FIBO as raw RDF/XML is
unpleasant.

**Protégé** — the standard OWL editor, free, from Stanford.
Download: <https://protege.stanford.edu/> (desktop version, needs Java 11+).
Open a FIBO `.rdf` file, browse the class hierarchy in the *Entities* tab, and
decide which ~20 concepts to keep.

**WebVOWL** — <https://service.tib.eu/webvowl/>, no install, drag in a file and get
a graph view. Good for small ontologies, chokes on full FIBO.

Neither is a dependency of this repo. They are for you to look at ontologies, not
for the code.

## 4. Getting the real ontologies

Nothing here is needed yet — the toy ontologies cover Phases 1 through 3. Fetch
these when you reach rung 4 of the validation ladder.

### Finance — FIBO

Open, no registration.

```bash
git clone --depth 1 https://github.com/edmcouncil/fibo.git ontologies/fibo
```

The clone is large and the whole thing is thousands of classes. Do not point the
builder at the root. Start with one module, for example:

```
ontologies/fibo/FBC/FinancialInstruments/FinancialInstruments.rdf
ontologies/fibo/BE/LegalEntities/LegalPersons.rdf
```

```bash
python scripts/inspect_ontology.py \
    ontologies/fibo/FBC/FinancialInstruments/FinancialInstruments.rdf \
    --format xml --verbose
```

Expect a large `dropped concepts` count and many warnings on the first run. That is
the signal for which curation decisions you need to make, not a bug.

### Pharma — DrugBank or an open substitute

DrugBank's bulk XML needs a licence, free for academic use but the approval takes
days. Apply early at <https://go.drugbank.com/releases/latest> if you want to match
the paper exactly.

Open substitutes usable immediately:

- **DRON** (drug ontology, OBO Foundry) — <https://obofoundry.org/ontology/dron>
- **ChEBI** — <https://obofoundry.org/ontology/chebi>

Both are `.owl` files, both parse with rdflib as-is.

### Healthcare — MIMIC-III

The paper does not use an ontology here at all: it takes MIMIC tables directly as
base tables and applies perturbations only. That is the `base_tables_from_csv` entry
point in Phase 1 of `PLAN.md`.

- **MIMIC-III Clinical Database Demo v1.4** — 100 patients, openly downloadable,
  no credentialing: <https://physionet.org/content/mimiciii-demo/1.4/>
- The full database needs a PhysioNet credentialed account plus a CITI training
  course. Weeks of lead time. Start the demo set.

## 5. Sanity check

```bash
pytest -q
python scripts/inspect_ontology.py ontologies/toy_paper_fig1.ttl
```

The second command should print three tables — Listed Security, Organization,
Postal Address — matching Figure 1 of the paper.
