# lakegen

Generate related synthetic CSV tables from an OWL ontology. A model proposes
contracts, generators, shared vocabularies and relationships. The planner validates
and compiles those proposals; deterministic generators then populate the tables.

This is a research pipeline. Successful mechanical validation does not establish
real-world distributions, semantic discovery quality or performance at scale.
Unsupported or ambiguous requirements can stop a run with saved diagnostics.

## Global semantic planning

Use `--mode shared` for the version-4 dataset protocol. The model reviews every
nonstructural column and proposes typed decisions before generation laws are
committed. Resource coverage alone cannot bypass this review. A derived decision
replaces a provisional resource sampler before the column/group DAG is built.

| Relationship or dependency | How it is represented |
|---|---|
| PK/FK equality | Authoritative schema references, exposed to the model and exported in the relationship inventory. |
| Equality across independent populations | Shared vocabulary plus a model-proposed `value_overlap` support law. |
| Shared entity attribute | `keyed_reuse`, aligned by explicit keys or a validated unambiguous structural path. |
| Case-sensitive / case-normalized / mapped equality | Identity, case or mapping occurrence views over canonical values. |
| Equivalent physical quantities in different units | A numeric canonical resource field with `units`, plus `unit` occurrence views using registered conversions. |
| Arithmetic and conditional dependencies | Typed `decisions` using the existing semantic compiler. |
| Grouped summaries | Aggregate decisions with a direct FK or explicit forward `group_path`; an optional source/output-row filter declares cutoff semantics. |
| Categorical functional dependencies and associations | Resource determinants, compatible tuples, joint selection weights or accepted conditional generators. |

Formulas and aggregates are value dependencies; they are not automatically
invertible equality joins. Model hypotheses do not become ontology facts or
certified benchmark labels. The inventory remains declarations-only.

Live shared planning asks for one generation law per writable column, with
dependencies, categorical vocabulary seeds, generator parameters and semantic relationships. The
planner compiles this into a version-4 shared plan. It assigns resource versions
and relationship IDs, derives coverage and group anchors, and selects a unique
aggregate route when one is available. Explicitly supplied older shared plans
and scripted historical fixtures retain their existing format.

Vocabulary is reserved for categories, including integer codes that represent
categories. Identifiers, quantities, measures, dates and free text have their
own generators or dependencies. A vocabulary law can take a generated column as
a determinant. Finite categorical seeds are reused;
composition can use model-supplied tokens/templates or an unambiguous token layout
from examples; identifiers use explicit formatting or an unambiguous numeric seed
pattern. `compose_tokens` and `formatted_identifier` are generic accepted methods.
These mechanisms introduce no built-in names, categories or geographic facts.
Open numeric/temporal laws still need explicit generator parameters. Version-4
typed fields never silently receive the legacy hash-suffix string fallback.

Within a shared vocabulary, `dependencies` maps each dependent field to the fields
that determine it. The planner orders the generators and uses the determinant
values to reproduce each association across tables and batches. The model supplies
the generator parameters and weights, while the runtime constructs the associations
without a population-sized lookup. The planner checks distinct-value support per field,
so a small dependent vocabulary can serve many distinct determinant values.

Unresolved meanings and ambiguous entity alignment produce `pending_review.json`.
Unsupported global decisions cannot silently fall back to independent sampling.
Automatic repairs are disabled by default, including generator-extension retries.
Explicitly authorized repairs remain bounded and retain rejection records.

## Install

Use Python 3.10 or newer. Run commands from the repository directory containing
this README and `pyproject.toml`.

```sh
python -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or in Linux / a WSL shell:

```sh
source .venv/bin/activate
```

Then install the package and test dependencies:

```sh
python -m pip install -e ".[dev]"
```

Schema conversion, saved-plan population and offline examples need no model
service. Live planning needs an accessible Ollama server with the requested model
already installed. For Pragya, start/allocate the server and establish the SSH
tunnel separately, then pass its forwarded HTTP address with `--base-url`.
These stage commands do not submit scheduler jobs or establish SSH sessions.

## Run the whole pipeline

Copy `configs/model.example.json` to `configs/model.local.json`, then set the
installed model name and server address. This example selects **shared** planning,
which enables dataset-wide vocabularies, correlations, overlaps and equivalent
column groups.

```sh
python scripts/run_pipeline.py --ontology ontologies/toy_local_pipeline.ttl --out contract_runs/device_trial --profile configs/model.local.json --policy configs/policy.example.json --rows 10 --assurance off
```

Or choose the model and endpoint directly; substitute your installed model name:

```sh
python scripts/run_pipeline.py --ontology ontologies/toy_local_pipeline.ttl --out contract_runs/device_trial_2 --model YOUR_INSTALLED_MODEL --base-url http://127.0.0.1:11436 --mode shared --num-ctx 65536 --max-tokens 8192 --rows 10 --assurance off
```

Use a **new output directory for a run from scratch**. Reusing a full-run directory
retains its registry and planning caches. Requests and responses are saved for
inspection. Context and output limits must fit both the ontology and model; the
example settings are a starting point, not a guarantee for every ontology.

Whole-ontology requests use the tracked lossless transport in
`contracts/providers/complete_evidence.py` and `wire_codec.py` by default. It
replaces duplicate RDF facts with references, prefixes complete RDF assertions,
packs repeated input structures/strings and factors inline output schemas. Every
assertion is preserved; round-trip checks run before sending. The original and
wire requests plus expansion maps are saved in `prompt_projection/`. Compact
column requests and requests without ontology evidence retain their usual format.
Use `--evidence-transport off` to send the original request. The context guard
still applies in either mode; this option does not truncate evidence or increase
the model's context limit. Both public planning commands support it, and profiles
may set `evidence_transport`.
Custom `--provider` factories keep the logical request interface unless their
returned provider declares `supports_evidence_transport = True`.

For the retail ontology on Pragya's Qwen server, with an active tunnel:

```sh
python scripts/run_pipeline.py --ontology ontologies/btp_retail_shared_planner_v3.owl --out contract_runs/retail_fresh --profile configs/pragya_qwen38_shared.example.json --base-url http://127.0.0.1:11436 --rows 10 --assurance off
```

The process exits with `0` on success and `1` on a pipeline failure; invalid CLI
arguments exit with `2`. Inspect `pipeline_report.json` first after a failure.
Automatic model repairs are disabled by default. A failure preserves the response
and reports the issue before any further inference. Older policy files with a
positive repair budget do not enable retries through the public commands; only an
explicit `--repair-budget N` authorizes them. Standalone planner callers can opt in
with `GenerationPolicy(repair_budget=N)`. Review the failure before authorizing a
retry. Formula and dependency choices belong to the model; the prompt/output schema
specifies how to serialize them using sources, expressions, parameters and FK paths.
Shared planning supplies a per-column coverage checklist and complete aggregate routes.
Its output schema binds generator choices to the runtime parameter schemas and aggregate
routes to compatible source/output tables. Explicit overlap settings come from the
run configuration. The model assigns shared vocabulary fields, and the planner
chooses feasible distinct counts. When synthetic assumptions are allowed, the
model chooses missing probabilities, numeric bounds, date windows and vocabulary settings
and records their provenance; missing empirical distributions alone do not require review.
Full-run publication preserves earlier successful output if a rerun fails, saving
the failure summary beside it as `<output>.last_failure.json`.

## Run individual stages

The commands exchange files so you can inspect or replace an intermediate stage.
Use fresh schema and planning directories to avoid mixing attempts.

### 1. Ontology to schema and planner input

```sh
python scripts/build_schema.py --ontology ontologies/toy_local_pipeline.ttl --out contract_runs/device_schema
```

This runs the same conversion and audit as the full pipeline, writing
`schema.json`, `input.json`, ontology evidence and load/audit reports. Use
`--imports PATH` to resolve imports from a local ontology catalog and `--format xml`
or `--format turtle` when parser format detection needs help. Unresolved imports
or unsupported scalar mappings block conversion; the command does not invent a
schema exception.

### 2. Planner input to contracts

```sh
python scripts/plan_contracts.py --bundle contract_runs/device_schema/input.json --out contract_runs/device_plan --profile configs/model.local.json --policy configs/policy.example.json --rows 10 --assurance off
```

This saves accepted definitions and per-table plans without generating the CSV
population. Model options match the full-run command. `--rows` and `--row-counts`
tell vocabulary preparation the intended population size; use matching values
when populating. Larger later populations may exceed accepted finite capacities
and require replanning.

Other supported inputs are `--schema schema.json --ontology ontology.owl` and
`--demo` (a reviewed offline fixture). `--normalize-only` exports the normalized
input without planning. `--shared-plan reviewed_plan.json --mode shared` supplies
a reviewed global plan; the model may still be needed for uncovered columns.

### 3. Saved contracts to tables

```sh
python scripts/populate_tables.py --input contract_runs/device_schema/input.json --plans contract_runs/device_plan/planning_results.json --registry contract_runs/device_plan/registry.json --out contract_runs/device_tables --rows 10 --seed 42 --assurance off
```

This command makes **no model calls**. It revalidates saved proposals against the
registry, builds the execution plan and populates the tables. It needs the
accepted `registry.json` as well as `planning_results.json`; the readable
`generated_contract.json` is an inspection export. The output directory must be
separate from its input files because publication replaces that directory.

### Offline smoke examples

The first command tests contract planning with reviewed fixture responses; the
second exercises controlled overlap and keyed semantic reuse, including CSVs:

```sh
python scripts/plan_contracts.py --demo --out contract_runs/offline_contracts
python examples/contracts/shared_resources_offline.py --out contract_runs/offline_shared
```

These are deterministic fixtures, not evidence that a live model discovered the
relationships. The shared example's `controlled_overlap/` and `keyed_reuse/`
directories also contain files consumable by `populate_tables.py`.

## Options and optional components

All commands support `--help`. Model selection applies to planning; population
uses the accepted saved contracts.

| Option | Commands | Purpose |
|---|---|---|
| `--model`, `--base-url` | full, plan | Installed Ollama model and HTTP endpoint, including an existing SSH tunnel. |
| `--profile FILE` | full, plan | Model/runtime JSON. Explicit CLI flags override profile values. |
| `--mode shared` | full, plan | Global resources and relationships, vocabulary preparation and column-group execution. |
| `--mode semantic` | full, plan | Semantic table planning without the initial global shared-resource proposal. |
| `--mode compact` / `full` | full, plan | Legacy compact decisions / complete per-table proposals. CLI default remains `compact` for compatibility; select `shared` for the newer pipeline. |
| `--num-ctx`, `--max-tokens`, `--timeout` | full, plan | Context capacity, response token budget and request timeout in seconds. |
| `--temperature`, `--top-p`, `--presence-penalty`, `--thinking` / `--no-thinking`, `--num-thread` | full, plan | Explicit model sampling/runtime settings. |
| `--policy FILE` | full, plan | Generation policy, including assumption permissions and resource/repair budgets. |
| `--repair-budget`, `--max-resources`, `--max-resource-items` | full, plan | Override individual policy limits. Larger ontologies may need more than the default 20 resources. |
| `--rows N`, `--row-counts FILE` | full, plan, populate | Default 10 rows/table; JSON overrides by table name or ID. Planning treats these as size hints. |
| `--population-hints FILE` | full, plan | Extra global planning JSON, including explicit `required_value_overlaps`. Row flags own population size; requested targets are recorded separately from model assumptions. |
| `--seed N` | full, plan, populate | Default 42. Model responses can still vary; saved accepted plans make population repeatable under the same runtime/settings. |
| `--chunk-size N` | full, populate | Population batch size, default 256. Does not remove output/SQLite storage costs. |
| `--scenario FILE` | full, populate | Explicit population membership/overlap/variation configuration. |
| `--acceptance-spec FILE` | full, plan, populate | Trusted machine-checkable requirements; pass the same spec to separate planning and population stages. |
| `--assurance off/audit/enforce` | full, plan, populate | Optional assurance sidecar, default `off`. See below. |
| `--provider module:factory` | full, plan | Use a trusted local provider factory instead of Ollama. That provider owns its transport/model configuration. |
| `--methods-from FILE`, `--method-checks module:dict` | full, plan | Import accepted generator methods and trusted runtime validators. Pass `--method-checks` again to standalone population if needed. |
| `--enable-extensions`, `--extension-reviewer module:factory` | full, plan | Opt into missing-generator proposals and independent review. Without a reviewer, proposals remain pending. |

For example, `configs/row_counts.example.json` requests 5 Device rows and 10
Reading rows. Pass `--row-counts configs/row_counts.example.json` to both planning
and population, or just to a full run. Model profiles only contain model/runtime
settings; row counts, policy and assurance are separate options.

Shared model runs can use typed synthetic defaults when a model omits a column
rule or proposes one the planner cannot execute. Explicit schema and scenario
requirements still apply. The original proposal and the effective contracts are
saved alongside the substitutions and omitted model suggestions in
`shared_plan_provenance.json`. Set `"allow_model_defaults": false` in the policy
file to require a complete, executable model proposal.

Assurance is loaded only when selected. `audit` records concerns without adding
an assurance publication gate; `enforce` blocks unsupported or violated assurance
obligations and records review requests. It currently targets the shared column
group engine. Construction checks and bounded output samples do not prove every
possible semantic claim. Core validation and existing materialized checks remain
active even with assurance off.

Full runs save assurance under `assurance/`. Planning-only runs certify the
compiled plan there. Standalone population recertifies saved inputs against the
current runtime and saves its sidecar beside the output as `<output>.assurance/`.
Full and population commands support `--assurance-sample-rows N` (default 8; 0
disables sampling). Standalone population reads `policy.json` beside its plans,
or an explicit `--policy FILE`, when recertifying.

The PowerShell wrapper `scripts/run_local_pipeline.ps1` runs the full pipeline
through the existing WSL `.venv`. Direct `python scripts/...` commands work in
either an activated Windows environment or a WSL shell.

```powershell
.\scripts\run_local_pipeline.ps1 -Ontology ontologies/toy_local_pipeline.ttl -Out contract_runs/device_wsl -Profile configs/model.local.json -Policy configs/policy.example.json -Rows 10 -Assurance off
```

The wrapper converts the named ontology/output/profile/policy/import/scenario and
row-count paths to WSL paths. Additional Python CLI flags can be passed through
`-PipelineArgs`; paths inside those extra arguments must already use WSL syntax.

## Saved artifacts

A successful full run has the following layout. Individual stages write their
corresponding subset. Preserve the **whole run directory** for verification.

```text
contract_runs/<run>/
  schema.json, schema_audit.json, input.json
  ontology_load_report.json, ontology_evidence*.json
  model.json, policy.json, generator_catalog.json
  shared_intent.json             # original shared model proposal, in shared mode
  vocabulary_preparation.json    # how resource suggestions became executable vocabularies
  shared_plan.json, shared_plan_provenance.json
  semantic_review.json           # explicit dispositions; completeness is not proven
  relationship_inventory.json    # structural/value/representation/dependency axes
  pending_review.json            # present when human resolution is required
  generated_contract.json        # readable definitions, bindings and relationships
  registry.json                  # accepted executable definitions/resources/methods
  planning_results.json          # machine-readable per-table results for population
  generation_plan.json           # compiled dataset execution plan, in shared mode
  model_calls/, shared_planning/, runs/, cache/
  prompt_projection/             # original/wire requests and lossless expansion maps
  assurance/                     # only when enabled
  population/
    tables/*.csv
    rows.json                    # typed readable row export
    plan.json, manifest.json, report.json
    private/                     # lineage, join labels and other verification evidence
  pipeline_report.json, RESULTS.md
```

Planning does not infer joins from observed Jaccard similarity. The model declares
relationships and their targets; the compiler groups equivalent columns and
orders executable dependencies. Vocabulary preparation reuses bounded categorical
resources or accepted generation recipes and preserves declared tuple dependencies.
True unresolved cycles, unsupported generators or ambiguous entity alignment
require resolution. The runtime still stores generated rows and FK indexes;
shared groups avoid a separate full canonical-value cache, not all storage.

Failed runs may have only partial evidence. A readable contract export alone does
not mean a table plan or population passed. Check the status reports. Save the
source ontology and locally resolved imports
with any experiment you archive, along with the run's settings and code revision.

To export only checked public CSVs and physical metadata, excluding private labels:

```sh
python scripts/export_public_tables.py --population contract_runs/device_trial/population --out outputs/device_public
```

## Tests and repository contents

```sh
python -m pytest -q
python -m pytest tests/test_pipeline_cli.py tests/test_local_pipeline.py tests/test_assurance.py -q
```

The standard suite uses offline fixtures. Archive-backed replay tests skip when
their optional local historical runs are absent. Live runs are explicit commands
and require your own server. Existing tests depend on some `examples/` helpers and
`scripts/hpc/semantic_live.py`; retain those sources even when not using HPC.

| Path | Keep in Git |
|---|---|
| `core/`, `ontology/`, `contracts/` | Pipeline implementation, providers, generators and optional assurance. |
| `scripts/` | Curated stage, inspection, export and capability commands, plus regression helpers required by tests. Historical audit/comparison/report scripts and cluster administration stay local. |
| `tests/`, `conftest.py` | Regression tests and fixtures. |
| `examples/` | Small reproducible fixtures and offline demonstrations used by tests. |
| `ontologies/toy_local_pipeline.ttl` | Small two-table live-pipeline example. |
| `ontologies/toy_paper_fig1.ttl` | Relational finance-style conversion example. |
| `ontologies/toy_cyclic.ttl` | Cycle/diagnostic example; success is not assumed. |
| Other small `ontologies/toy_*.ttl` | Converter regression fixtures; retain even if only 2–3 examples are featured. |
| `configs/*.example.json` | Portable model, policy and row-count examples. The two `pragya_qwen38*.json` profiles also stay because regression tests read them. |
| `pyproject.toml`, `requirements.txt`, `.gitignore`, `README.md` | Packaging, dependencies, setup and operation. |
| `docs/` | Six retained design references: contract/planner changes, vocabulary preparation, group alignment, scalar OWL conversion, optional assurance and capability extensions. Historical notes and result narratives stay local. |

Generated runs, datasets, model downloads, large external ontology corpora, virtual
environments, caches, build output, local credentials/configs and editor state are
ignored. `*.local.json` is for machine-specific configuration. Small JSON/CSV/OWL
fixtures elsewhere remain eligible for tracking; there is no blanket file-type
exclusion. Gitignore rules do not untrack files already committed.

The `docs/`, `scripts/` and `configs/` rules in `.gitignore` use explicit lists of
files to retain. Add a new public document, reusable command or non-example config
to the appropriate list when introducing it. Core implementation, tests and their
example fixtures are not hidden by these lists.

Keep experimental results outside Git and archive them separately. Older HPC
helpers assume specific cluster paths or prior run artifacts and remain local;
`scripts/hpc/semantic_live.py` and its imported helpers stay for regression tests.
The old `PLAN.md` roadmap is ignored and has been removed from the Git index;
its local working copy remains available.
No license has been chosen automatically; select one before distributing the
project publicly.

Design references: [contract/planner changes](docs/CONTRACT_PLANNER_CHAT_CHANGES.md),
[vocabulary planning](docs/SEMANTIC_VOCABULARY_PLANNING.md),
[entity alignment](docs/GROUP_ENTITY_ALIGNMENT.md),
[OWL scalar conversion](docs/SCALAR_OWL_KEYS_AND_INVERSES.md).
