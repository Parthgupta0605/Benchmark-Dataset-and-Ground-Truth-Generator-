# Benchmark Dataset Generator for Join Data Discovery

Generate related synthetic tables from an OWL ontology. A model proposes column
contracts and relationships, and the planner validates them and produces CSVs
with declared join ground truth.

## Quick start

From the repository root with Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

In PowerShell, activate a Windows-created environment with
`.venv\Scripts\Activate.ps1`. To try the planner and population with an offline
fixture, run:

```bash
python examples/contracts/shared_resources_offline.py --out contract_runs/offline_smoke
```

## Run an ontology end to end

**On your machine.** Start Ollama, copy `configs/model.example.json` to
`configs/model.local.json`, and set the installed model and endpoint. Run:

```bash
python scripts/run_pipeline.py --ontology ontologies/toy_local_pipeline.ttl --out contract_runs/device_run --profile configs/model.local.json --mode shared --rows 3
```

**On Pragya.** From the deployed repository on the login node, submit the
full pipeline to PBS. The [Pragya setup](docs/USAGE.md#run-on-pragya-through-pbs)
explains the variables and cluster Python options.

```bash
python scripts/hpc/run_pragya.py submit --inference pragya --project "$PBS_PROJECT" \
  --out "$PRAGYA_RUNS/figure1_run" --ollama "$OLLAMA_BIN" --models "$OLLAMA_MODEL_DIR" -- \
  --ontology ontologies/toy_paper_fig1.ttl \
  --profile configs/pragya_qwen38_shared.example.json --rows 3
```

Change `--ontology` to try another bundled example. Use a fresh `--out` for
each run from scratch. `--rows` sets the per-table count. `--row-counts FILE`
takes a JSON map of table names to counts.

## Run a single stage

**Converter only**

```bash
python scripts/build_schema.py --ontology ontologies/toy_local_pipeline.ttl --out contract_runs/device_schema
```

**Contract planning only**

```bash
python scripts/plan_contracts.py --bundle contract_runs/device_schema/input.json --out contract_runs/device_plan --profile configs/model.local.json --mode shared --rows 3
```

**Population only**

```bash
python scripts/populate_tables.py --input contract_runs/device_plan/input.json --plans contract_runs/device_plan/planning_results.json --registry contract_runs/device_plan/registry.json --out contract_runs/device_tables --rows 3 --seed 42
```

Conversion and saved-plan population run offline. Planning uses the configured
provider. Use the same row counts when planning and populating.

## Find the results

A full run writes the following files in its output directory. On Pragya, use
the `pipeline/` folder inside the printed run directory.

| File | Contents |
|---|---|
| `schema.json` | Converted tables, columns, and references |
| `generated_contract.json` | Accepted contract definitions, bindings, and relationships |
| `population/tables/` | Generated CSVs |
| `population/private/ground_truth.json` | Declared join pairs and observations |
| `pipeline_report.json` | Run status and validation results |

## Tests and scope

```bash
python -m pytest tests/test_pipeline_cli.py tests/test_pragya_pipeline.py tests/test_assurance.py tests/test_scenario_acceptance.py -q
```

Use Linux or WSL for tests involving custom Python generators. A completed
population verifies execution of the accepted contract. Scenario checks can
verify specific semantics, such as a unit conversion or a fixed mapping.

The [usage guide](docs/USAGE.md) covers model settings, relay setup, dry-run
scenarios, exports, and known converter limits. See the
[planner design notes](docs/CONTRACT_PLANNER_CHAT_CHANGES.md) for contract
structure, vocabulary reuse, and dependency planning.
