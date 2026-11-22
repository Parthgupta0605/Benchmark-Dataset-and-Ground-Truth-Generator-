param(
    [string]$Ontology = "ontologies/toy_local_pipeline.ttl",
    [string]$Out = "contract_runs/local_qwen",
    [string]$Model = "qwen3:4b-instruct-2507-q4_K_M",
    [int]$Rows = 10,
    [int]$Seed = 42,
    [int]$NumCtx = 65536,
    [int]$ChunkSize = 256,
    [string]$Scenario = "",
    [string]$BaseUrl = "http://127.0.0.1:11434",
    [ValidateSet("compact", "full", "semantic", "shared")]
    [string]$Mode = "shared",
    [ValidateSet("off", "audit", "enforce")]
    [string]$Assurance = "off",
    [string]$Profile = "",
    [string]$Policy = "",
    [string]$RowCounts = "",
    [string]$Imports = "",
    [int]$MaxTokens = 8192,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PipelineArgs = @()
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$ontologyPath = if ([System.IO.Path]::IsPathRooted($Ontology)) { $Ontology } else { Join-Path $repoRoot $Ontology }
$outputPath = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $repoRoot $Out }
$linuxRoot = (& wsl --exec wslpath -a $repoRoot).Trim()
$linuxOntology = (& wsl --exec wslpath -a $ontologyPath).Trim()
$linuxOutput = (& wsl --exec wslpath -a $outputPath).Trim()
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve paths in WSL" }
$runArgs = @("--ontology", $linuxOntology, "--out", $linuxOutput,
    "--rows", $Rows, "--seed", $Seed, "--chunk-size", $ChunkSize, "--assurance", $Assurance)
# An explicitly selected profile supplies model defaults; bound wrapper flags win.
foreach ($entry in @(
    @{ Name = "Model"; Flag = "--model"; Value = $Model },
    @{ Name = "BaseUrl"; Flag = "--base-url"; Value = $BaseUrl },
    @{ Name = "Mode"; Flag = "--mode"; Value = $Mode },
    @{ Name = "NumCtx"; Flag = "--num-ctx"; Value = $NumCtx },
    @{ Name = "MaxTokens"; Flag = "--max-tokens"; Value = $MaxTokens }
)) {
    if (-not $Profile -or $PSBoundParameters.ContainsKey($entry.Name)) {
        $runArgs += @($entry.Flag, $entry.Value)
    }
}
foreach ($entry in @(
    @{ Flag = "--scenario"; Value = $Scenario },
    @{ Flag = "--profile"; Value = $Profile },
    @{ Flag = "--policy"; Value = $Policy },
    @{ Flag = "--row-counts"; Value = $RowCounts },
    @{ Flag = "--imports"; Value = $Imports }
)) {
    if ($entry.Value) {
        $inputPath = if ([System.IO.Path]::IsPathRooted($entry.Value)) { $entry.Value } else { Join-Path $repoRoot $entry.Value }
        $linuxInput = (& wsl --exec wslpath -a $inputPath).Trim()
        if ($LASTEXITCODE -ne 0) { throw "Cannot resolve input path in WSL: $($entry.Flag)" }
        $runArgs += @($entry.Flag, $linuxInput)
    }
}
& wsl --exec "$linuxRoot/.venv/bin/python" "$linuxRoot/scripts/run_pipeline.py" @runArgs @PipelineArgs
exit $LASTEXITCODE
