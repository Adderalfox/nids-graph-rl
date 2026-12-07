param(
    [string[]]$Configs = @("ton", "cic"),
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Epochs = 2,
    [int]$MaxUpdates = 0,
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$LogDir = Join-Path $Root "experiments\temporal_grid_logs"
$DoneDir = Join-Path $Root "experiments\temporal_grid_done"
New-Item -ItemType Directory -Force -Path $LogDir, $DoneDir | Out-Null

if ($Smoke) {
    $Configs = @("ton")
    $Seeds = @(0)
    $Epochs = 1
    if ($MaxUpdates -le 0) { $MaxUpdates = 200 }
}

# Keep all settings identical except the temporal encoder and the message-passing ablation.
$Variants = @(
    @{ Name = "gat_d3qn"; Layers = 2; Temporal = 1 },
    @{ Name = "gat_gru_d3qn"; Layers = 2; Temporal = 4 },
    @{ Name = "edge_gru_d3qn"; Layers = 0; Temporal = 4 }
)

foreach ($Config in $Configs) {
    foreach ($Seed in $Seeds) {
        foreach ($Variant in $Variants) {
            $Key = "$($Config)_s$($Seed)_$($Variant.Name)"
            $Marker = Join-Path $DoneDir "$Key.done"
            if (Test-Path $Marker) {
                Write-Host "[skip] $Key"
                continue
            }
            $Log = Join-Path $LogDir "$Key.log"
            $Args = @(
                "scripts/train_gdqn.py", "--source", $Config, "--seeds", $Seed,
                "--epochs", $Epochs, "--layers", $Variant.Layers,
                "--temporal-window", $Variant.Temporal, "--node-mode", "rel",
                "--drop-groups", "host_fingerprint", "--tag", "temporal_grid"
            )
            if ($MaxUpdates -gt 0) { $Args += @("--max-updates", $MaxUpdates) }
            if ($Smoke) { $Args += @("--val-stride", "5", "--eval-stride", "20") }
            Write-Host "[run] $Key"
            $PreviousErrorActionPreference = $ErrorActionPreference
            $ErrorActionPreference = "Continue"

            & uv run python @Args 2>&1 | Tee-Object -FilePath $Log
            $RunExitCode = $LASTEXITCODE

            $ErrorActionPreference = $PreviousErrorActionPreference

            if ($RunExitCode -ne 0) {
                throw "Experiment $Key failed (exit $RunExitCode). Log: $Log"
            }
            Set-Content -Path $Marker -Value (Get-Date -Format o)
        }
    }
}
Write-Host "Temporal comparison grid complete. Logs: $LogDir"
