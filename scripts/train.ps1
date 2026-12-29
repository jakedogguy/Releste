# Lanza entrenamiento en Windows PowerShell
# Uso:
#   .\scripts\train.ps1 directml mi_run_rx6600
#   .\scripts\train.ps1 cpu mi_run_cpu
#   .\scripts\train.ps1 smoke
param(
    [ValidateSet("auto", "directml", "cuda", "cpu", "smoke")]
    [string]$Mode = "auto",
    [string]$RunName = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

switch ($Mode) {
    "smoke"    { $Cfg = "configs\smoke_test.yaml";  $Dev = "auto" }
    "directml" { $Cfg = "configs\local_rocm.yaml";  $Dev = "directml" }
    "cuda"     { $Cfg = "configs\colab_l4_a100.yaml"; $Dev = "cuda" }
    "cpu"      { $Cfg = "configs\local_rocm.yaml";  $Dev = "cpu" }
    default    { $Cfg = "configs\local_rocm.yaml";  $Dev = "auto" }
}

$ArgsList = @("--config", $Cfg, "--device", $Dev)
if ($RunName -ne "") { $ArgsList += @("--run-name", $RunName) }
if ($ExtraArgs) { $ArgsList += $ExtraArgs }

& .\.venv\Scripts\releste-train.exe @ArgsList
