# Abre la interfaz web en vivo de Releste en Windows (http://localhost:8765)
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

& .\.venv\Scripts\releste-ui.exe --root $RootDir @ExtraArgs
