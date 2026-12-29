$ErrorActionPreference = "Stop"

$Workspace = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Workspace

$Python = "C:\Users\user\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$env:PYTHONPATH = (Resolve-Path ".venv\Lib\site-packages").Path

$OutputDir = Join-Path $Workspace "outputs\residual_fusion_5node_extended"
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$Log = Join-Path $OutputDir "run.log"
$Err = Join-Path $OutputDir "run.err.log"

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] residual fusion start" | Out-File -FilePath $Log -Encoding utf8

& $Python train_residual_fusion.py `
  --mri-nodes-dir outputs\mri_nodes_5node_extended_stable_best `
  --output outputs\residual_fusion_5node_extended `
  1>> $Log 2>> $Err

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] residual fusion complete" | Out-File -FilePath $Log -Encoding utf8 -Append
