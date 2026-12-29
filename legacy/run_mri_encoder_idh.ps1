$ErrorActionPreference = "Stop"

$Workspace = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\user\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$SitePackages = Join-Path $Workspace ".venv\Lib\site-packages"
$Output = Join-Path $Workspace "outputs\mri_encoder_idh_finetune"
$Log = Join-Path $Output "run.log"
$Err = Join-Path $Output "run.err.log"
$RunnerLog = Join-Path $Output "runner.log"

New-Item -ItemType Directory -Force -Path $Output | Out-Null
$env:PYTHONPATH = $SitePackages
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] runner started. workspace=$Workspace python=$Python" | Out-File -FilePath $RunnerLog -Append -Encoding utf8

& $Python (Join-Path $Workspace "train_mri_encoder_idh.py") `
    --output $Output `
    --checkpoint (Join-Path $Workspace "outputs\segmentation_pretrain_stable\best.pt") `
    --manifest (Join-Path $Workspace "outputs\manifests\target_59_idh_hgt.csv") `
    --seeds 2026,2027,2028,2029,2030 `
    --epochs 40 `
    --patience 8 `
    --resize 64 `
    --batch-size 1 `
    --workers 0 `
    --hidden-dim 64 `
    --dropout 0.35 `
    --lr 2e-5 `
    --weight-decay 1e-4 `
    --grad-clip 1.0 `
    --cache-images `
    --log-every 5 `
    1>> $Log 2>> $Err

"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] runner finished. exit=$LASTEXITCODE" | Out-File -FilePath $RunnerLog -Append -Encoding utf8
