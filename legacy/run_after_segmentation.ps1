$ErrorActionPreference = "Stop"

$Workspace = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Workspace

$Python = "C:\Users\user\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$env:PYTHONPATH = (Resolve-Path ".venv\Lib\site-packages").Path

$SegMetrics = Join-Path $Workspace "outputs\segmentation_pretrain\metrics.jsonl"
$PipelineLog = Join-Path $Workspace "outputs\segmentation_pretrain\after_segmentation_pipeline.log"
$PipelineErr = Join-Path $Workspace "outputs\segmentation_pretrain\after_segmentation_pipeline.err.log"

function Write-PipelineLog($Message) {
    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $PipelineLog -Value "[$Timestamp] $Message"
}

Write-PipelineLog "Waiting for segmentation epoch >= 100."

while ($true) {
    if (Test-Path $SegMetrics) {
        $LastEpochLine = Get-Content $SegMetrics -Tail 1
        if ($LastEpochLine) {
            try {
                $LastEpoch = ($LastEpochLine | ConvertFrom-Json).epoch
                Write-PipelineLog "Last segmentation epoch: $LastEpoch"
                if ($LastEpoch -ge 100) {
                    break
                }
            } catch {
                Write-PipelineLog "Could not parse metrics tail yet."
            }
        }
    }
    Start-Sleep -Seconds 60
}

Write-PipelineLog "Segmentation reached target. Extracting MRI nodes from last.pt."
& $Python extract_mri_nodes.py --checkpoint outputs\segmentation_pretrain\last.pt --output outputs\mri_nodes_epoch100_last 1>> $PipelineLog 2>> $PipelineErr

Write-PipelineLog "Running HGT 5-fold using epoch100-last MRI nodes."
& $Python train_hgt_idh.py --epochs 120 --output outputs\hgt_idh_5fold_epoch100_last --mri-nodes-dir outputs\mri_nodes_epoch100_last --batch-size 8 --log-every 10 1>> $PipelineLog 2>> $PipelineErr

Write-PipelineLog "Pipeline complete."
