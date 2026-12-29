$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Run = Join-Path $Root 'outputs\paper_20261002_225521'
$Out = Join-Path $Run 'notion_summary'
New-Item -ItemType Directory -Force -Path $Out | Out-Null

function New-Brush([string]$Hex) {
    New-Object System.Drawing.SolidBrush ([System.Drawing.ColorTranslator]::FromHtml($Hex))
}

function Save-SelectionHeatmap {
    $data = Import-Csv (Join-Path $Run 'region_selection\region_gene_rankings.csv') |
        Where-Object experiment -eq 'hybrid_C_region_top40'
    $regions = @('core', 'edema', 'enhancing')
    $regionLabels = @('Core', 'Edema', 'Enhancing')
    $genes = [System.Collections.Generic.List[string]]::new()
    foreach ($region in $regions) {
        $data | Where-Object region -eq $region |
            Sort-Object {[double]$_.selection_frequency} -Descending |
            Select-Object -First 7 | ForEach-Object {
                if (-not $genes.Contains($_.gene)) { $genes.Add($_.gene) }
            }
    }

    $width = 2800; $height = 760; $left = 230; $top = 160; $right = 180; $bottom = 190
    $plotW = $width - $left - $right; $plotH = $height - $top - $bottom
    $cellW = $plotW / $genes.Count; $cellH = $plotH / $regions.Count
    $bmp = New-Object System.Drawing.Bitmap($width, $height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAliasGridFit'; $g.Clear([System.Drawing.Color]::White)
    $titleFont = New-Object System.Drawing.Font('Arial', 28, [System.Drawing.FontStyle]::Bold)
    $axisFont = New-Object System.Drawing.Font('Arial', 20)
    $cellFont = New-Object System.Drawing.Font('Arial', 15, [System.Drawing.FontStyle]::Bold)
    $titleBrush = New-Brush '#202124'; $borderPen = New-Object System.Drawing.Pen([System.Drawing.Color]::White, 2)
    $g.DrawString('Top-40 model: region-specific gene selection frequency', $titleFont, $titleBrush, 40, 35)

    for ($r = 0; $r -lt $regions.Count; $r++) {
        $g.DrawString($regionLabels[$r], $axisFont, $titleBrush, 45, [float]($top + $r*$cellH + $cellH/2 - 14))
        for ($c = 0; $c -lt $genes.Count; $c++) {
            $row = $data | Where-Object { $_.region -eq $regions[$r] -and $_.gene -eq $genes[$c] } | Select-Object -First 1
            $v = if ($row) { 100 * [double]$row.selection_frequency } else { 0 }
            $t = [Math]::Max(0, [Math]::Min(1, ($v - 25) / 40))
            $red = [int](255 - 210*$t); $green = [int](247 - 95*$t); $blue = [int](188 - 40*$t)
            $brush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb($red,$green,$blue))
            $x=[float]($left+$c*$cellW); $y=[float]($top+$r*$cellH)
            $rect=New-Object System.Drawing.RectangleF($x,$y,[float]$cellW,[float]$cellH)
            $g.FillRectangle($brush,$rect); $g.DrawRectangle($borderPen,$x,$y,[float]$cellW,[float]$cellH)
            $textBrush = if ($v -ge 48) { [System.Drawing.Brushes]::White } else { [System.Drawing.Brushes]::Black }
            $label = ('{0:N0}%' -f $v); $size=$g.MeasureString($label,$cellFont)
            $g.DrawString($label,$cellFont,$textBrush,[float]($x+$cellW/2-$size.Width/2),[float]($y+$cellH/2-$size.Height/2))
            $brush.Dispose()
        }
    }
    for ($c=0; $c -lt $genes.Count; $c++) {
        $state=$g.Save(); $g.TranslateTransform([float]($left+$c*$cellW+$cellW/2),[float]($top+$plotH+25)); $g.RotateTransform(45)
        $g.DrawString($genes[$c],$axisFont,$titleBrush,0,0); $g.Restore($state)
    }
    $bmp.Save((Join-Path $Out 'top40_region_gene_selection_frequency.png'),[System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
}

function Save-PerformancePlot {
    $baseline=Import-Csv (Join-Path $Run 'baselines\summary.csv')
    $sparse=Import-Csv (Join-Path $Run 'hybrid_sparse\summary.csv')
    $region=Import-Csv (Join-Path $Run 'region_selection\summary.csv')
    $rows=@(
        @{Label='Genomics only LR'; Mean=[double](($baseline|Where-Object experiment -eq 'genomic_only_lr').auc_mean); Std=[double](($baseline|Where-Object experiment -eq 'genomic_only_lr').auc_std); Color='#9AA0A6'},
        @{Label='MRI only LR'; Mean=[double](($baseline|Where-Object experiment -eq 'mri_only_lr').auc_mean); Std=[double](($baseline|Where-Object experiment -eq 'mri_only_lr').auc_std); Color='#5B8FF9'},
        @{Label='Early fusion LR'; Mean=[double](($baseline|Where-Object experiment -eq 'early_fusion_lr').auc_mean); Std=[double](($baseline|Where-Object experiment -eq 'early_fusion_lr').auc_std); Color='#2CA02C'},
        @{Label='Hybrid entmax15'; Mean=[double](($sparse|Where-Object {$_.method -eq 'entmax15' -and $_.metric -eq 'auc'}).mean); Std=[double](($sparse|Where-Object {$_.method -eq 'entmax15' -and $_.metric -eq 'auc'}).std); Color='#F6BD16'},
        @{Label='Hybrid all interactions'; Mean=[double](($region|Where-Object {$_.experiment -eq 'hybrid_C_base_all' -and $_.metric -eq 'auc'}).mean); Std=[double](($region|Where-Object {$_.experiment -eq 'hybrid_C_base_all' -and $_.metric -eq 'auc'}).std); Color='#9270CA'},
        @{Label='Hybrid Top-40'; Mean=[double](($region|Where-Object {$_.experiment -eq 'hybrid_C_region_top40' -and $_.metric -eq 'auc'}).mean); Std=[double](($region|Where-Object {$_.experiment -eq 'hybrid_C_region_top40' -and $_.metric -eq 'auc'}).std); Color='#E8684A'}
    )
    $width=1800; $height=1050; $left=440; $right=130; $top=150; $bottom=110; $min=0.68; $max=0.92
    $plotW=$width-$left-$right; $plotH=$height-$top-$bottom; $rowH=$plotH/$rows.Count
    $bmp=New-Object System.Drawing.Bitmap($width,$height); $g=[System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode='AntiAlias'; $g.TextRenderingHint='AntiAliasGridFit'; $g.Clear([System.Drawing.Color]::White)
    $titleFont=New-Object System.Drawing.Font('Arial',28,[System.Drawing.FontStyle]::Bold); $font=New-Object System.Drawing.Font('Arial',20); $small=New-Object System.Drawing.Font('Arial',16)
    $dark=New-Brush '#202124'; $gridPen=New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(220,220,220),2)
    $g.DrawString('IDH prediction performance', $titleFont, $dark, 45, 35)
    foreach($tick in @(0.70,0.75,0.80,0.85,0.90)) {
        $x=$left+($tick-$min)/($max-$min)*$plotW; $g.DrawLine($gridPen,[float]$x,$top,[float]$x,[float]($top+$plotH)); $g.DrawString(('{0:N2}' -f $tick),$small,$dark,[float]($x-25),[float]($top+$plotH+20))
    }
    for($i=0;$i -lt $rows.Count;$i++) {
        $row=$rows[$i]; $y=$top+$i*$rowH+$rowH*0.18; $barH=$rowH*0.64
        $g.DrawString($row.Label,$font,$dark,35,[float]($y+$barH/2-15))
        $x0=$left; $x1=$left+($row.Mean-$min)/($max-$min)*$plotW
        $brush=New-Brush $row.Color; $g.FillRectangle($brush,[float]$x0,[float]$y,[float]($x1-$x0),[float]$barH)
        $err=$row.Std/($max-$min)*$plotW; $mid=$y+$barH/2; $pen=New-Object System.Drawing.Pen([System.Drawing.Color]::Black,3)
        $g.DrawLine($pen,[float]($x1-$err),[float]$mid,[float]($x1+$err),[float]$mid); $g.DrawLine($pen,[float]($x1-$err),[float]($mid-10),[float]($x1-$err),[float]($mid+10)); $g.DrawLine($pen,[float]($x1+$err),[float]($mid-10),[float]($x1+$err),[float]($mid+10))
        $g.DrawString(('{0:N3}' -f $row.Mean),$small,$dark,[float]($x1+12),[float]($mid-14)); $brush.Dispose(); $pen.Dispose()
    }
    $g.DrawString('Mean ROC-AUC across five seeds (error bars: SD)',$font,$dark,[float]($left+250),[float]($height-55))
    $bmp.Save((Join-Path $Out 'model_auc_comparison.png'),[System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
}

Save-SelectionHeatmap
Save-PerformancePlot
