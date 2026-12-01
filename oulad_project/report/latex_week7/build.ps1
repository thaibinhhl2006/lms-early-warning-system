param([string]$SourceDirectory = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
$reportRoot = (Resolve-Path -LiteralPath $SourceDirectory).Path
$portable = Join-Path $PSScriptRoot '..\..\..\.venv\tex-toolchain\TinyTeX\bin\windows\pdflatex.exe'
$command = Get-Command pdflatex -ErrorAction SilentlyContinue
if ($command) { $engine = $command.Source }
elseif (Test-Path -LiteralPath $portable) {
    $engine = (Resolve-Path -LiteralPath $portable).Path
    $toolRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\.venv\tex-toolchain')).Path
    $env:TEXMFVAR = Join-Path $toolRoot 'local-var'
    $env:TEXMFCONFIG = Join-Path $toolRoot 'local-config'
    $env:TEXMFHOME = Join-Path $toolRoot 'local-home'
}
else { throw 'Can pdfLaTeX hoac upload ZIP len Overleaf va chon pdfLaTeX.' }
$env:PATH = (Split-Path -Parent $engine) + [IO.Path]::PathSeparator + $env:PATH
Push-Location -LiteralPath $reportRoot
try {
    New-Item -ItemType Directory -Path output -Force | Out-Null
    foreach ($pass in 1..3) {
        $logPath = Join-Path $reportRoot "output\pass_$pass.txt"
        & $engine -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=output main.tex 2>&1 | Out-File -LiteralPath $logPath -Encoding utf8
        if ($LASTEXITCODE -ne 0) {
            Get-Content -LiteralPath $logPath -Tail 24
            throw "pdfLaTeX pass $pass failed."
        }
        Write-Output "pdfLaTeX pass $pass OK"
    }
    Copy-Item -LiteralPath 'output\main.pdf' -Destination 'output\OULAD_Week7_Report.pdf'
    Write-Output 'PDF: output/OULAD_Week7_Report.pdf'
}
finally { Pop-Location }
