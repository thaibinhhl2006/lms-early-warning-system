param([string]$SourceDirectory = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
$reportDirectory = (Resolve-Path -LiteralPath $SourceDirectory).Path
$portableEngine = Join-Path $PSScriptRoot '..\..\..\.venv\tex-toolchain\TinyTeX\bin\windows\pdflatex.exe'
$installedEngine = Get-Command pdflatex -ErrorAction SilentlyContinue
if ($installedEngine) { $latexEngine = $installedEngine.Source }
elseif (Test-Path -LiteralPath $portableEngine) {
    $latexEngine = (Resolve-Path -LiteralPath $portableEngine).Path
    $toolDirectory = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..\.venv\tex-toolchain')).Path
    $env:TEXMFVAR = Join-Path $toolDirectory 'local-var'
    $env:TEXMFCONFIG = Join-Path $toolDirectory 'local-config'
    $env:TEXMFHOME = Join-Path $toolDirectory 'local-home'
}
else { throw 'Can pdfLaTeX hoac upload ZIP len Overleaf, chon compiler pdfLaTeX.' }
$env:PATH = (Split-Path -Parent $latexEngine) + [IO.Path]::PathSeparator + $env:PATH
Push-Location -LiteralPath $reportDirectory
try {
    New-Item -ItemType Directory -Path output -Force | Out-Null
    foreach ($documentName in @('main','speaker_notes')) {
        foreach ($passNumber in 1..2) {
            $logFile = Join-Path $reportDirectory "output\${documentName}_pass_${passNumber}.txt"
            & $latexEngine -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=output "$documentName.tex" 2>&1 | Out-File -LiteralPath $logFile -Encoding utf8
            if ($LASTEXITCODE -ne 0) {
                Get-Content -LiteralPath $logFile -Tail 30
                throw "pdfLaTeX failed: $documentName pass $passNumber"
            }
            Write-Output "pdfLaTeX OK: $documentName pass $passNumber"
        }
    }
}
finally { Pop-Location }
