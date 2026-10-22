# Windows x64: no preinstalled Python or uv required.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$projectRoot = $PSScriptRoot
$uvVersion = '0.12.23'
$toolsDir = Join-Path $projectRoot '.tools'
$uvDir = Join-Path $toolsDir "uv-$uvVersion"
$uvExe = Join-Path $uvDir 'uv.exe'

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
    throw 'Dieses Setup unterstützt Windows x64. Für andere Plattformen siehe README.'
}

New-Item -ItemType Directory -Path $toolsDir -Force | Out-Null
if (-not (Test-Path -LiteralPath $uvExe)) {
    # Download the pinned PyPI wheel as a ZIP. It contains a standalone uv.exe.
    # Verify its published SHA256 before extracting or running anything.
    $metadata = Invoke-RestMethod -Uri "https://pypi.org/pypi/uv/$uvVersion/json"
    $wheel = @($metadata.urls | Where-Object { $_.filename -eq "uv-$uvVersion-py3-none-win_amd64.whl" })
    if ($wheel.Count -ne 1) { throw 'Das erwartete uv-Wheel wurde nicht gefunden.' }
    $archive = Join-Path $toolsDir "uv-$uvVersion.zip"
    Invoke-WebRequest -UseBasicParsing -Uri $wheel[0].url -OutFile $archive
    $actualHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $wheel[0].digests.sha256) { throw 'SHA256-Prüfung für uv fehlgeschlagen.' }
    Expand-Archive -LiteralPath $archive -DestinationPath $uvDir -Force
    $binary = @(Get-ChildItem -LiteralPath $uvDir -Recurse -Filter uv.exe)
    if ($binary.Count -ne 1) { throw 'uv.exe fehlt im heruntergeladenen Wheel.' }
    Move-Item -LiteralPath $binary[0].FullName -Destination $uvExe
    Remove-Item -LiteralPath $archive
}

$reportedVersion = & $uvExe --version
if ($LASTEXITCODE -ne 0 -or $reportedVersion -notmatch ('^uv ' + [regex]::Escape($uvVersion) + '( |$)')) {
    throw "Unerwartete uv-Version: $reportedVersion"
}

# All downloaded runtimes, packages and the venv stay inside this checkout.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot '.python'
$env:UV_CACHE_DIR = Join-Path $projectRoot '.cache\uv'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $projectRoot '.venv'
$env:UV_PYTHON_PREFERENCE = 'only-managed'

Push-Location $projectRoot
try {
    & $uvExe python install 3.11.17 --no-bin
    if ($LASTEXITCODE -ne 0) { throw 'Python-Installation fehlgeschlagen.' }
    # --locked refuses to silently resolve different package versions.
    & $uvExe sync --locked
    if ($LASTEXITCODE -ne 0) { throw 'Installation aus uv.lock fehlgeschlagen.' }
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') --version
    if ($LASTEXITCODE -ne 0) { throw 'Python konnte nicht gestartet werden.' }
    Write-Host 'Setup abgeschlossen. Start: .\.venv\Scripts\python.exe src/search.py --help'
}
finally {
    Pop-Location
}
