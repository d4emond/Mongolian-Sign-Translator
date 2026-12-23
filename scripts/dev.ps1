# Windows PowerShell entry point: sets up .venv on first run, then starts the studio.
# Arguments pass through to handtracker:
#   .\scripts\dev.ps1
#   .\scripts\dev.ps1 studio --camera 1
#   .\scripts\dev.ps1 controller --max-hands 1
# If scripts are blocked:  powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$venvPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$supported = 'import sys; sys.exit(sys.version_info[:2] < (3, 10))'

function Test-Python([string]$Exe, [string[]]$Prefix) {
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $false }
    & $Exe @Prefix -c $supported
    return ($LASTEXITCODE -eq 0)
}

if (Test-Path '.venv') {
    if (-not ((Test-Path $venvPython) -and (Test-Python $venvPython @()))) {
        Write-Error '.venv exists but has no working Python 3.10+. Delete the .venv folder and run this again.'
    }
} else {
    if (Test-Python 'py' @('-3')) { $exe = 'py'; $prefix = @('-3') }
    elseif (Test-Python 'python' @()) { $exe = 'python'; $prefix = @() }
    else { Write-Error 'Need Python 3.10 or newer (https://www.python.org/downloads/).' }
    Write-Host '[dev] creating .venv'
    & $exe @prefix -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$check = 'import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in (''handtracker'', ''cv2'', ''numpy'', ''PIL'', ''yaml'')))'
& $venvPython -c $check
if ($LASTEXITCODE -ne 0) {
    Write-Host '[dev] installing dependencies'
    & $venvPython -m pip install -q -e '.[dev]'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($args.Count -eq 0) { $rest = @('studio') } else { $rest = $args }
& $venvPython -m handtracker @rest
exit $LASTEXITCODE
