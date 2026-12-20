param([int]$Port = 7860, [ValidateSet('auto','rtmw','mediapipe')][string]$Provider = 'auto', [switch]$ApiOnly, [switch]$Doctor, [switch]$Benchmark, [switch]$Test)
$ErrorActionPreference = 'Stop'

# Compatibility entry point. app.py handles application and pose runtime selection.
$candidates = @($env:SMA_PYTHON)
if ($env:CONDA_PREFIX) { $candidates += Join-Path $env:CONDA_PREFIX 'python.exe' }
$candidates += Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$candidates += $env:CONDA_PYTHON_EXE
$candidates += (Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Path
$conda = Get-Command conda -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($conda) { $candidates += Join-Path (Split-Path (Split-Path $conda.Path)) 'python.exe' }

$launcher = $null
foreach ($candidate in ($candidates | Select-Object -Unique)) {
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        & $candidate -c "import sys; sys.exit(sys.version_info < (3, 10))"
        if ($LASTEXITCODE -eq 0) { $launcher = $candidate; break }
    }
}
if (!$launcher) { throw 'Run python app.py from a Python 3.10+ environment.' }

$action = if ($Benchmark) { 'benchmark' } elseif ($Test) { 'test' } elseif ($Doctor) { 'doctor' } else { 'serve' }
$launchArgs = @((Join-Path $PSScriptRoot 'app.py'), $action, '--port', $Port)
if ($Provider -ne 'auto') { $launchArgs += @('--provider', $Provider) }
if ($ApiOnly) { $launchArgs += '--api-only' }
& $launcher @launchArgs
exit $LASTEXITCODE

