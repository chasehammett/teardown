# Teardown installer for Windows (PowerShell). Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$py = (Get-Command py -ErrorAction SilentlyContinue)
if ($py) { $PY = "py -3" } else { $PY = "python" }

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  Write-Host "!! ffmpeg not found. Install it with: winget install Gyan.FFmpeg   (then reopen PowerShell)"
}

Invoke-Expression "$PY -m venv .venv"
& .\.venv\Scripts\python.exe -m pip install -U pip wheel
& .\.venv\Scripts\pip.exe install -e ".[all]"
& .\.venv\Scripts\pip.exe install --no-deps "basic-pitch>=0.4"

& .\.venv\Scripts\python.exe -c "from teardown.server import capabilities; c=capabilities(); [print(('ok      ' if c[k] else 'MISSING ')+k) for k in ('demucs','basic_pitch','url_import','ffmpeg')]; print('device:', c['device'])"

Write-Host ""
Write-Host "Done. Start it with:"
Write-Host "  .\.venv\Scripts\teardown.exe serve"
Write-Host "Then open http://127.0.0.1:8765"
