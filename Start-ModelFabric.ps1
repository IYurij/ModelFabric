[CmdletBinding()]
param([ValidateRange(1,65535)][int]$Port = 8790, [switch]$CpuOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Program $Arguments" }
}

foreach ($program in 'python','node','npm.cmd','ffmpeg','ffprobe') {
    if (-not (Get-Command $program -ErrorAction SilentlyContinue)) { throw "Missing prerequisite: $program. See README.md." }
}
$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    Invoke-Checked 'python' @('-c','import sys; assert sys.version_info[:2] == (3,13), "Python 3.13 required"')
    Invoke-Checked 'python' @('-m','venv','.venv')
}
$variant = 'cpu'
if (-not $CpuOnly -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $capabilities = @(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
    # Blackwell GPUs (compute capability 10+) require the CUDA 13 build.
    $variant = if ($capabilities -match '^\s*[1-9]\d+\.\d+\s*$') { 'cu130' } else { 'cu126' }
}
$dependencyHash = (Get-FileHash 'requirements.txt').Hash + $variant
$pythonStamp = Join-Path $PSScriptRoot '.venv\fabric-dependencies.txt'
if ((Get-Content -LiteralPath $pythonStamp -ErrorAction SilentlyContinue) -ne $dependencyHash) {
    $torchWheels = @(Get-Content 'requirements.txt' | Where-Object { $_ -match '^(torch|torchvision)==' } | ForEach-Object { "$_+$variant" })
    Invoke-Checked $pythonExe (@('-m','pip','install','--no-deps','--index-url',"https://download.pytorch.org/whl/$variant") + $torchWheels)
    Invoke-Checked $pythonExe @('-m','pip','install','-r','requirements.txt')
    Invoke-Checked $pythonExe @('-m','pip','check')
    Set-Content -LiteralPath $pythonStamp -Value $dependencyHash
}
$jsHash = (Get-FileHash 'package-lock.json').Hash
$jsStamp = Join-Path $PSScriptRoot 'node_modules\fabric-dependencies.txt'
if ((Get-Content -LiteralPath $jsStamp -ErrorAction SilentlyContinue) -ne $jsHash) {
    Invoke-Checked 'npm.cmd' @('ci','--no-audit','--no-fund')
    Set-Content -LiteralPath $jsStamp -Value $jsHash
}
Invoke-Checked 'npm.cmd' @('run','build')
Write-Host "ModelFabric: http://127.0.0.1:$Port"
Invoke-Checked $pythonExe @('-m','uvicorn','fabric.api:app','--host','127.0.0.1','--port',"$Port")

