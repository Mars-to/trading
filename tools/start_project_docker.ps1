$ErrorActionPreference = "Stop"

$DockerExe = "C:\Program Files\Docker\Docker\resources\bin\docker.exe"
$DockerDesktopExe = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path $DockerExe)) {
    throw "Docker CLI not found at $DockerExe"
}

if (-not (Get-Process -Name "Docker Desktop" -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath $DockerDesktopExe -WindowStyle Hidden
}

Write-Host "Waiting for Docker engine..."
$deadline = (Get-Date).AddMinutes(5)
do {
    try {
        & $DockerExe info *> $null
        if ($LASTEXITCODE -eq 0) {
            break
        }
    }
    catch {
        Start-Sleep -Seconds 5
    }
    Start-Sleep -Seconds 5
} while ((Get-Date) -lt $deadline)

& $DockerExe info *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Docker engine is still not ready. Open Docker Desktop and check the WSL/engine error message."
}

Set-Location $ProjectRoot
& $DockerExe compose up --build
