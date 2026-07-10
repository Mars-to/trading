$ErrorActionPreference = "Stop"

Write-Host "Enabling Windows features required by Docker Desktop..."
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart

Write-Host "Setting WSL 2 as the default version..."
wsl --set-default-version 2

Write-Host "Installing Ubuntu if no Linux distribution exists..."
$listOutput = wsl --list --quiet 2>$null
if (-not $listOutput) {
    wsl --install -d Ubuntu --no-launch
}

Write-Host ""
Write-Host "Done. If Windows asks for restart, restart the computer, then open Docker Desktop again."
Write-Host "After restart, run: docker info"
