$ErrorActionPreference = "Stop"

$LogPath = Join-Path (Split-Path -Parent $PSScriptRoot) "docker-wsl-fix.log"
Start-Transcript -Path $LogPath -Append

try {
    Write-Host "Checking administrator privileges..."
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "This script must be run from an elevated PowerShell window."
    }

    Write-Host "Enabling Windows features required by Docker Desktop..."
    dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
    dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart

    Write-Host "Setting the hypervisor to launch automatically..."
    bcdedit /set hypervisorlaunchtype auto

    Write-Host "Setting WSL 2 as the default version..."
    wsl --set-default-version 2

    Write-Host "Current WSL distributions:"
    wsl --list --verbose

    Write-Host "Installing Ubuntu if no Linux distribution exists..."
    $listOutput = wsl --list --quiet 2>$null
    if (-not $listOutput) {
        wsl --install -d Ubuntu
    }

    Write-Host ""
    Write-Host "Docker/WSL repair commands completed."
    Write-Host "Restart Windows if DISM enabled any feature or WSL still reports no distribution."
    Write-Host "After restart, open Docker Desktop and run: docker info"
}
finally {
    Stop-Transcript
}
