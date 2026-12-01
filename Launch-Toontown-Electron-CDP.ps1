param(
    [Parameter(Mandatory = $true)]
    [string]$ElectronPath,
    [int]$Port = 9222
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $ElectronPath)) {
    throw "Toontown: Anywhere executable not found: $ElectronPath"
}

# Close the existing app first so Electron's single-instance lock does not
# discard the debugging flags passed to a second launch.
$ProcessName = [System.IO.Path]::GetFileNameWithoutExtension($ElectronPath)
$Existing = Get-Process -Name $ProcessName -ErrorAction SilentlyContinue
if ($Existing) {
    throw "Close the existing Toontown: Anywhere window, then run this script again."
}

$Arguments = @(
    "--remote-debugging-port=$Port",
    "--remote-debugging-address=127.0.0.1"
)
Start-Process -FilePath $ElectronPath -ArgumentList $Arguments
Write-Host "Started Toontown: Anywhere with Chromium remote debugging."
Write-Host "CDP endpoint: http://127.0.0.1:$Port"
Write-Host "AutoTask browser mode can now attach to this Electron client."
