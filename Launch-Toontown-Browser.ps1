param(
    [int]$Port = 9222,
    [string]$Url = "https://toontown.puffsco.com/play/?install=0"
)

$ErrorActionPreference = "Stop"
$Candidates = @(
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
    "$env:ProgramFiles(x86)\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe",
    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles(x86)\Microsoft\Edge\Application\msedge.exe"
)
$Browser = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Browser) {
    throw "Chrome or Edge was not found. Install either browser or edit this script with its executable path."
}

# Use an isolated profile so CDP does not attach to the user's everyday browser.
# The debugging listener is explicitly loopback-only; do not expose this port
# to a LAN or the public internet.
$Profile = Join-Path $PSScriptRoot "Toontown-CDP-Profile"
$Arguments = @(
    "--remote-debugging-port=$Port",
    "--remote-debugging-address=127.0.0.1",
    "--user-data-dir=$Profile",
    "--no-first-run",
    "--no-default-browser-check",
    $Url
)
Start-Process -FilePath $Browser -ArgumentList $Arguments
Write-Host "Started Toontown browser at $Url"
Write-Host "CDP endpoint: http://127.0.0.1:$Port"
Write-Host "Log in to Toontown, then launch AutoTask with browser mode."
