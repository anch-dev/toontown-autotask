[CmdletBinding()]
param(
    [ValidateSet("nvidia", "cpu")]
    [string]$Profile = "nvidia",
    [string]$Python = "py -3.11",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

function Invoke-Python([string[]]$Args) {
    $launcher = $Python.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $launcher[0] @($launcher | Select-Object -Skip 1) @Args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed ($LASTEXITCODE): $Args" }
}

if ($Clean) {
    Remove-Item -Recurse -Force .venv, build, dist -ErrorAction SilentlyContinue
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Python @("-m", "venv", ".venv")
}
$Py = Join-Path $Root ".venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip wheel
if ($LASTEXITCODE -ne 0) { throw "pip bootstrap failed" }

if ($Profile -eq "nvidia") {
    & $Py -m pip install --upgrade onnxruntime-gpu
    if ($LASTEXITCODE -ne 0) { throw "Could not install onnxruntime-gpu" }
} else {
    & $Py -m pip uninstall -y onnxruntime-gpu
    & $Py -m pip install --upgrade onnxruntime
    if ($LASTEXITCODE -ne 0) { throw "Could not install CPU onnxruntime" }
}

& $Py -m pip install -r requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }

& $Py -m PyInstaller --noconfirm --clean toontown-autotask.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

$Out = Join-Path $Root "dist\ToontownAutoTask"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Copy-Item README.md, LICENSE, requirements.txt -Destination $Out -ErrorAction SilentlyContinue
Copy-Item INSTALL-WINDOWS.md -Destination $Out
Copy-Item Launch-AutoTask.bat -Destination $Out
@"
Build profile: $Profile
Built: $(Get-Date -Format o)
Python: $(& $Py --version 2>&1)
"@ | Set-Content (Join-Path $Out "BUILD-INFO.txt") -Encoding UTF8

$Zip = Join-Path $Root "dist\ToontownAutoTask-Windows-$Profile.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }
Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip -CompressionLevel Optimal
Write-Host ""
Write-Host "Portable build staged at: $Out"
Write-Host "Portable archive: $Zip"
Write-Host "Run Launch-AutoTask.bat on the target Windows PC."
