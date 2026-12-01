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
function Invoke-Python([string[]]$PythonArgs) {
    $launcher = $Python.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    $launcherArgs = @()
    if ($launcher.Count -gt 1) { $launcherArgs = @($launcher | Select-Object -Skip 1) }
    & $launcher[0] @launcherArgs @PythonArgs
    if ($LASTEXITCODE -ne 0) { throw "Python command failed ($LASTEXITCODE): $PythonArgs" }
}
if ($Clean) { Remove-Item -Recurse -Force .venv, build, dist -ErrorAction SilentlyContinue }
if (-not (Test-Path ".venv\Scripts\python.exe")) { Invoke-Python @("-m", "venv", ".venv") }
$Py = Join-Path $Root ".venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip wheel
if ($LASTEXITCODE -ne 0) { throw "pip bootstrap failed" }
& $Py -m pip install -r requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
if ($Profile -eq "nvidia") {
    & $Py -m pip uninstall -y onnxruntime
    & $Py -m pip install --upgrade onnxruntime-gpu
    if ($LASTEXITCODE -ne 0) { throw "Could not install onnxruntime-gpu" }
} else {
    & $Py -m pip uninstall -y onnxruntime-gpu
    & $Py -m pip install --upgrade onnxruntime
    if ($LASTEXITCODE -ne 0) { throw "Could not install CPU onnxruntime" }
}

# Compile the complete application source. The repository's full unittest
# discovery currently has unrelated baseline failures (missing
# corridor_geometry, optional Panda3D extraction imports and OCR fixture
# failures); don't misrepresent those as a packaging check or silently ship a
# false green test-suite result.
& $Py -m compileall -q ttbot tools navigate_mission.py
if ($LASTEXITCODE -ne 0) { throw "Python source compilation failed" }

# Focused platform-neutral tests for the iPhone capture/input bridge.
& $Py -m unittest tests.test_ios_backends
if ($LASTEXITCODE -ne 0) { throw "iOS bridge adapter tests failed" }

& $Py -m PyInstaller --noconfirm --clean toontown-autotask.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
$Out = Join-Path $Root "dist\ToontownAutoTask"
$Launcher = Join-Path $Out "portable_launcher.exe"
if (-not (Test-Path $Launcher)) { throw "Portable launcher was not produced" }
& $Launcher --check
if ($LASTEXITCODE -ne 0) { throw "Packaged launcher preflight failed" }

Copy-Item README.md, requirements.txt -Destination $Out -ErrorAction SilentlyContinue
if (Test-Path LICENSE) { Copy-Item LICENSE -Destination $Out }
Copy-Item INSTALL-WINDOWS.md, Launch-AutoTask.bat -Destination $Out
@"
Build profile: $Profile
Built: $(Get-Date -Format o)
Python: $(& $Py --version 2>&1)
Client target: Toontown: Anywhere Windows Electron release (v1.3.2+)
Validation: compileall + iOS bridge unit tests + packaged launcher preflight
Full unit suite: not run (known baseline failures; see build workflow notes)
"@ | Set-Content (Join-Path $Out "BUILD-INFO.txt") -Encoding UTF8
$Zip = Join-Path $Root "dist\ToontownAutoTask-Windows-$Profile.zip"
if (Test-Path $Zip) { Remove-Item $Zip -Force }
Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $Zip -CompressionLevel Optimal
Write-Host ""
Write-Host "Portable build staged at: $Out"
Write-Host "Portable archive: $Zip"
Write-Host "Run Launch-AutoTask.bat on the target Windows PC."
