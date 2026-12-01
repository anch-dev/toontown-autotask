# Windows portable release (NVIDIA)

## What this build is

The portable release is a Windows x64 **onedir** application, packaged as a ZIP.
It keeps model/data files and native inference libraries as ordinary files;
this is more reliable for PaddleOCR, OpenCV, ONNX Runtime and Windows capture
than a single-file executable.

## Build machine

- Windows 10/11 x64
- Python 3.11 x64 available as `py -3.11`
- Git and PowerShell 5.1+
- NVIDIA GPU and a current NVIDIA display driver for GPU inference
- Internet access during the first build to download Python wheels

From the repository root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\tools\build_windows_portable.ps1 -Profile nvidia
```

For a clean rebuild:

```powershell
.\tools\build_windows_portable.ps1 -Profile nvidia -Clean
```

Output:
- `dist/ToontownAutoTask/` — staged portable folder
- `dist/ToontownAutoTask-Windows-nvidia.zip` — distributable archive

## Run

1. Extract the entire ZIP to a writable folder (do not run from inside the ZIP).
2. Keep the folder structure intact; do not move the `assets` or `data` folders.
3. Start Toontown Rewritten and log into the toon you intend to automate.
4. Run `Launch-AutoTask.bat`.
5. Keep the game window available and follow the bot's console/dashboard prompts.
6. Use the bot's normal stop key / Ctrl+C to stop. Do not terminate it while it is
   holding movement keys unless it is unresponsive.

The application does not include Toontown Rewritten, game credentials, account
data, or a game client. It operates the locally installed game client.

## NVIDIA runtime notes

The NVIDIA profile installs `onnxruntime-gpu`. GPU execution also depends on
a compatible NVIDIA driver and the CUDA/cuDNN runtime expected by the selected
ONNX Runtime wheel. The launcher reports whether
`CUDAExecutionProvider` is visible. A warning means inference may fall back
or fail depending on the model path; it is not proof that CUDA is configured.

## Troubleshooting

- **Missing DLL / import error:** rebuild in a fresh Python 3.11 x64 environment
  and retain the full onedir output.
- **CUDA provider missing:** update the NVIDIA driver and install the CUDA/cuDNN
  runtime compatible with the installed ONNX Runtime version.
- **Missing model/data:** restore the complete extracted folder; never copy only
  the EXE.
- **Windows capture permission / blank frames:** verify the game is running in
  a normal interactive desktop session. Do not run the bot as a Windows service.
- **False game window detection:** close duplicate Toontown clients and check
  the window title expected by the current capture backend.

## Release gate

A successful PyInstaller command is not by itself a verified release. Before
calling a ZIP deployable, validate on a clean Windows 10/11 x64 machine:

- launcher's diagnostics pass;
- model files load and NVIDIA provider is active;
- Toontown window is detected and captured;
- dashboard starts and can be stopped safely;
- one short, supervised task completes without stuck input;
- full unit suite passes in the source environment.

This repository's live client behavior cannot be proven by an offline CI build.
