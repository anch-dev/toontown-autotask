# Windows portable release (NVIDIA) — Toontown: Anywhere

## Compatibility target

This build targets the **Windows desktop release of [Toontown: Anywhere](https://github.com/lPuffyy/toontown-anywhere/releases), v1.3.2 or later**.

Toontown: Anywhere's Windows app is an Electron wrapper around its browser/WebAssembly client. The game itself is downloaded and cached by the client after sign-in; the game files are **not** stored in the Electron installation folder. AutoTask therefore does not look for Panda3D game files inside the TTAnywhere install.

The integration defaults are specific to this client:

- Window title: `Toontown: Anywhere` (the Electron window title in the Windows release).
- Recommended capture: Chromium DevTools Protocol (CDP), reading the game tab viewport. WGC remains available for native-window fallback testing.
- Recommended input: Playwright keyboard/mouse events routed through the same CDP tab. Native WGC/foreground capture remains available for fallback testing; posted Win32 messages are not assumed to work through Electron/Chromium.
- The AutoTask navigation graphs, OCR templates and ONNX models are bundled with AutoTask, separately from the TTAnywhere app.
- The NVIDIA profile accelerates AutoTask's ONNX model inference. It is separate from Electron's WebGL rendering, which uses the normal NVIDIA graphics driver.

This is an integration target, not a claim that every bot workflow has been live-validated against the changing web client. UI recognition, F1 coordinate-panel behavior, key bindings and task-book flows must pass the live smoke test below before the ZIP is called production-ready.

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
.\\tools\\build_windows_portable.ps1 -Profile nvidia
```

For a clean rebuild:

```powershell
.\\tools\\build_windows_portable.ps1 -Profile nvidia -Clean
```

Output:
- `dist/ToontownAutoTask/` — staged portable folder
- `dist/ToontownAutoTask-Windows-nvidia.zip` — distributable archive

## Run with Toontown: Anywhere

1. Install **TTAnywhere-Setup.exe** from the [Toontown: Anywhere releases](https://github.com/lPuffyy/toontown-anywhere/releases).
2. Launch **Toontown: Anywhere**, sign in, select your toon and wait until the game world is fully loaded.
3. Keep the game window unminimized. Its window title must be `Toontown: Anywhere`.
4. Extract the entire AutoTask ZIP to a writable folder (do not run from inside the ZIP). Keep the folder structure intact, including `_internal`.
5. Run `Launch-AutoTask.bat`. The launcher automatically selects the TTAnywhere window and the foreground input backend.
6. Keep **Toontown: Anywhere focused** while AutoTask is driving. WGC can capture a covered window, but keyboard/mouse input must reach the Electron game window.
7. Press Escape in the game or Ctrl+C in the AutoTask console to stop. Do not terminate AutoTask while it is holding movement keys unless it is unresponsive.

The launcher passes these client defaults to the bot:
`--window "Toontown: Anywhere" --input-backend foreground`.
Explicit arguments supplied after `--` can override them, for example:

```powershell
.\\Launch-AutoTask.bat -- --window "Toontown: Anywhere" --capture-backend wgc --input-backend foreground --dry-run
```

AutoTask does not install, modify or bundle the Toontown: Anywhere client, server, game files, credentials or account data.

## NVIDIA runtime notes

The NVIDIA profile installs `onnxruntime-gpu` and checks that its CUDA
provider DLL is present in the bundle. Actual CUDA initialization also depends
on a compatible NVIDIA driver and the CUDA/cuDNN runtime expected by the
selected ONNX Runtime wheel. DLL presence alone does not prove that the GPU can
initialize. The game's Electron/WebGL renderer uses the system graphics driver
independently of AutoTask's ONNX inference provider.

## Troubleshooting

- **CDP connection refused:** start the dedicated browser or Electron launcher and confirm `http://127.0.0.1:9222/json/version` responds.
- **No game tab found:** open Toontown at `https://toontown.puffsco.com/play/?install=0` in the CDP-enabled browser and wait for the game to load.
- **No game frames:** keep the game tab open; confirm the browser is connected to the same local CDP port configured in AutoTask.
- **Keys/clicks do not reach the game:** confirm `--input-backend browser` is selected and that the page has finished loading.
- **Missing DLL / import error:** rebuild in a fresh Python 3.11 x64 environment and retain the full onedir output.
- **CUDA provider fails to initialize:** update the NVIDIA driver and install the CUDA/cuDNN runtime compatible with the installed ONNX Runtime version.
- **Missing model/data:** restore the complete extracted AutoTask folder; never copy only the EXE.

## Release gate

A successful PyInstaller command is not by itself a verified release. Before
calling a ZIP deployable, validate on a clean Windows 10/11 x64 machine with
the current Toontown: Anywhere release:

- launcher diagnostics pass;
- model files load and NVIDIA provider initializes successfully;
- the Toontown game tab is detected through CDP and screenshots return fresh frames;
- the F1 coordinate panel is opened/read correctly from browser screenshots;
- game controls reach the toon using the browser input backend;
- dashboard starts and can be stopped safely;
- one short, supervised task completes without stuck input;
- the full unit suite passes in the source environment.

A CI build cannot prove the live client's UI/input compatibility. Until the
above live test passes, treat the ZIP as a candidate build, not a verified
release.

 
## Browser / CDP mode (recommended for Toontown: Anywhere)

Toontown: Anywhere is an Electron/Chromium client. AutoTask can connect to its
game tab through Chromium DevTools Protocol instead of locating a Windows game
window. The browser backend captures the tab viewport and sends keyboard/mouse
events to that same tab; the existing vision, OCR and navigation pipeline is
unchanged.

1. Install Chrome or Edge.
2. Run `Launch-Toontown-Browser.ps1` from the extracted AutoTask folder. It
   starts a **separate browser profile** with CDP bound only to
   `127.0.0.1:9222`.
3. Log in to Toontown in that browser tab and wait until the game has loaded.
4. Start AutoTask with `Launch-AutoTask.bat`. The portable launcher selects
   `--capture-backend browser --input-backend browser` and connects to
   `http://127.0.0.1:9222`.

If you prefer the installed Electron app, close it first and run
`Launch-Toontown-Electron-CDP.ps1 -ElectronPath "C:\\path\\to\\Toontown.exe"`.
The script starts that executable with the same loopback-only debugging port.
The app must accept Chromium command-line switches, and its existing
single-instance process must be closed so the debugging flags are not ignored.

For a source checkout, the equivalent command is:

```powershell
python navigate_mission.py --window "Toontown: Anywhere" --capture-backend browser --input-backend browser --cdp-url http://127.0.0.1:9222
```

The browser profile is stored in `Toontown-CDP-Profile` beside the script.
It is intentionally separate from your normal browser profile. CDP grants
control over every page in that browser, so **do not bind the debugging port
to a network interface or expose it to the internet**. Close the dedicated
browser when AutoTask is finished.

The first browser implementation still reads the rendered viewport with
computer vision and OCR. It does not introspect Toontown's private game state
or bypass its normal client; browser mode is a different capture/input
transport, not a replacement for the existing perception system.

### Browser-mode limitations

- Keep the game tab open and the browser running. The tab must not be closed
  or navigated away during a run.
- The viewport screenshot uses browser CSS-pixel coordinates. Avoid changing
  zoom or resizing the browser while a mission is running.
- This CDP path is an initial integration. A successful Python import or
  portable build does not establish that live game input, frame timing,
  fishing drags, or every UI interaction has been validated. Those require a
  live Toontown smoke test.
