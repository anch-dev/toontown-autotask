# PyInstaller onedir spec. Keep resources beside the executable so the
# existing repository-relative paths continue to resolve in the release.
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules
ROOT = Path(SPECPATH)
datas, binaries, hiddenimports = [], [], []
for package in (
    "cv2", "numpy", "networkx", "PIL", "pyautogui", "paddleocr",
    "paddle", "ultralytics", "onnxruntime", "dxcam", "windows_capture",
    "win32gui", "win32api", "win32con", "aiohttp", "thefuzz", "playwright",
):
    try:
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        try: hiddenimports += collect_submodules(package)
        except Exception: pass
hiddenimports += collect_submodules("ttbot")
for folder in ("assets", "data", "scenarios"):
    source = ROOT / folder
    if source.exists(): datas.append((str(source), folder))
main = Analysis(
    ["navigate_mission.py"], pathex=[str(ROOT)], binaries=binaries,
    datas=datas, hiddenimports=hiddenimports, hookspath=[], hooksconfig={},
    runtime_hooks=[], excludes=["tkinter", "pytest", "IPython", "notebook"],
    noarchive=False,
)
main_pyz = PYZ(main.pure)
main_exe = EXE(
    main_pyz, main.scripts, [], exclude_binaries=True,
    name="navigate_mission", debug=False, bootloader_ignore_signals=False,
    strip=False, upx=False, console=True, disable_windowed_traceback=False,
)
# The launcher is standard-library-only and checks the main bundle by path.
# Do not collect the ML/native stack a second time into this executable.
launcher = Analysis(
    ["tools/portable_launcher.py"], pathex=[str(ROOT)], binaries=[],
    datas=[], hiddenimports=[], hookspath=[], hooksconfig={}, runtime_hooks=[],
    excludes=["tkinter", "pytest", "IPython", "notebook"], noarchive=False,
)
launcher_pyz = PYZ(launcher.pure)
launcher_exe = EXE(
    launcher_pyz, launcher.scripts, [], exclude_binaries=True,
    name="portable_launcher", debug=False, bootloader_ignore_signals=False,
    strip=False, upx=False, console=True, disable_windowed_traceback=False,
)
coll = COLLECT(
    main_exe, launcher_exe, main.binaries, main.datas, launcher.binaries,
    launcher.datas, strip=False, upx=False, name="ToontownAutoTask",
)
