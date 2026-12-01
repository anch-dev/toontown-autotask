# PyInstaller onedir spec. Keep resources beside the executable so the
# existing repository-relative paths continue to resolve in the release.
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH)
datas = []
binaries = []
hiddenimports = []
for package in (
    "cv2", "numpy", "networkx", "PIL", "pyautogui", "paddleocr",
    "paddle", "ultralytics", "onnxruntime", "dxcam", "windows_capture",
    "win32gui", "win32api", "win32con", "aiohttp", "thefuzz",
):
    try:
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        # Some optional packages expose no PyInstaller hook collection.
        try:
            hiddenimports += collect_submodules(package)
        except Exception:
            pass

for folder in ("assets", "data", "scenarios"):
    source = ROOT / folder
    if source.exists():
        datas.append((str(source), folder))

a = Analysis(
    ["navigate_mission.py"],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest", "IPython", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="navigate_mission",
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
    console=True, disable_windowed_traceback=False,
)
coll = COLLECT(
    exe, a.binaries, a.datas, strip=False, upx=False,
    name="ToontownAutoTask",
)
