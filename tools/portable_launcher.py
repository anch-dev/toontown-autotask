"""Portable Windows launcher and environment diagnostics."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

def bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        here = Path(sys.executable).resolve().parent
        return here.parent if here.name.lower() == "tools" else here
    return Path(__file__).resolve().parents[1]

def check_runtime() -> list[str]:
    problems: list[str] = []
    if sys.platform != "win32": problems.append("This portable release requires 64-bit Windows 10/11.")
    if sys.maxsize <= 2**32: problems.append("A 64-bit Python/runtime is required.")
    root = bundle_root()
    for rel in ("assets/models", "data/graphs.json", "data/world"):
        if not (root / rel).exists(): problems.append(f"Missing bundled resource: {rel}")
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import networkx  # noqa: F401
        import win32gui  # noqa: F401
    except Exception as exc: problems.append(f"Core dependency import failed: {exc}")
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            problems.append("CUDAExecutionProvider is unavailable. Update the NVIDIA driver and install the CUDA/cuDNN runtime compatible with the bundled ONNX Runtime. See INSTALL-WINDOWS.md.")
    except Exception as exc: problems.append(f"ONNX Runtime check failed: {exc}")
    return problems

def main() -> int:
    parser = argparse.ArgumentParser(description="Toontown AutoTask portable launcher")
    parser.add_argument("--check", action="store_true", help="run diagnostics only")
    parser.add_argument("bot_args", nargs=argparse.REMAINDER, help="arguments passed to navigate_mission.exe")
    args = parser.parse_args()
    problems = check_runtime()
    if problems:
        print("PORTABLE RELEASE CHECK")
        for item in problems: print(f"[!] {item}")
        if args.check: return 2
    else: print("[OK] Runtime and bundled resources look present.")
    if args.check: return 0
    root = bundle_root()
    driver = root / "navigate_mission.exe"
    if not driver.exists():
        print(f"[ERROR] Mission entry point not found: {driver}")
        return 2
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    print("Launching AutoTask. Press Ctrl+C to stop safely.")
    try: return subprocess.call([str(driver), *args.bot_args], cwd=str(root), env=env)
    except KeyboardInterrupt:
        print("\nStop requested.")
        return 130

if __name__ == "__main__":
    raise SystemExit(main())
