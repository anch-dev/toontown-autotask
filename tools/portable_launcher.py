"""Dependency-free launcher and diagnostics for the Windows portable bundle."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

def executable_dir() -> Path:
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]

def runtime_root() -> Path:
    """PyInstaller 6 stores package data under _internal by default."""
    base = executable_dir()
    internal = base / "_internal"
    return internal if internal.is_dir() else base

def check_runtime() -> list[str]:
    problems: list[str] = []
    if sys.platform != "win32": problems.append("This portable release requires 64-bit Windows 10/11.")
    if sys.maxsize <= 2**32: problems.append("A 64-bit runtime is required.")
    root = runtime_root()
    for rel in ("assets/models", "data/graphs.json", "data/world"):
        if not (root / rel).exists(): problems.append(f"Missing bundled resource: {rel}")
    cuda_provider = list(root.rglob("onnxruntime_providers_cuda.dll")) if root.exists() else []
    if not cuda_provider:
        problems.append("The CUDA execution provider DLL is not present in the bundle. Rebuild with the NVIDIA profile.")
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
    else: print("[OK] Bundled resources and NVIDIA provider DLL are present.")
    if args.check: return 0
    base = executable_dir()
    driver = base / "navigate_mission.exe"
    if not driver.exists():
        print(f"[ERROR] Mission entry point not found: {driver}")
        return 2
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    print("Launching AutoTask. Press Ctrl+C to stop safely.")
    try: return subprocess.call([str(driver), *args.bot_args], cwd=str(runtime_root()), env=env)
    except KeyboardInterrupt:
        print("\nStop requested.")
        return 130

if __name__ == "__main__":
    raise SystemExit(main())
